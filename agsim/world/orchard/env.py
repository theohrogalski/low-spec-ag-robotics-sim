"""OrchardEnv: procedural orchard + fruit/branch dynamics + pick physics.

Registered as environment ``"orchard"``. See ``agsim/world/base.py`` for the
contract and docs/teams/world.md for models, parameters, sources and
verification evidence.

Configuration (the ``environment`` section of a scenario; the full scenario
dict is also accepted, in which case ``environment`` and ``compute`` are read
from it). Defaults in brackets.

  rows [6], trees_per_row [16], row_spacing [3.6] m, tree_spacing [1.2] m,
  architecture ['v_trellis']: standard | v_trellis | fruiting_wall | mixed,
  crop ['apple']: apple | peach | pear | citrus (+ crop_overrides dict),
  fruits_per_tree [[60,140]], cluster_prob [0.45], foliage_density [0.75],
  leaf_extinction [1.0] 1/m: Beer-Lambert k = leaf_extinction*foliage_density,
  wind {mean_speed [2.0] m/s, gust_std [1.0] m/s, direction_deg [30]},
  terrain {roughness [0.03] m RMS}, headland [8] m, bins_per_headland [3],
  bin_capacity [~400 kg / fruit mass], rigid_branch_radius [0.0075] m,
  damage_threshold [0.5], raycaster [compute.raycaster or 'numpy'],
  physics {fruit_zeta [0.08], branch_zeta [0.1], wake_accel [2.0] m/s^2,
           sleep_after [0.5] s, h_max [0.004] s, reach_tol [0.12] m,
           knock_coeff [0.35], onboard_drop_height [0.12] m}

Dynamics summary (all SI):
  * Each fruit is a point mass on a rigid massless peduncle of length
    L = stem_len + radius (anchor -> fruit centre): damped spherical
    pendulum. Small-angle period 2*pi*sqrt(L/g); damping ratio fruit_zeta.
  * Each fruit-bearing branch has a 3-D damped spring-mass tip ("node");
    the fruit anchor moves by phi * tip displacement, phi = xi^2 (3-xi)/2
    (cantilever tip-load shape, xi = position along the branch), effective
    stiffness at the anchor k/phi^2.
  * Wind = mean + spatially coherent gust modes (``wind_at``); it drives
    the branch nodes (leaf drag) and the awake fruit (fruit drag).
  * Sleep/wake: sleeping fruit rigidly follow their anchor; contact,
    branch acceleration > wake_accel, failed grasps, slips, neighbour
    detachment wake them; they fall asleep when still for sleep_after s.
"""
from __future__ import annotations

import math

import numpy as np

from agsim.core.registry import register
from agsim.core.rng import RNGHub
from agsim.core.types import FruitState as S
from agsim.world.base import Environment, FruitField, PickOutcome, PickRequest, SceneGeometry

from . import kernels as K
from .generator import K_TWIG, branch_nodes, generate
from .spatial import GridHash
from .visibility import Visibility
from .wind import Terrain, WindField

G = 9.81

# Tool models. radius: swept clearance radius of the tool head for rigid-branch
# obstruction; finger: radius of the opened fingers/cup that pushes neighbours;
# cap_frac: grasp capture tolerance sigma = cap_frac * fruit radius;
# v_c: relative speed scale for grasp success; nb_pen: per-touching-neighbour
# grasp penalty; nb_knock: per-touching-neighbour knock-off prob on closing;
# hold: max holding force (N) (gripper: mu_eff * grip_force).
TOOLS = {
    "gripper": dict(clearance=0.02, finger=0.045, cap_frac=0.7, v_c=0.35, nb_pen=0.12,
                    nb_knock=0.04, mu_eff=2.0, hold=None, surface=1.0),
    "suction": dict(clearance=0.015, finger=0.025, cap_frac=0.4, v_c=0.25, nb_pen=0.04,
                    nb_knock=0.0, mu_eff=None, hold=45.0, surface=0.6),
    "vacuum_tube": dict(clearance=0.03, finger=0.05, cap_frac=0.6, v_c=0.30, nb_pen=0.06,
                        nb_knock=0.02, mu_eff=None, hold=60.0, surface=0.6),
}


def detach_load_ratio(F_axial, F_bend, torque, f_req, bend_factor, twist_arm):
    """Linear interaction failure criterion of the abscission joint.

    g = F_axial/F_req + F_bend/(bend_factor*F_req) + T/(twist_arm*F_req);
    the fruit detaches iff g >= 1. Compressive axial load counts as 0.
    Vectorised."""
    F_axial = np.maximum(F_axial, 0.0)
    return (F_axial / f_req + F_bend / (bend_factor * f_req)
            + np.abs(torque) / (twist_arm * f_req))


def detach_threshold_force(angle, f_req, bend_factor):
    """Analytic minimal pull force (N) to detach with a pull at ``angle``
    (rad) from the stem axis (0 = straight away from the anchor), no twist:
        F* = 1 / (max(cos a,0)/F_req + sin a/(bend*F_req));  inf when a = pi."""
    ca = np.maximum(np.cos(angle), 0.0)
    sa = np.abs(np.sin(angle))
    den = ca / f_req + sa / (bend_factor * f_req)
    with np.errstate(divide="ignore"):
        return np.where(den > 1e-12, 1.0 / np.maximum(den, 1e-300), np.inf)


def bruise_from_volume(vol_cm3):
    """Bruise index 0..1 = equivalent bruise diameter / 25 mm, with the bruise
    a hemispherical-ish cap V = pi D^3 / 12. 0.5 <-> 12.5 mm (~ the 1/2 inch
    bruise allowance of US apple grades)."""
    D_cm = np.cbrt(12.0 * np.asarray(vol_cm3) / np.pi)
    return np.clip(D_cm * 10.0 / 25.0, 0.0, 1.0)


@register("environment", "orchard")
class OrchardEnv(Environment):
    name = "orchard"

    def __init__(self, cfg: dict | None = None, rng_hub=None):
        cfg = dict(cfg or {})
        full = cfg
        ecfg = cfg["environment"] if isinstance(cfg.get("environment"), dict) else cfg
        super().__init__(ecfg, rng_hub)
        comp = full.get("compute", {}) if isinstance(full.get("compute"), dict) else {}
        self.raycaster_name = ecfg.get("raycaster") or comp.get("raycaster") or "numpy"
        ph = dict(ecfg.get("physics", {}) or {})
        self.p = dict(fruit_zeta=0.08, branch_zeta=0.1, wake_accel=2.0, sleep_after=0.5,
                      h_max=0.004, reach_tol=0.12, knock_coeff=0.35, onboard_drop_height=0.12)
        self.p.update(ph)
        self.damage_threshold = float(ecfg.get("damage_threshold", 0.5))
        self._geom_version = 0
        seed = rng_hub.seed if rng_hub is not None else int(full.get("seed", 0))
        self.reset(seed)

    # ================================================================ lifecycle
    def reset(self, seed: int | None = None) -> None:
        if seed is None:
            seed = getattr(self, "seed", 0)
        self.seed = int(seed)
        cfg = self.cfg
        hub = RNGHub(self.seed)
        rng = hub.get("world")
        self.rng_pick = hub.get("world_pick")
        self.terrain = Terrain(float((cfg.get("terrain") or {}).get("roughness", 0.03)), rng)
        lay = generate(cfg, rng, self.terrain)
        self.layout = lay
        self.crop = lay.crop
        wcfg = cfg.get("wind") or {}
        self.wind = WindField(float(wcfg.get("mean_speed", 2.0)), float(wcfg.get("gust_std", 1.0)),
                              float(wcfg.get("direction_deg", 30.0)), hub.get("world_wind"))
        # ---------------- geometry
        self.foliage_density = float(cfg.get("foliage_density", 0.75))
        kext = float(cfg.get("leaf_extinction", 1.0)) * self.foliage_density
        dens = 1.0 - np.exp(-kext * 2.0 * lay.sph_r)
        self._geom_version += 1
        f32 = np.float32
        self.geometry = SceneGeometry(
            sphere_center=lay.sph_c.astype(f32), sphere_radius=lay.sph_r.astype(f32),
            sphere_density=dens.astype(f32), sphere_owner=lay.sph_owner.astype(np.int32),
            capsule_p0=lay.cap_p0.astype(f32), capsule_p1=lay.cap_p1.astype(f32),
            capsule_radius=lay.cap_r.astype(f32), capsule_rigid=lay.cap_rigid.astype(bool),
            capsule_owner=lay.cap_owner.astype(np.int32),
            box_lo=lay.box_lo.astype(f32), box_hi=lay.box_hi.astype(f32),
            version=self._geom_version)
        self.capsule_kind = lay.cap_kind          # 0 trunk .. 5 trellis (for GUI colouring)
        # ---------------- fruit
        fr = lay.fruit
        N = fr["radius"].size
        L = fr["stem_len"] + fr["radius"]
        pos = fr["anchor"] - np.c_[np.zeros(N), np.zeros(N), L]
        self.fruits = FruitField(
            pos=pos.copy(), vel=np.zeros((N, 3)), anchor=fr["anchor"].copy(),
            stem_len=fr["stem_len"], radius=fr["radius"], mass=fr["mass"],
            ripeness=fr["ripeness"], detach_force=fr["detach_force"],
            bend_factor=fr["bend_factor"], state=np.zeros(N, np.int8),
            tree_id=fr["tree_id"], cluster_id=fr["cluster_id"], bruise=np.zeros(N),
            holder=np.full(N, -1, np.int32), branch_id=fr["branch_id"])
        self.twist_arm = np.full(N, self.crop["twist_arm"])
        self._L = L
        self._anchor_rest = fr["anchor"].copy()
        self._u = np.tile(np.array([0.0, 0.0, -1.0]), (N, 1))
        self._w = np.zeros((N, 3))
        self._awake = np.zeros(N, np.int8)
        self._still = np.zeros(N)
        self._bruise_vol = np.zeros(N)
        area = np.pi * fr["radius"] ** 2
        self._drag = 0.5 * 1.2 * 0.47 * area / fr["mass"]
        self._damp = 2.0 * self.p["fruit_zeta"] * float(np.sqrt(G / max(np.median(L), 1e-3))) if N else 0.0
        self._falling = np.zeros(N, bool)
        self._fall_z0 = np.zeros(N)
        # ---------------- branch nodes
        nd = branch_nodes(lay, fr["branch_id"], fr["mass"], fr["branch_t"], self.p["branch_zeta"])
        self.nodes = nd
        B = nd["k"].size
        self._node_of = nd["node_of"]; self._phi = nd["phi"]
        self._nwind = np.zeros((B, 3))
        self._node_wind = self.wind.fixed(nd["tip"])
        self._node_wind.at(0.0, self._nwind)
        sp = np.linalg.norm(self._nwind, axis=1)
        self._ndisp = (nd["wcoef"] * sp)[:, None] * self._nwind / nd["k"][:, None]  # static eq.
        self._nvel = np.zeros((B, 3)); self._nacc = np.zeros((B, 3)); self._nfext = np.zeros((B, 3))
        self._nconstr = np.zeros(B, bool)
        self._A = np.zeros((B, 4)); self._A_dt = -1.0
        # fruit -> nodes: fruits of each node (CSR) for wake/knock queries
        order = np.argsort(self._node_of, kind="stable")
        self._node_fruits = order
        self._node_start = np.searchsorted(self._node_of[order], np.arange(B + 1))
        # sleeping fruit position follows anchor
        self.fruits.anchor[:] = self._anchor_rest + self._phi[:, None] * self._ndisp[self._node_of]
        self.fruits.pos[:] = self.fruits.anchor - np.c_[np.zeros(N), np.zeros(N), L]
        # ---------------- static infrastructure
        self._trees = lay.trees
        self._lanes = lay.lanes
        self._bins = [dict(b) for b in lay.bins]
        self._stations = lay.stations
        self._bounds = lay.bounds
        tf = fr["tree_id"]
        self._tree_start = np.searchsorted(tf, np.arange(len(lay.trees) + 1))
        self.grid = GridHash(self._anchor_rest - np.c_[np.zeros(N), np.zeros(N), L], 0.5)
        self.vis = Visibility(self.geometry, self.raycaster_name)
        self.sessions: dict = {}
        self.events = []
        self.t = 0.0
        self._dt = 0.01
        self.n_awake = 0
        # rigid capsule culling data
        self._cap_lo = np.minimum(lay.cap_p0, lay.cap_p1) - lay.cap_r[:, None]
        self._cap_hi = np.maximum(lay.cap_p0, lay.cap_p1) + lay.cap_r[:, None]

    # ================================================================ step
    def step(self, dt: float) -> None:
        dt = float(dt)
        if dt <= 0:
            return
        self._dt = dt
        nd = self.nodes
        if dt != self._A_dt:
            K.osc_coeffs(nd["k"], nd["m"], nd["zeta"], dt, self._A)
            self._A_dt = dt
        self._node_wind.at(self.t, self._nwind)
        K.branch_step(self._ndisp, self._nvel, self._nacc, self._nfext, self._nwind,
                      nd["wcoef"], nd["k"], self._A, self._nconstr, dt)
        f = self.fruits
        self.n_awake = K.fruit_step(f.state, self._awake, self._still, self._node_of, self._phi,
                                    self._anchor_rest, self._L, self._u, self._w, f.pos, f.vel,
                                    f.anchor, self._ndisp, self._nvel, self._nacc, self._nwind,
                                    self._drag, self._damp, dt, self.p["h_max"],
                                    self.p["wake_accel"], self.p["sleep_after"])
        if self._falling.any():
            self._step_falling(dt)
        self.t += dt

    def _step_falling(self, dt):
        f = self.fruits
        idx = np.nonzero(self._falling)[0]
        f.vel[idx, 2] -= G * dt
        f.pos[idx] += f.vel[idx] * dt
        zg = self.terrain.height(f.pos[idx, 0], f.pos[idx, 1]) + f.radius[idx]
        hit = f.pos[idx, 2] <= zg
        for j, i in zip(np.nonzero(hit)[0], idx[hit]):
            v = float(np.linalg.norm(f.vel[i]))
            E = 0.5 * f.mass[i] * v * v
            added = self._add_impact_bruise(i, E, surface=0.7)
            f.pos[i, 2] = zg[j]
            f.vel[i] = 0.0
            self._falling[i] = False
            self.events.append({"t": self.t, "type": "ground_impact", "fruit_id": int(i),
                                "robot_id": None, "speed": v, "bruise_added": added})

    # ================================================================ queries
    def bounds(self):
        return tuple(float(x) for x in self._bounds)

    def terrain_height(self, x, y):
        return self.terrain.height(x, y)

    def wind_at(self, p, t=None):
        t = self.t if t is None else t
        p = np.asarray(p, np.float64)
        out = self.wind.at(p.reshape(-1, 3), float(t))
        return out[0] if p.ndim == 1 else out

    def lanes(self):
        return self._lanes

    def trees(self):
        return self._trees

    def bins(self):
        return self._bins

    def charging_stations(self):
        return self._stations

    def fruits_near(self, p, radius):
        f = self.fruits
        p = np.asarray(p, np.float64).reshape(3)
        margin = self._motion_margin()
        cand = self.grid.candidates(p, radius + margin)
        if cand.size == 0:
            return cand
        d2 = np.sum((f.pos[cand] - p) ** 2, axis=1)
        ok = (d2 < radius * radius) & (f.state[cand] == S.ON_TREE)
        return np.sort(cand[ok])

    def _motion_margin(self):
        # max anchor displacement + max pendulum excursion (2L) of awake fruit
        dmax = float(np.sqrt(np.max(np.sum(self._ndisp ** 2, 1)))) if self._ndisp.size else 0.0
        return dmax + 2.0 * float(self._L.max(initial=0.0)) + 1e-3

    def fruit_visibility(self, eye, fruit_ids, n_samples: int = 8):
        """Fraction (0..1) of each fruit's silhouette visible from ``eye``
        (world, m). Rays to n_samples points on the fruit's view-facing disc
        are cast through foliage (Beer-Lambert, deterministic uniforms),
        branches, trellis, bins and other fruit (fruit not on a tree or in a
        hand are ignored as occluders). Deterministic for a given state."""
        f = self.fruits
        st = f.state
        occ = (st == S.ON_TREE) | (st == S.GRASPED) | (st == S.DETACHED_HELD)
        return self.vis.compute(eye, fruit_ids, f.pos, f.radius, occ, f.tree_id, n_samples)

    def stem_axis(self, fruit_id: int) -> np.ndarray:
        """Unit stem axis (anchor -> fruit). Pulling along it (away from the
        anchor) is the 'axial' detachment mode."""
        d = self.fruits.pos[fruit_id] - self.fruits.anchor[fruit_id]
        return d / max(np.linalg.norm(d), 1e-12)

    def required_pull_force(self, fruit_id: int, pull_dir) -> float:
        """Analytic minimal pull force (N) along ``pull_dir`` to detach (no
        twist), given the fruit's current stem axis."""
        f = self.fruits
        pd = np.asarray(pull_dir, float); pd = pd / np.linalg.norm(pd)
        ang = math.acos(float(np.clip(pd @ self.stem_axis(fruit_id), -1, 1)))
        return float(detach_threshold_force(ang, f.detach_force[fruit_id], f.bend_factor[fruit_id]))

    def branch_displacement(self) -> np.ndarray:
        """(C,3) current tip displacement per capsule (zeros for capsules
        without a node). For GUI eye candy; geometry itself is static."""
        out = np.zeros((self.geometry.capsule_p0.shape[0], 3))
        out[self.nodes["caps"]] = self._ndisp
        return out

    # ================================================================ helpers
    def _ev(self, typ, i, req, **kw):
        e = {"t": float(self.t), "type": typ, "fruit_id": int(i),
             "robot_id": None if req is None else req.robot_id}
        e.update(kw)
        self.events.append(e)
        return e

    def _set_bruise(self, i):
        self.fruits.bruise[i] = bruise_from_volume(self._bruise_vol[i])

    def _add_impact_bruise(self, i, E, surface=1.0):
        """Impact energy E (J) on a surface of relative hardness ``surface``
        (1 = rigid steel/plastic; bins with fruit ~0.35; soil ~0.7)."""
        c = self.crop
        soft = 0.7 + 0.6 * self.fruits.ripeness[i]
        dv = c["bruise_sens"] * soft * c["bruise_cm3_per_J"] * max(0.0, E * surface - c["bruise_E0"])
        before = self.fruits.bruise[i]
        self._bruise_vol[i] += dv
        self._set_bruise(i)
        return float(self.fruits.bruise[i] - before)

    def _grip_bruise(self, i, grip_force, dt):
        c = self.crop
        over = max(0.0, grip_force / c["grip_safe"] - 1.0)
        if over <= 0:
            return 0.0
        before = self.fruits.bruise[i]
        self._bruise_vol[i] += c["bruise_sens"] * 0.05 * over * dt
        self._set_bruise(i)
        return float(self.fruits.bruise[i] - before)

    def _wake(self, i, kick=None):
        self._awake[i] = 1
        self._still[i] = 0.0
        if kick is not None:
            u = self._u[i]
            k = np.asarray(kick, float)
            self._w[i] += k - (k @ u) * u

    def _random_kick(self, i, mag):
        u = self._u[i]
        v = self.rng_pick.normal(size=3)
        v -= (v @ u) * u
        n = np.linalg.norm(v)
        if n > 1e-9:
            self._wake(i, v / n * mag)

    def _node_members(self, b):
        return self._node_fruits[self._node_start[b]:self._node_start[b + 1]]

    def _set_node_mass(self, b, dm):
        self.nodes["m"][b] = max(self.nodes["m"][b] - dm, 0.01)
        self._A_dt = -1.0   # recompute propagators

    def _drop(self, i, req, reason, vel=None):
        """ON_TREE/held -> DROPPED, starts falling."""
        f = self.fruits
        was_attached = f.state[i] in (S.ON_TREE, S.GRASPED)
        f.state[i] = S.DROPPED
        f.holder[i] = -1
        self._awake[i] = 0
        if vel is not None:
            f.vel[i] = vel
        self._falling[i] = True
        if was_attached:
            self._set_node_mass(self._node_of[i], f.mass[i] * self._phi[i] ** 2)
        self._ev("dropped", i, req, reason=reason, height=float(f.pos[i, 2]))

    def _release_node(self, i):
        b = self._node_of[i]
        if self._nconstr[b]:
            self._nconstr[b] = False
            self._nvel[b] = 0.0

    def _knock_neighbours(self, i, load, req, prox_any=0.25):
        """Neighbour knock-off after a jerk of magnitude ``load`` (N) at fruit i."""
        f = self.fruits
        knocked = []
        cands = set(self._node_members(self._node_of[i]).tolist())
        if f.cluster_id[i] >= 0:
            lo, hi = self._tree_start[f.tree_id[i]], self._tree_start[f.tree_id[i] + 1]
            seg = np.arange(lo, hi)
            cands |= set(seg[f.cluster_id[lo:hi] == f.cluster_id[i]].tolist())
        cands.discard(int(i))
        for j in sorted(cands):
            if f.state[j] != S.ON_TREE:
                continue
            d = np.linalg.norm(f.pos[j] - f.pos[i])
            touching = d < 1.15 * (f.radius[i] + f.radius[j])
            same_cl = f.cluster_id[j] >= 0 and f.cluster_id[j] == f.cluster_id[i]
            prox = 1.0 if touching else (0.4 if same_cl else prox_any)
            p = min(0.8, self.p["knock_coeff"] * load / (f.bend_factor[j] * f.detach_force[j]) * prox)
            if self.rng_pick.random() < p:
                knocked.append(int(j))
                self._ev("knocked_off", j, req, by_fruit=int(i), prob=float(p))
                self._drop(j, req, "knocked_off", vel=f.vel[j] + self.rng_pick.normal(0, 0.3, 3))
            else:
                self._random_kick(j, 1.0 + 0.1 * load)
        return knocked

    def _session(self, req):
        key = (int(req.robot_index), int(req.fruit_id))
        s = self.sessions.get(key)
        if s is None:
            s = {"path_key": None, "path_status": None, "blocked_by": -1, "offset": np.zeros(3),
                 "hold": 0.0, "axis": np.array([0, 0, -1.0]), "deflect_ev": False, "bumped": False,
                 "last_t": self.t}
            self.sessions[key] = s
        return s

    def _tool(self, name):
        return TOOLS.get(name, TOOLS["gripper"])

    def _check_path(self, i, path, tool, req, s):
        """Rigid-branch obstruction + twig/leaf disturbance for a path."""
        f = self.fruits
        path = np.asarray(path, np.float64).reshape(-1, 3)
        key = (path.shape[0], tuple(np.round(path[[0, -1]].ravel(), 3)))
        if s["path_key"] == key:
            return s["path_status"]
        s["path_key"] = key
        r = f.radius[i]
        c = f.pos[i]
        if np.linalg.norm(path[-1] - c) > self.p["reach_tol"] + r:
            s["path_status"] = ("out_of_reach", -1)
            self._ev("out_of_reach", i, req, end_dist=float(np.linalg.norm(path[-1] - c)))
            return s["path_status"]
        # truncate the last half fruit radius (tool meets fruit surface)
        if path.shape[0] >= 2:
            last = path[-1] - c
            if np.linalg.norm(path[-1] - path[-2]) > 0.5 * r:
                path = path.copy()
                dseg = path[-1] - path[-2]
                path[-1] = path[-1] - dseg / np.linalg.norm(dseg) * 0.5 * r
            del last
        else:
            path = np.vstack([path, c])
        lo = path.min(0) - tool["clearance"] - 0.05
        hi = path.max(0) + tool["clearance"] + 0.05
        ov = np.all((self._cap_hi >= lo) & (self._cap_lo <= hi), axis=1)
        ov[f.branch_id[i]] = False
        rig = np.nonzero(ov & self.layout.cap_rigid)[0].astype(np.int64)
        if rig.size:
            d = np.empty(rig.size)
            K.path_capsule_hits(path, self.layout.cap_p0, self.layout.cap_p1, self.layout.cap_r,
                                rig, tool["clearance"], d)
            if np.any(d < 0):
                j = int(rig[np.argmin(d)])
                s["path_status"] = ("blocked", j)
                self._ev("blocked", i, req, capsule=j, kind=int(self.layout.cap_kind[j]),
                         branch_radius=float(self.layout.cap_r[j]))
                return s["path_status"]
        # pushable twigs and leaves within 0.4 m of the fruit disturb it
        soft = np.nonzero(ov & ~self.layout.cap_rigid & (self.layout.cap_kind == K_TWIG))[0].astype(np.int64)
        n_tw = 0
        if soft.size:
            d = np.empty(soft.size)
            K.path_capsule_hits(path, self.layout.cap_p0, self.layout.cap_p1, self.layout.cap_r,
                                soft, tool["clearance"], d)
            near = np.linalg.norm(0.5 * (self.layout.cap_p0[soft] + self.layout.cap_p1[soft]) - c, axis=1) < 0.4
            n_tw = int(np.sum((d < 0) & near))
        sc = self.layout.sph_c; sr = self.layout.sph_r
        ab = path[-1] - path[0]
        ds = np.linalg.norm(sc - c, axis=1)
        cand = np.nonzero(ds < sr + 0.4)[0]
        n_lf = 0.0
        if cand.size:
            # leaves: sphere density times chord fraction near fruit
            from .visibility import _seg_dist
            dd = _seg_dist(sc[cand], path[0], path[-1]) if np.linalg.norm(ab) > 0 else ds[cand]
            n_lf = float(np.sum(self.geometry.sphere_density[cand][dd < sr[cand]]))
        mag = 0.8 * n_tw + 0.4 * n_lf
        if mag > 0:
            self._random_kick(i, mag)
        s["path_status"] = ("clear", -1, n_tw, n_lf)
        return s["path_status"]

    def _push_neighbours(self, i, ee, ee_vel, tool, req):
        """Geometric push of fruit overlapping the open tool (sphere radius
        tool['finger'] at ee); fast hits may knock them off."""
        f = self.fruits
        knocked = []
        for j in self.fruits_near(ee, tool["finger"] + 0.06):
            if j == i:
                continue
            d = f.pos[j] - ee
            dn = np.linalg.norm(d)
            pen = tool["finger"] + f.radius[j] - dn
            if pen <= 0:
                continue
            nrm = d / max(dn, 1e-9)
            vrel = float(max(0.0, np.asarray(ee_vel) @ nrm))
            target = f.pos[j] + nrm * pen
            u_new = target - f.anchor[j]
            u_new /= max(np.linalg.norm(u_new), 1e-9)
            du = u_new - self._u[j]
            self._u[j] = u_new
            f.pos[j] = f.anchor[j] + self._L[j] * u_new
            w = np.cross(self._u[j], du) / max(self._dt, 1e-3) * 0.5
            self._wake(j)
            self._w[j] = w - (w @ u_new) * u_new
            if vrel > 0.6:
                p = min(0.5, 0.5 * (vrel / 0.6 - 1.0) + 0.05)
                if self.rng_pick.random() < p:
                    knocked.append(int(j))
                    self._ev("knocked_off", j, req, by_fruit=int(i), prob=p, cause="tool_contact")
                    self._drop(j, req, "knocked_off", vel=np.asarray(ee_vel) * 0.5)
        return knocked

    def _held_update(self, i, req, s):
        f = self.fruits
        if f.holder[i] != req.robot_index or f.state[i] not in (S.GRASPED, S.DETACHED_HELD):
            return
        ee = np.asarray(req.ee_pos, float)
        f.pos[i] = ee + s["offset"]
        f.vel[i] = np.asarray(req.ee_vel, float)
        dt = max(self.t - s["last_t"], 0.0) or self._dt
        s["last_t"] = self.t
        if req.tool == "gripper":
            add = self._grip_bruise(i, float(req.grip_force), dt)
            if add > 0 and f.bruise[i] >= self.damage_threshold and not s.get("grip_ev"):
                s["grip_ev"] = True
                self._ev("bruised", i, req, cause="grip_force", bruise=float(f.bruise[i]))

    # ================================================================ interact
    def interact(self, req: PickRequest) -> PickOutcome:
        f = self.fruits
        i = int(req.fruit_id)
        if not (0 <= i < f.n):
            return PickOutcome(False, "missed", detail="invalid fruit id")
        s = self._session(req)
        self._held_update(i, req, s)
        ph = req.phase
        if ph == "approach":
            out = self._approach(i, req, s)
        elif ph == "grasp":
            out = self._grasp(i, req, s)
        elif ph == "detach":
            out = self._detach(i, req, s)
        elif ph == "release":
            out = self._release(i, req, s)
        elif ph in ("hold", "carry"):
            ok = f.holder[i] == req.robot_index
            out = PickOutcome(bool(ok), "detached" if f.state[i] == S.DETACHED_HELD else
                              ("grasped" if ok else "missed"))
        else:
            out = PickOutcome(False, "missed", detail=f"unknown phase {ph!r}")
        if out.fruit_pos is None:
            out.fruit_pos = f.pos[i].copy()
        if f.state[i] not in (S.ON_TREE, S.GRASPED, S.DETACHED_HELD) or (
                f.holder[i] != req.robot_index and ph == "release"):
            self.sessions.pop((int(req.robot_index), i), None)
        return out

    def _approach(self, i, req, s):
        f = self.fruits
        tool = self._tool(req.tool)
        if f.state[i] != S.ON_TREE:
            if f.holder[i] == req.robot_index:
                return PickOutcome(True, "grasped" if f.state[i] == S.GRASPED else "detached")
            return PickOutcome(False, "missed", detail=f"fruit not on tree (state {int(f.state[i])})")
        ee = np.asarray(req.ee_pos, float)
        path = req.approach_path if req.approach_path is not None else np.vstack([ee, f.pos[i]])
        st = self._check_path(i, path, tool, req, s)
        if st[0] == "out_of_reach":
            return PickOutcome(False, "out_of_reach", detail="approach path ends too far from fruit")
        if st[0] == "blocked":
            return PickOutcome(False, "blocked", blocked_by=st[1],
                               detail=f"rigid branch r={self.layout.cap_r[st[1]]:.3f} m on path")
        knocked = self._push_neighbours(i, ee, req.ee_vel, tool, req)
        d = float(np.linalg.norm(ee - f.pos[i]))
        if d <= f.radius[i] + tool["finger"] and not s["bumped"]:
            vrel = float(np.linalg.norm(np.asarray(req.ee_vel) - f.vel[i]))
            if vrel > 0.3:
                s["bumped"] = True
                self._random_kick(i, vrel / self._L[i] * 0.3)
                self._ev("bumped", i, req, speed=vrel)
        status = "contact" if d <= f.radius[i] + 0.02 else "moving"
        if status == "contact" and not s.get("contact_ev"):
            s["contact_ev"] = True
            self._ev("contact", i, req)
        return PickOutcome(True, status, knocked_off=knocked,
                           detail=f"twigs={st[2]} leaves={st[3]:.2f}" if len(st) > 2 else "")

    def grasp_probability(self, i, ee_pos, ee_vel, tool_name="gripper"):
        """Analytic grasp success probability (see docs): position error,
        relative speed (swinging fruit is harder) and touching neighbours."""
        f = self.fruits
        tool = self._tool(tool_name)
        e = float(np.linalg.norm(np.asarray(ee_pos) - f.pos[i]))
        vrel = float(np.linalg.norm(np.asarray(ee_vel) - f.vel[i]))
        sig = tool["cap_frac"] * f.radius[i]
        p = math.exp(-0.5 * (e / sig) ** 2) * math.exp(-0.5 * (vrel / tool["v_c"]) ** 2)
        nb = self._touching(i)
        p *= (1.0 - tool["nb_pen"]) ** len(nb)
        return p, e, vrel, nb

    def _touching(self, i):
        f = self.fruits
        near = self.fruits_near(f.pos[i], 2.5 * f.radius[i] + 0.06)
        near = near[near != i]
        d = np.linalg.norm(f.pos[near] - f.pos[i], axis=1)
        return near[d < 1.15 * (f.radius[near] + f.radius[i])]

    def _grasp(self, i, req, s):
        f = self.fruits
        tool = self._tool(req.tool)
        if f.holder[i] == req.robot_index and f.state[i] in (S.GRASPED, S.DETACHED_HELD):
            return PickOutcome(True, "grasped")
        if f.state[i] != S.ON_TREE:
            return PickOutcome(False, "missed", detail=f"fruit not graspable (state {int(f.state[i])})")
        ee = np.asarray(req.ee_pos, float)
        p, e, vrel, nb = self.grasp_probability(i, ee, req.ee_vel, req.tool)
        if self.rng_pick.random() >= p:
            self._random_kick(i, 0.5 + vrel / self._L[i] * 0.3)
            self._ev("grasp_failed", i, req, prob=p, pos_err=e, rel_speed=vrel, n_touching=int(len(nb)))
            return PickOutcome(False, "missed", detail=f"grasp failed p={p:.2f} err={e*1000:.0f}mm v={vrel:.2f}")
        # success
        f.state[i] = S.GRASPED
        f.holder[i] = req.robot_index
        self._awake[i] = 0
        off = f.pos[i] - ee
        s["offset"] = off * (0.3 if req.tool == "gripper" else 1.0)
        f.pos[i] = ee + s["offset"]
        s["axis"] = self._u[i].copy()
        s["last_t"] = self.t
        if req.tool == "gripper":
            s["hold"] = tool["mu_eff"] * float(req.grip_force)
        else:
            seal = float(np.clip(math.exp(-0.5 * (e / (0.5 * f.radius[i])) ** 2), 0.3, 1.0))
            s["hold"] = tool["hold"] * seal
        added = self._add_impact_bruise(i, 0.5 * f.mass[i] * vrel ** 2, tool["surface"])
        knocked = []
        for j in nb:
            if tool["nb_knock"] > 0 and f.state[j] == S.ON_TREE and self.rng_pick.random() < tool["nb_knock"]:
                knocked.append(int(j))
                self._ev("knocked_off", j, req, by_fruit=int(i), cause="grasp_closing")
                self._drop(j, req, "knocked_off")
            elif f.state[j] == S.ON_TREE:
                self._random_kick(j, 0.5)
        b = self._node_of[i]
        self._nconstr[b] = True
        self._nvel[b] = 0.0
        self._ev("grasped", i, req, prob=p, pos_err=e, hold_force=s["hold"], tool=req.tool)
        return PickOutcome(True, "grasped", knocked_off=knocked, bruise_added=added,
                           detail=f"p={p:.2f} hold={s['hold']:.1f}N")

    def _detach(self, i, req, s):
        f = self.fruits
        if f.holder[i] == req.robot_index and f.state[i] == S.DETACHED_HELD:
            return PickOutcome(True, "detached")
        if not (f.holder[i] == req.robot_index and f.state[i] == S.GRASPED):
            return PickOutcome(False, "missed", detail="fruit not grasped by this robot")
        b = self._node_of[i]; phi = self._phi[i]
        ka = self.nodes["k"][b] / phi ** 2
        axis = s["axis"]
        pd = req.pull_dir if req.pull_dir is not None else axis
        pd = np.asarray(pd, float); pd = pd / max(np.linalg.norm(pd), 1e-12)
        Fv = float(req.pull_force) * pd
        # anchor deflection from commanded force, plus tether if the ee dragged further
        rest_anchor = self._anchor_rest[i]
        anc = rest_anchor + Fv / ka
        fruit_c = f.pos[i]
        dvec = fruit_c - anc
        dn = float(np.linalg.norm(dvec))
        Lst = self._L[i]
        T = Fv.copy()
        if dn > Lst * 1.02:
            anc = fruit_c - Lst * dvec / dn
            T_tether = ka * (anc - rest_anchor)
            if np.linalg.norm(T_tether) > np.linalg.norm(T):
                T = T_tether
        Tn = float(np.linalg.norm(T))
        H = s["hold"]
        # twist transmitted through the grip, limited by friction torque
        tq = float(req.twist_torque)
        tq_cap = H * f.radius[i] * 0.5
        tq = float(np.clip(tq, -tq_cap, tq_cap))
        Teff = T * (min(Tn, H) / Tn) if Tn > 1e-12 else T
        Fa = float(Teff @ axis)
        Fb = float(np.linalg.norm(Teff - Fa * axis))
        g = float(detach_load_ratio(Fa, Fb, tq, f.detach_force[i], f.bend_factor[i], self.twist_arm[i]))
        self._ndisp[b] = (anc - rest_anchor) / phi
        self._nvel[b] = 0.0
        f.anchor[i] = anc
        if g >= 1.0:
            f.state[i] = S.DETACHED_HELD
            self._release_node(i)
            self._set_node_mass(b, f.mass[i] * phi ** 2)
            load = min(Tn, H)
            self._ev("detached", i, req, force=load, axial=Fa, bend=Fb, torque=tq, load_ratio=g)
            knocked = self._knock_neighbours(i, load, req)
            for j in self._node_members(b):
                if f.state[j] == S.ON_TREE:
                    self._wake(j)
            return PickOutcome(True, "detached", knocked_off=knocked, applied_force=load,
                               detail=f"g={g:.2f}")
        if Tn > H:
            # grip/suction gives way: fruit slips, branch springs back
            f.state[i] = S.ON_TREE
            f.holder[i] = -1
            self._release_node(i)
            self._u[i] = np.array([0, 0, -1.0])
            self._random_kick(i, 2.0)
            self._ev("slipped", i, req, force=Tn, hold=H, load_ratio=g)
            knocked = self._knock_neighbours(i, 0.5 * H, req, prox_any=0.1)
            return PickOutcome(False, "slipped", knocked_off=knocked, applied_force=H,
                               detail=f"load {Tn:.1f}N > hold {H:.1f}N (g={g:.2f})")
        eq_pos = anc + Lst * (T / Tn if Tn > 1e-9 else axis)
        if not s["deflect_ev"] and Tn > 0:
            s["deflect_ev"] = True
            self._ev("branch_deflected", i, req, force=Tn, deflection=float(np.linalg.norm(anc - rest_anchor)))
        return PickOutcome(False, "grasped", fruit_pos=eq_pos, applied_force=Tn,
                           detail=f"insufficient: g={g:.2f}, branch deflected "
                                  f"{np.linalg.norm(anc - rest_anchor)*100:.1f} cm")

    def _nearest_bin(self, p):
        best, bd = None, 1e9
        for b in self._bins:
            sx, sy, _ = b["size"]
            dx = abs(p[0] - b["pos"][0]); dy = abs(p[1] - b["pos"][1])
            if dx <= sx / 2 + 0.3 and dy <= sy / 2 + 0.3:
                d = math.hypot(dx, dy)
                if d < bd:
                    best, bd = b, d
        return best

    def _release(self, i, req, s):
        f = self.fruits
        if f.holder[i] != req.robot_index:
            return PickOutcome(False, "missed", detail="fruit not held by this robot")
        if f.state[i] == S.GRASPED:
            f.state[i] = S.ON_TREE
            f.holder[i] = -1
            self._release_node(i)
            self._random_kick(i, 1.0)
            self._ev("released_on_tree", i, req)
            return PickOutcome(False, "missed", detail="fruit still attached; released back to tree")
        ee = np.asarray(req.ee_pos, float)
        v = np.asarray(req.ee_vel, float)
        if req.at_bin:
            b = self._nearest_bin(ee)
            m = f.mass[i]
            if b is not None:
                fill = b["count"] / max(b["capacity"], 1)
                base_z = b["pos"][2] - b["size"][2]
                fill_z = base_z + 0.05 + 0.5 * fill
                h = max(0.0, f.pos[i, 2] - f.radius[i] - fill_z)
                surface = 0.35
            else:
                h = self.p["onboard_drop_height"] if req.tool != "vacuum_tube" else 0.1
                surface = 0.35 if req.tool != "vacuum_tube" else 0.3
            E = m * G * h + 0.5 * m * float(v @ v)
            added = self._add_impact_bruise(i, E, surface)
            f.holder[i] = -1
            f.vel[i] = 0.0
            dmg = f.bruise[i] >= self.damage_threshold
            f.state[i] = S.DAMAGED if dmg else S.IN_BIN
            bid = -1
            if b is not None:
                b["count"] += 1
                bid = b["id"]
                rng = self.rng_pick
                f.pos[i] = np.array([b["pos"][0] + rng.uniform(-0.5, 0.5), b["pos"][1] + rng.uniform(-0.5, 0.5),
                                     min(b["pos"][2] - 0.05, base_z + 0.05 + 0.5 * fill + f.radius[i])])
            self._ev("damaged" if dmg else "binned", i, req, bin_id=bid, drop_height=h,
                     bruise=float(f.bruise[i]))
            return PickOutcome(True, "binned", bruise_added=added,
                               detail=("damaged" if dmg else "ok") + f" drop={h:.2f}m bin={bid}")
        self._drop(i, req, "released_not_at_bin", vel=v)
        return PickOutcome(False, "dropped", detail="released away from bin")
