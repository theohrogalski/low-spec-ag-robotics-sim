"""DemoScene: a self-contained stand-in for ``agsim.core.sim.Simulation``.

Fabricates an orchard (V-trellis apple rows), a mixed fleet with URDF-like
primitive visuals, plausible scouting / picking behaviour, belief markers,
tasks, events, metrics, brain traces and sensor messages — all matching the
snapshot schema in ARCHITECTURE.md — so the GUI can be developed, tested and
benchmarked without the other teams' code. It is *not* a physics model.

API subset mirrored from Simulation: ``t, env, robots, robot_by_id, brains,
bus, step(), reset(seed), snapshot(), metrics(), set_brain(), set_allocator(),
close()``.
"""
from __future__ import annotations

import math

import numpy as np

from agsim.core.types import FruitState as FS
from agsim.sensors.msgs import (DepthMsg, Detection, DetectionsMsg, Header, ImageMsg,
                                PointCloudMsg)

from .glmath import pose_matrix, rpy_matrix
from .scene import _rot_to, _rx

F32 = np.float32


# ======================================================================= env
class _Geom:
    pass


class DemoEnv:
    """Orchard-like static scene + fruit SoA (duck-types agsim.world.base.Environment)."""

    def __init__(self, cfg: dict | None = None, seed: int = 42):
        self.cfg = dict(cfg or {})
        self.seed = seed
        self.events: list[dict] = []
        self.reset(seed)

    def reset(self, seed: int) -> None:
        c = self.cfg
        rng = np.random.default_rng(seed)
        self.rows_n = int(c.get("rows", 6))
        self.tpr = int(c.get("trees_per_row", 16))
        self.row_sp = float(c.get("row_spacing", 3.6))
        self.tree_sp = float(c.get("tree_spacing", 1.2))
        self.headland = float(c.get("headland", 8.0))
        fpt = c.get("fruits_per_tree", (60, 140))
        S_c, S_r, S_d = [], [], []
        C0, C1, Cr = [], [], []
        B_lo, B_hi = [], []
        fruit_pos, fruit_tree, fruit_rad, fruit_rip = [], [], [], []
        self._trees = []
        L = (self.tpr - 1) * self.tree_sp
        for r in range(self.rows_n):
            y = r * self.row_sp
            for k in range(self.tpr):
                tid = r * self.tpr + k
                x = k * self.tree_sp + rng.normal(0, 0.03)
                h = 3.1 + rng.normal(0, 0.15)
                self._trees.append({"id": tid, "pos": (x, y, 0.0), "height": h,
                                    "canopy_radius": 0.85, "row": r, "architecture": "v_trellis"})
                base = np.array([x, y, 0.0])
                top_trunk = base + (0, 0, 0.55)
                C0.append(base); C1.append(top_trunk); Cr.append(0.075)
                for side in (-1, 1):                          # V leaders across the row
                    lean = math.radians(22 + rng.normal(0, 3))
                    tip = top_trunk + np.array([rng.normal(0, 0.05), side * math.sin(lean),
                                                math.cos(lean)]) * (h - 0.55)
                    C0.append(top_trunk); C1.append(tip); Cr.append(0.045)
                    n_lat = 5
                    for j in range(n_lat):
                        f = 0.18 + 0.8 * j / n_lat
                        p = top_trunk + (tip - top_trunk) * f
                        for dirx in (-1, 1):
                            ln = rng.uniform(0.35, 0.6) * (1.1 - 0.4 * f)
                            q = p + np.array([dirx * ln, side * rng.uniform(0.05, 0.25),
                                              rng.uniform(-0.15, 0.1)])
                            C0.append(p); C1.append(q); Cr.append(0.022 if ln > 0.45 else 0.016)
                    # foliage clusters along the leader
                    for j in range(8):
                        f = 0.22 + 0.78 * j / 7
                        p = top_trunk + (tip - top_trunk) * f
                        p = p + np.array([rng.normal(0, 0.28), rng.normal(0, 0.12), rng.normal(0, 0.08)])
                        S_c.append(p); S_r.append(rng.uniform(0.32, 0.48) * (1.05 - 0.25 * f))
                        S_d.append(rng.uniform(0.5, 0.95))
                # fruit hanging in the canopy
                nf = int(rng.integers(fpt[0], fpt[1] + 1))
                side = rng.choice([-1, 1], nf)
                f = rng.uniform(0.15, 0.95, nf)
                lean = math.radians(22)
                pts = top_trunk + np.c_[rng.normal(0, 0.38, nf),
                                        side * np.sin(lean) * f * (h - 0.55) + rng.normal(0, 0.22, nf),
                                        np.cos(lean) * f * (h - 0.55) - rng.uniform(0.0, 0.2, nf)]
                fruit_pos.append(pts)
                fruit_tree.append(np.full(nf, tid))
                fruit_rad.append(rng.normal(0.038, 0.004, nf).clip(0.028, 0.05))
                fruit_rip.append(np.clip(rng.beta(4, 2, nf) + rng.normal(0, 0.05, nf), 0, 1))
            # trellis posts + wires
            for px in np.arange(-0.6, L + 0.7, 4 * self.tree_sp):
                for side in (-1, 1):
                    xy = np.array([px, y + side * 0.9])
                    B_lo.append([xy[0] - 0.05, xy[1] - 0.05, 0.0])
                    B_hi.append([xy[0] + 0.05, xy[1] + 0.05, 3.0])
            for side in (-1, 1):
                for zw in (1.2, 2.0, 2.8):
                    C0.append(np.array([-0.6, y + side * 0.9 * zw / 3.0, zw]))
                    C1.append(np.array([L + 0.6, y + side * 0.9 * zw / 3.0, zw]))
                    Cr.append(0.006)
        # bins at both headlands
        self._bins = []
        ymid = (self.rows_n - 1) * self.row_sp / 2
        for i, end in enumerate((-1, 1)):
            for j in range(int(c.get("bins_per_headland", 3))):
                bx = -4.5 if end < 0 else L + 4.5
                by = ymid + (j - 1) * 4.0
                self._bins.append({"id": len(self._bins), "pos": (bx, by, 0.0),
                                   "capacity": 400, "count": 0})
                B_lo.append([bx - 0.6, by - 0.5, 0.0]); B_hi.append([bx + 0.6, by + 0.5, 0.62])
        self._stations = [{"id": 0, "pos": (-4.5, ymid - 8.0, 0.0)}]
        B_lo.append([-5.3, ymid - 8.6, 0.0]); B_hi.append([-3.7, ymid - 7.4, 0.12])
        B_lo.append([-5.3, ymid - 8.75, 0.0]); B_hi.append([-5.1, ymid - 7.25, 1.1])

        g = _Geom()
        g.sphere_center = np.array(S_c, F32)
        g.sphere_radius = np.array(S_r, F32)
        g.sphere_density = np.array(S_d, F32)
        g.sphere_owner = np.zeros(len(S_r), np.int32)
        g.capsule_p0 = np.array(C0, F32)
        g.capsule_p1 = np.array(C1, F32)
        g.capsule_radius = np.array(Cr, F32)
        g.capsule_rigid = g.capsule_radius > 0.02
        g.capsule_owner = np.zeros(len(Cr), np.int32)
        g.box_lo = np.array(B_lo, F32)
        g.box_hi = np.array(B_hi, F32)
        g.version = 1
        self.geometry = g
        pos = np.concatenate(fruit_pos)
        n = len(pos)
        self.fruit_pos = pos.astype(np.float64)
        self.fruit_tree = np.concatenate(fruit_tree).astype(np.int32)
        self.fruit_radius = np.concatenate(fruit_rad)
        self.fruit_ripeness = np.concatenate(fruit_rip)
        self.fruit_state = np.zeros(n, np.int8)
        self.fruit_bruise = np.zeros(n)
        self.fruit_vz = np.zeros(n)
        self._lanes = []
        for r in range(self.rows_n + 1):
            y = (r - 0.5) * self.row_sp
            self._lanes.append({"id": r, "p0": (-self.headland * 0.6, y), "p1": (L + self.headland * 0.6, y),
                                "width": 2.4,
                                "trees_left": [t["id"] for t in self._trees if t["row"] == r],
                                "trees_right": [t["id"] for t in self._trees if t["row"] == r - 1]})
        self._bounds = (-self.headland - 2, L + self.headland + 2,
                        -self.row_sp - 4, self.rows_n * self.row_sp + 4)

    # --- Environment API subset
    def trees(self):
        return self._trees

    def lanes(self):
        return self._lanes

    def bins(self):
        return self._bins

    def charging_stations(self):
        return self._stations

    def bounds(self):
        return self._bounds

    def terrain_height(self, x, y):
        return np.zeros_like(np.asarray(x, float))

    def harvest_summary(self) -> dict:
        st = self.fruit_state
        return {"total": int(st.size), "on_tree": int((st == FS.ON_TREE).sum()),
                "in_bin": int((st == FS.IN_BIN).sum()), "dropped": int((st == FS.DROPPED).sum()),
                "damaged": int((st == FS.DAMAGED).sum()),
                "held": int(((st == FS.GRASPED) | (st == FS.DETACHED_HELD)).sum())}


# ======================================================================= robots
def _T(x=0.0, y=0.0, z=0.0):
    m = np.eye(4); m[:3, 3] = (x, y, z); return m


def _vis(link, typ, size, origin=None, color=(0.8, 0.8, 0.8, 1.0), **kw):
    d = {"link": link, "type": typ, "size": tuple(size),
         "origin": np.eye(4) if origin is None else origin, "color": tuple(color)}
    d.update(kw)
    return d


KIND_OF = {"drone_scout": "drone", "drone_picker": "drone", "small_4w_arm": "small_4w",
           "tank_arm": "tank", "large_4w_platform": "large_4w", "transport_cart": "small_4w"}
ACCENT = {"drone_scout": (0.16, 0.62, 0.95), "drone_picker": (0.98, 0.45, 0.20),
          "small_4w_arm": (0.98, 0.76, 0.15), "tank_arm": (0.36, 0.72, 0.36),
          "large_4w_platform": (0.85, 0.20, 0.25), "transport_cart": (0.55, 0.45, 0.85)}


class DemoSensor:
    def __init__(self, name, topic_suffix, mount_xyz=(0, 0, 0), mount_rpy=(0, 0, 0), **cfg):
        self.name = name
        self.topic_suffix = topic_suffix
        self.cfg = cfg
        self.mount_xyz = np.array(mount_xyz, float)
        self.mount_rpy = np.array(mount_rpy, float)
        self.rate_hz = cfg.get("rate_hz", 4.0)


class DemoRobot:
    def __init__(self, rtype: str, rid: str, index: int):
        self.type = rtype
        self.id = rid
        self.index = index
        self.kind = KIND_OF[rtype]
        self.pose = np.zeros(6)
        self.battery = 1.0
        self.payload = 0
        self.capacity = {"drone_scout": 0, "drone_picker": 6, "small_4w_arm": 40,
                         "tank_arm": 30, "large_4w_platform": 160, "transport_cart": 200}[rtype]
        self.q = np.zeros(3)          # arm: yaw, shoulder, elbow
        self.ee = np.zeros(3)
        self.held = -1
        self.status = "idle"
        self.task = ""
        self.path: list = []
        self.sensors: dict = {}
        if self.kind == "drone":
            self.sensors["camera"] = DemoSensor("camera", "camera/image", (0.18, 0, -0.05),
                                                (0, 0.35, 0), fov_deg=70, rate_hz=3)
            self.sensors["depth"] = DemoSensor("depth", "camera/depth", (0.18, 0, -0.05), (0, 0.35, 0))
            self.sensors["detector"] = DemoSensor("detector", "camera/detections")
        else:
            self.sensors["camera"] = DemoSensor("camera", "camera/image", (0.3, 0, 1.0),
                                                (0, 0.15, 0), fov_deg=60, rate_hz=3)
            self.sensors["detector"] = DemoSensor("detector", "camera/detections")
        if rtype in ("tank_arm", "large_4w_platform"):
            self.sensors["lidar"] = DemoSensor("lidar", "lidar/points", (0.4, 0, 0.9), rate_hz=5)
        self._vis = self._make_visuals()

    @property
    def has_arm(self):
        return self.type in ("drone_picker", "small_4w_arm", "tank_arm", "large_4w_platform")

    def arm_dims(self):
        if self.kind == "drone":
            return (0.0, 0.0, -0.1), 0.35, 0.3
        if self.type == "large_4w_platform":
            return (0.6, 0.0, 1.25), 0.8, 0.7
        if self.type == "tank_arm":
            return (0.15, 0.0, 0.62), 0.6, 0.55
        return (0.2, 0.0, 0.72), 0.6, 0.55

    def _make_visuals(self):
        acc = ACCENT[self.type]
        white = (0.93, 0.94, 0.95, 1)
        dark = (0.13, 0.14, 0.15, 1)
        grey = (0.55, 0.57, 0.60, 1)
        v = []
        if self.kind == "drone":
            big = self.type == "drone_picker"
            s = 1.35 if big else 1.0
            v.append(_vis("base_link", "box", (0.30 * s, 0.22 * s, 0.10 * s), color=white))
            v.append(_vis("base_link", "box", (0.18 * s, 0.14 * s, 0.05 * s), _T(0, 0, 0.07 * s), color=acc))
            v.append(_vis("base_link", "sphere", (0.05 * s,), _T(0.17 * s, 0, -0.03), color=dark,
                          material="metal"))
            for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
                d = np.array([sx, sy, 0.0]) / math.sqrt(2)
                v.append(_vis("base_link", "cylinder", (0.016 * s, 0.30 * s),
                              _T(*(d * 0.17 * s)) @ _rot_to(d), color=dark))
                v.append(_vis("base_link", "cylinder", (0.03 * s, 0.05 * s),
                              _T(*(d[:2] * 0.32 * s), 0.02), color=grey, material="metal"))
                v.append(_vis(f"rotor_{i}", "cylinder", (0.13 * s, 0.01),
                              _T(*(d[:2] * 0.32 * s), 0.055), color=dark))
                v.append(_vis("base_link", "sphere", (0.012,), _T(*(d[:2] * 0.40 * s), 0.0),
                              color=(0.2, 1.0, 0.4) if sx > 0 else (1.0, 0.2, 0.2), emissive=1.0))
            for sy in (-1, 1):   # landing skids
                v.append(_vis("base_link", "cylinder", (0.01, 0.3 * s), _T(0, sy * 0.1 * s, -0.12 * s) @
                              _rot_to(np.array([1.0, 0, 0])), color=dark))
        else:
            dims = {"small_4w_arm": (1.0, 0.68, 0.32, 0.18), "tank_arm": (1.0, 0.6, 0.30, 0.0),
                    "large_4w_platform": (2.6, 1.9, 0.45, 0.33), "transport_cart": (1.2, 0.8, 0.3, 0.2)}
            L, W, H, wr = dims[self.type]
            zb = (wr if wr else 0.18) + H / 2
            v.append(_vis("base_link", "box", (L, W, H), _T(0, 0, zb), color=acc))
            v.append(_vis("base_link", "box", (L * 0.92, W * 0.86, 0.04), _T(0, 0, zb + H / 2 + 0.02),
                          color=(0.18, 0.19, 0.21, 1)))
            v.append(_vis("base_link", "box", (0.04, W * 0.6, H * 0.4), _T(L / 2 + 0.02, 0, zb),
                          color=(1.0, 0.95, 0.75, 1), emissive=0.6))   # headlight bar
            if self.type == "tank_arm":
                for sy in (-1, 1):
                    v.append(_vis("track_l" if sy > 0 else "track_r", "box", (L * 1.05, 0.16, 0.26),
                                  _T(0, sy * (W / 2 + 0.06), 0.13), color=dark))
                    for k in range(4):
                        v.append(_vis("base_link", "cylinder", (0.1, 0.17),
                                      _T((k - 1.5) * L * 0.3, sy * (W / 2 + 0.06), 0.12) @ _rx(math.pi / 2),
                                      color=grey, material="metal"))
            else:
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        v.append(_vis("wheel", "cylinder", (wr, wr * 0.8),
                                      _T(sx * L * 0.36, sy * (W / 2 + wr * 0.45), wr) @ _rx(math.pi / 2),
                                      color=dark))
                        v.append(_vis("base_link", "cylinder", (wr * 0.5, wr * 0.82),
                                      _T(sx * L * 0.36, sy * (W / 2 + wr * 0.45), wr) @ _rx(math.pi / 2),
                                      color=grey, material="metal"))
            if self.type == "large_4w_platform":       # bin + mast + canopy
                v.append(_vis("base_link", "box", (1.1, 1.2, 0.55), _T(-0.6, 0, zb + H / 2 + 0.3),
                              color=(0.72, 0.50, 0.28, 1)))
                v.append(_vis("base_link", "cylinder", (0.04, 1.4), _T(0.9, 0.7, zb + 0.9), color=grey,
                              material="metal"))
                v.append(_vis("base_link", "box", (1.0, 1.6, 0.04), _T(0.6, 0, zb + 1.6), color=white))
            # mast + sensor head
            v.append(_vis("base_link", "cylinder", (0.025, 0.5), _T(-L * 0.3, 0, zb + H / 2 + 0.25),
                          color=grey, material="metal"))
            v.append(_vis("base_link", "box", (0.12, 0.2, 0.08), _T(-L * 0.3, 0, zb + H / 2 + 0.52),
                          color=dark))
            v.append(_vis("base_link", "sphere", (0.03,), _T(-L * 0.3, 0, zb + H / 2 + 0.6),
                          color=(0.2, 0.8, 1.0), emissive=0.8))
        if self.has_arm:
            sh, l1, l2 = self.arm_dims()
            v.append(_vis("arm_base", "cylinder", (0.07, 0.1), _T(0, 0, 0.05), color=grey, material="metal"))
            v.append(_vis("upper_arm", "cylinder", (0.04, l1), _T(0, 0, l1 / 2), color=white))
            v.append(_vis("upper_arm", "sphere", (0.055,), color=dark))
            v.append(_vis("forearm", "cylinder", (0.032, l2), _T(0, 0, l2 / 2), color=white))
            v.append(_vis("forearm", "sphere", (0.045,), color=dark))
            v.append(_vis("tool0", "box", (0.07, 0.09, 0.06), color=acc))
            for sy in (-1, 1):
                v.append(_vis("tool0", "box", (0.015, 0.012, 0.07), _T(0, sy * 0.035, 0.055), color=dark))
        return v

    def visuals(self):
        return self._vis

    def link_transforms(self) -> dict:
        B = pose_matrix(self.pose)
        out = {"base_link": B}
        for i in range(4):
            out[f"rotor_{i}"] = B
        out["track_l"] = out["track_r"] = out["wheel"] = B
        if self.has_arm:
            sh, l1, l2 = self.arm_dims()
            yaw, s, e = self.q
            Ab = B @ _T(*sh) @ _rz(yaw)
            out["arm_base"] = Ab
            U = Ab @ _T(0, 0, 0.08) @ _ry(s)
            out["upper_arm"] = U
            F = U @ _T(0, 0, l1) @ _ry(e)
            out["forearm"] = F
            tool = F @ _T(0, 0, l2)
            out["tool0"] = tool
            self.ee = tool[:3, 3].copy()
        return out

    def solve_arm(self, target: np.ndarray) -> bool:
        """Analytic 2-link planar IK in the arm's yaw plane (demo only)."""
        sh, l1, l2 = self.arm_dims()
        B = pose_matrix(self.pose)
        base = (B @ np.r_[sh[0], sh[1], sh[2] + 0.08, 1.0])[:3]
        d = target - base
        local = B[:3, :3].T @ d
        yaw = math.atan2(local[1], local[0])
        r = math.hypot(local[0], local[1])
        z = local[2]
        D = (r * r + z * z - l1 * l1 - l2 * l2) / (2 * l1 * l2)
        ok = abs(D) <= 1.0
        D = max(-1.0, min(1.0, D))
        e = math.acos(D)
        # angle from +z axis toward the target (rotation about y)
        phi = math.atan2(r, z)
        s = phi - math.atan2(l2 * math.sin(e), l1 + l2 * math.cos(e))
        self.q = np.array([yaw, s, e])
        return ok


def _rz(a):
    m = np.eye(4); c, s = math.cos(a), math.sin(a)
    m[0, 0], m[0, 1], m[1, 0], m[1, 1] = c, -s, s, c
    return m


def _ry(a):
    m = np.eye(4); c, s = math.cos(a), math.sin(a)
    m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    return m


class _DemoBrain:
    def __init__(self, name):
        self.type_name = name
        self.status_text = ""
        self.trace: list[dict] = []


# ======================================================================= sim
DEFAULT_FLEET = (("scout", "drone_scout", 2), ("picker_drone", "drone_picker", 2),
                 ("harvester", "small_4w_arm", 2), ("tank", "tank_arm", 1),
                 ("platform", "large_4w_platform", 1))


class DemoScene:
    """Simulation look-alike (see module docstring)."""

    is_demo = True
    BRAIN_TYPES = ["fsm", "bt", "llm", "hybrid", "mpc", "rl", "vla", "diffusion"]
    ALLOCATORS = ["greedy", "hungarian", "auction", "llm"]

    def __init__(self, cfg: dict | None = None, seed: int = 42):
        self.cfg = dict(cfg or {})
        self.dt = float(self.cfg.get("dt", 0.05))
        self.allocator = "hungarian"
        self.geometry_version = 1
        self._seed = seed
        from agsim.core.bus import LocalBus
        self.bus = LocalBus()
        self.reset(seed)

    # -------------------------------------------------------------- lifecycle
    def reset(self, seed: int | None = None) -> None:
        seed = self._seed if seed is None else int(seed)
        self._seed = seed
        self.rng = np.random.default_rng(seed + 1)
        self.env = DemoEnv(self.cfg.get("environment", {}), seed)
        self.t = 0.0
        self.n_steps = 0
        self.robots: list[DemoRobot] = []
        self.brains: dict = {}
        i = 0
        for name, rtype, count in self.cfg.get("fleet", DEFAULT_FLEET):
            for k in range(count):
                rb = DemoRobot(rtype, f"{name}_{k}", i)
                self.robots.append(rb)
                self.brains[rb.id] = _DemoBrain("llm" if (rtype == "small_4w_arm" and k == 0) else "fsm")
                i += 1
        self.robot_by_id = {r.id: r for r in self.robots}
        self.events: list[dict] = []
        self.tasks: list[dict] = []
        self.belief_pos = np.zeros((0, 3))
        self.belief_status = np.zeros(0, np.int8)
        self.belief_gt = np.zeros(0, np.int32)
        self._seen = np.zeros(self.env.fruit_pos.shape[0], bool)
        self.stats = {"pick_attempts": 0, "pick_success": 0, "energy_wh": 0.0, "distance_m": 0.0}
        e = self.env
        L = (e.tpr - 1) * e.tree_sp
        self._plan = {}
        for r in self.robots:
            lane = r.index % (e.rows_n + 1)
            y = (lane - 0.5) * e.row_sp
            if r.kind == "drone":
                r.pose[:] = (-3.0 + r.index * 0.8, y, 0.0, 0, 0, 0)
                self._plan[r.id] = {"mode": "takeoff", "lane": lane, "x_goal": L + 1.0, "dir": 1}
            else:
                lane = (r.index % (e.rows_n - 1)) + 1
                y = (lane - 0.5) * e.row_sp
                r.pose[:] = (-4.0 - (r.index % 2) * 1.5, y, 0.0, 0, 0, 0)
                self._plan[r.id] = {"mode": "drive", "lane": lane, "x_goal": 0.0, "dir": 1, "slot": 0}
            r.link_transforms()
        for i, r in enumerate(self.robots):
            self.tasks.append({"id": i, "kind": "scout_tree" if r.type == "drone_scout" else "harvest_tree_side",
                               "assigned_to": r.id, "status": "active", "target": r.pose[:3].copy()})
        self._last_sensor_t = -1.0
        self.geometry_version += 1

    def close(self):
        pass

    # -------------------------------------------------------------- hot swaps
    def set_brain(self, robot_id: str, brain_cfg) -> None:
        name = brain_cfg["type"] if isinstance(brain_cfg, dict) else str(brain_cfg)
        self.brains[robot_id] = _DemoBrain(name)
        self._event("brain_swapped", robot_id=robot_id, brain=name)

    def set_allocator(self, name: str) -> None:
        self.allocator = name
        self._event("allocator_swapped", allocator=name)

    def available_brains(self):
        return list(self.BRAIN_TYPES)

    def available_allocators(self):
        return list(self.ALLOCATORS)

    # -------------------------------------------------------------- stepping
    def _event(self, typ, **kw):
        d = {"t": round(self.t, 2), "type": typ}
        d.update(kw)
        self.events.append(d)
        if len(self.events) > 200:
            del self.events[:100]

    def step(self) -> None:
        dt = self.dt
        self.t += dt
        self.n_steps += 1
        e = self.env
        # falling fruit
        fall = np.nonzero(e.fruit_vz != 0)[0]
        if len(fall):
            e.fruit_vz[fall] -= 9.81 * dt
            e.fruit_pos[fall, 2] += e.fruit_vz[fall] * dt
            land = fall[e.fruit_pos[fall, 2] <= e.fruit_radius[fall]]
            e.fruit_pos[land, 2] = e.fruit_radius[land]
            e.fruit_vz[land] = 0.0
        for r in self.robots:
            self._step_robot(r, dt)
        if self.t - self._last_sensor_t >= 0.33:
            self._last_sensor_t = self.t
            self._publish_sensors()

    def _drive_to(self, r, goal_xy, speed, dt, z=None):
        d = np.asarray(goal_xy) - r.pose[:2]
        dist = float(np.hypot(*d))
        if dist > 1e-3:
            yaw_goal = math.atan2(d[1], d[0])
            dy = (yaw_goal - r.pose[5] + math.pi) % (2 * math.pi) - math.pi
            r.pose[5] += max(-2.0 * dt, min(2.0 * dt, dy))
            step = min(dist, speed * dt) * (1.0 if abs(dy) < 0.6 or r.kind == "drone" else 0.3)
            r.pose[0] += math.cos(yaw_goal) * step if r.kind == "drone" else math.cos(r.pose[5]) * step
            r.pose[1] += math.sin(yaw_goal) * step if r.kind == "drone" else math.sin(r.pose[5]) * step
            self.stats["distance_m"] += step
        if z is not None:
            r.pose[2] += max(-1.0 * dt, min(1.0 * dt, z - r.pose[2]))
        return dist

    def _step_robot(self, r: DemoRobot, dt):
        e = self.env
        p = self._plan[r.id]
        L = (e.tpr - 1) * e.tree_sp
        power = {"drone": 0.00025, "small_4w": 0.00006, "tank": 0.00007, "large_4w": 0.00005}[r.kind]
        r.battery = max(0.05, r.battery - power * dt * (1.0 + 0.5 * (r.held >= 0)))
        self.stats["energy_wh"] += power * dt * 400
        task = self.tasks[r.index]
        if r.kind == "drone":
            hover_z = 3.6 + 0.4 * (r.index % 2)
            bob = 0.04 * math.sin(self.t * 2.3 + r.index)
            r.pose[3] = 0.04 * math.sin(self.t * 1.7 + r.index)
            r.pose[4] = 0.05 * math.cos(self.t * 1.3 + r.index)
            if p["mode"] == "takeoff":
                r.status = "taking off"
                r.pose[2] += 1.0 * dt
                if r.pose[2] >= hover_z:
                    p["mode"] = "sweep"
            elif p["mode"] == "sweep":
                y = (p["lane"] - 0.5) * e.row_sp
                gx = p["x_goal"]
                if r.type == "drone_picker" and r.held < 0 and r.payload < r.capacity:
                    tgt = self._pick_target(r, radius=2.2)
                    if tgt >= 0:
                        p["mode"] = "approach"; p["fruit"] = tgt
                spd = 1.4 if r.type == "drone_scout" else 0.9
                dist = self._drive_to(r, (gx, y), spd, dt, z=hover_z + bob)
                r.status = f"scanning lane {p['lane']}" if r.type == "drone_scout" else "searching for ripe fruit"
                r.task = f"scout_tree row {p['lane']}"
                task["target"] = np.array([gx, y, hover_z])
                r.path = [r.pose[:3].copy(), np.array([gx, y, hover_z])]
                if dist < 0.3:
                    p["lane"] = (p["lane"] + 2) % (e.rows_n + 1)
                    p["x_goal"] = -2.0 if p["x_goal"] > L / 2 else L + 2.0
                    self._event("lane_done", robot_id=r.id, lane=p["lane"])
                if r.payload >= r.capacity > 0:
                    p["mode"] = "unload"
            elif p["mode"] == "approach":
                f = p["fruit"]
                fp = e.fruit_pos[f]
                if e.fruit_state[f] != FS.ON_TREE:
                    p["mode"] = "sweep"; return
                side = 1.0 if r.pose[1] > fp[1] else -1.0
                goal = fp + np.array([0.0, side * 0.55, 0.12])
                d = goal - r.pose[:3]
                dist = float(np.linalg.norm(d))
                r.pose[:3] += d / max(dist, 1e-6) * min(dist, 0.8 * dt)
                r.pose[5] += ((math.atan2(-side, 0) - r.pose[5] + math.pi) % (2 * math.pi) - math.pi) * dt * 2
                r.solve_arm(fp)
                r.status = f"approaching fruit #{f}"
                r.task = f"pick_fruit {f}"
                task["target"] = fp.copy()
                r.path = [r.pose[:3].copy(), fp.copy()]
                if dist < 0.05:
                    self._grasp(r, f)
                    p["mode"] = "sweep"
            elif p["mode"] == "unload":
                b = min(e.bins(), key=lambda b: np.hypot(b["pos"][0] - r.pose[0], b["pos"][1] - r.pose[1]))
                dist = self._drive_to(r, b["pos"][:2], 2.0, dt, z=2.0)
                r.status = f"flying to bin {b['id']}"
                r.task = f"unload bin {b['id']}"
                task["target"] = np.array(b["pos"], float) + (0, 0, 0.6)
                r.path = [r.pose[:3].copy(), task["target"]]
                if dist < 0.3:
                    self._unload(r, b)
                    p["mode"] = "sweep"
            self._carry(r)
            r.link_transforms()
            return
        # ---------------- ground robots
        lane = p["lane"]
        y = (lane - 0.5) * e.row_sp
        if p["mode"] == "drive":
            gx = p["x_goal"]
            dist = self._drive_to(r, (gx, y), 0.9 if r.kind != "large_4w" else 0.6, dt)
            r.status = f"driving lane {lane}"
            r.task = f"harvest_tree_side lane {lane}"
            task["target"] = np.array([gx, y, 0.5])
            r.path = [r.pose[:3].copy(), np.array([gx, y, 0.05])]
            if dist < 0.1:
                p["mode"] = "pick"; p["t0"] = self.t
            r.q = r.q * (1 - dt * 2) + np.array([0, 0.3, 1.2]) * dt * 2
        elif p["mode"] == "pick":
            if r.held < 0 and "fruit" not in p:
                f = self._pick_target(r, radius=1.35 if r.kind != "large_4w" else 1.8)
                if f < 0 or r.payload >= r.capacity:
                    p["x_goal"] = r.pose[0] + 1.2
                    if p["x_goal"] > L + 1.5 or r.payload >= r.capacity:
                        p["mode"] = "unload" if r.payload > 0 else "turn"
                    else:
                        p["mode"] = "drive"
                    r.link_transforms()
                    return
                p["fruit"] = f; p["t0"] = self.t
                self.stats["pick_attempts"] += 1
            if "fruit" in p:
                f = p["fruit"]
                fp = e.fruit_pos[f]
                q_old = r.q.copy()
                r.solve_arm(fp)
                k = min(1.0, (self.t - p["t0"]) / 1.2)
                r.q = q_old + (r.q - q_old) * min(1.0, dt * 6)
                r.status = f"picking fruit #{f}"
                r.task = f"pick_fruit {f}"
                task["target"] = fp.copy()
                r.path = []
                if k >= 1.0:
                    self._grasp(r, f)
                    del p["fruit"]
            self._carry(r)
        elif p["mode"] in ("unload", "turn"):
            b = min(e.bins(), key=lambda b: np.hypot(b["pos"][0] - r.pose[0], b["pos"][1] - r.pose[1]))
            goal = (b["pos"][0] + (1.6 if b["pos"][0] < 0 else -1.6), b["pos"][1])
            if p["mode"] == "turn":
                goal = (L + 3.5, y)
            dist = self._drive_to(r, goal, 1.0, dt)
            r.status = f"hauling {r.payload} fruit to bin {b['id']}" if p["mode"] == "unload" else "turning at headland"
            r.task = f"unload bin {b['id']}" if p["mode"] == "unload" else "goto headland"
            task["target"] = np.array([goal[0], goal[1], 0.4])
            r.path = [r.pose[:3].copy(), task["target"]]
            if dist < 0.3:
                if p["mode"] == "unload":
                    self._unload(r, b)
                newlane = ((lane + 1) % (e.rows_n - 1)) + 1
                p.update(mode="drive", lane=newlane,
                         x_goal=0.0 if r.pose[0] < L / 2 else L)
        r.link_transforms()

    def _pick_target(self, r, radius):
        e = self.env
        d2 = np.sum((e.fruit_pos[:, :2] - r.pose[:2]) ** 2, axis=1)
        cand = np.nonzero((d2 < radius * radius) & (e.fruit_state == FS.ON_TREE) & (e.fruit_ripeness > 0.55))[0]
        if r.kind == "drone":
            cand = cand[np.abs(e.fruit_pos[cand, 2] - r.pose[2]) < 1.8]
        else:
            cand = cand[(e.fruit_pos[cand, 2] < 2.2) & (np.abs(e.fruit_pos[cand, 1] - r.pose[1]) > 0.2)]
        if len(cand) == 0:
            return -1
        return int(cand[np.argmin(d2[cand])])

    def _grasp(self, r, f):
        e = self.env
        u = self.rng.random()
        if u < 0.08:
            e.fruit_state[f] = FS.DROPPED
            e.fruit_vz[f] = -0.01
            e.fruit_bruise[f] = 0.6
            self._event("fruit_dropped", robot_id=r.id, fruit_id=int(f))
            if r.kind == "drone":
                self.stats["pick_attempts"] += 1
            return
        e.fruit_state[f] = FS.DETACHED_HELD
        r.held = f
        r._hold_t = self.t
        self.stats["pick_attempts"] += r.kind == "drone"
        self._event("fruit_detached", robot_id=r.id, fruit_id=int(f))
        self._mark_belief(f, 3)

    def _carry(self, r):
        e = self.env
        if r.held >= 0:
            f = r.held
            e.fruit_pos[f] = r.ee - np.array([0, 0, 0.04])
            if self.t - r._hold_t > 0.9:
                if self.rng.random() < 0.06:
                    e.fruit_state[f] = FS.DAMAGED
                    e.fruit_bruise[f] = 0.9
                    self._event("fruit_damaged", robot_id=r.id, fruit_id=int(f))
                else:
                    e.fruit_state[f] = FS.IN_BIN
                    self.stats["pick_success"] += 1
                    self._event("fruit_picked", robot_id=r.id, fruit_id=int(f))
                r.payload += 1
                r.held = -1
                if r.id in self.brains and self.brains[r.id].type_name in ("llm", "hybrid"):
                    b = self.brains[r.id]
                    b.trace.append({"t": round(self.t, 1), "kind": "thought",
                                    "text": f"Picked fruit {f}. Payload {r.payload}/{r.capacity}. "
                                            "Next: nearest confirmed ripe fruit on this side."})
                    b.trace.append({"t": round(self.t, 1), "kind": "tool_call", "name": "pick_visible",
                                    "args": {"tree_id": int(e.fruit_tree[f]), "side": 1, "max_fruits": 3}})
                    b.trace = b.trace[-60:]

    def _unload(self, r, b):
        b["count"] += r.payload
        self._event("unloaded", robot_id=r.id, bin_id=b["id"], n=r.payload)
        r.payload = 0

    def _mark_belief(self, f, status):
        idx = np.nonzero(self.belief_gt == f)[0]
        if len(idx):
            self.belief_status[idx] = status

    # -------------------------------------------------------------- sensors
    def _publish_sensors(self):
        e = self.env
        for r in self.robots:
            cam = r.sensors.get("camera")
            if cam is None:
                continue
            R = rpy_matrix(*r.pose[3:]) @ rpy_matrix(*cam.mount_rpy)
            eye = r.pose[:3] + rpy_matrix(*r.pose[3:]) @ cam.mount_xyz
            fwd, left, up = R[:, 0], R[:, 1], R[:, 2]
            d = e.fruit_pos - eye
            z = d @ fwd
            ok = (z > 0.3) & (z < 6.0) & (e.fruit_state == FS.ON_TREE)
            W, H = 160, 120
            fx = W / 2 / math.tan(math.radians(cam.cfg.get("fov_deg", 60)) / 2)
            u = W / 2 - (d @ left) / np.maximum(z, 1e-3) * fx
            v = H / 2 - (d @ up) / np.maximum(z, 1e-3) * fx
            ok &= (u > 0) & (u < W) & (v > 0) & (v < H)
            idx = np.nonzero(ok)[0]
            # belief: scouts (and everyone) add detections
            new = idx[~self._seen[idx]]
            if len(new):
                take = new[self.rng.random(len(new)) < 0.6]
                self._seen[take] = True
                self.belief_pos = np.r_[self.belief_pos, e.fruit_pos[take] + self.rng.normal(0, 0.02, (len(take), 3))]
                st = np.where(e.fruit_ripeness[take] > 0.55, 1, 0).astype(np.int8)
                self.belief_status = np.r_[self.belief_status, st]
                self.belief_gt = np.r_[self.belief_gt, take.astype(np.int32)]
            sel = self.robots.index(r) == 0 or True
            if not sel:
                continue
            # synthetic RGB: sky / canopy gradient + fruit discs
            img = np.empty((H, W, 3), np.uint8)
            vv = np.linspace(0, 1, H)[:, None]
            img[:] = (np.array([60, 110, 45]) * (0.6 + 0.4 * vv[..., None]) +
                      self.rng.integers(0, 18, (H, W, 1))).astype(np.uint8)
            depth = np.full((H, W), 6.0, F32) - vv.astype(F32) * 2
            dets = []
            order = idx[np.argsort(-z[idx])]
            yy, xx = np.mgrid[0:H, 0:W]
            from .scene import ripeness_rgb
            for f in order[:80]:
                rad = max(1.5, e.fruit_radius[f] / z[f] * fx)
                m = (xx - u[f]) ** 2 + (yy - v[f]) ** 2 < rad * rad
                img[m] = (ripeness_rgb(e.fruit_ripeness[f]) * 255).astype(np.uint8)
                depth[m] = z[f]
                if self.rng.random() < 0.8:
                    dets.append(Detection(int(f), (u[f] - rad, v[f] - rad, u[f] + rad, v[f] + rad),
                                          float(0.5 + 0.5 * self.rng.random()), e.fruit_pos[f].copy(),
                                          np.eye(3) * 1e-4, 0.7, float(e.fruit_ripeness[f])))
            K = np.array([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]])
            hdr = Header(self.t, f"{r.id}/camera_link")
            self.bus.publish(f"/{r.id}/camera/image", ImageMsg(hdr, img, K))
            if "depth" in r.sensors:
                self.bus.publish(f"/{r.id}/camera/depth", DepthMsg(hdr, depth, K))
            self.bus.publish(f"/{r.id}/camera/detections",
                             DetectionsMsg(hdr, dets, np.r_[eye, r.pose[3:]]))
            if "lidar" in r.sensors:
                # sample hits on nearby foliage spheres (sensor frame)
                g = e.geometry
                dd = np.linalg.norm(g.sphere_center[:, :2] - r.pose[:2], axis=1)
                near = np.nonzero(dd < 7.0)[0]
                if len(near):
                    k = self.rng.integers(0, len(near), 600)
                    dirs = self.rng.normal(size=(600, 3)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
                    pts = g.sphere_center[near[k]] + dirs * g.sphere_radius[near[k], None]
                    Rb = rpy_matrix(*r.pose[3:])
                    origin = r.pose[:3] + Rb @ r.sensors["lidar"].mount_xyz
                    local = (pts - origin) @ Rb
                    self.bus.publish(f"/{r.id}/lidar/points",
                                     PointCloudMsg(Header(self.t, f"{r.id}/lidar_link"), local.astype(F32)))

    # -------------------------------------------------------------- outputs
    def metrics(self) -> dict:
        hs = self.env.harvest_summary()
        att = max(self.stats["pick_attempts"], 1)
        return {"t": self.t, "harvested": hs["in_bin"], "dropped": hs["dropped"],
                "damaged": hs["damaged"], "on_tree": hs["on_tree"], "held": hs["held"],
                "pick_attempts": self.stats["pick_attempts"],
                "pick_success_rate": self.stats["pick_success"] / att,
                "energy_wh": self.stats["energy_wh"], "distance_m": self.stats["distance_m"],
                "belief_size": int(len(self.belief_pos)),
                "throughput_per_h": hs["in_bin"] / max(self.t, 1e-6) * 3600.0}

    def snapshot(self) -> dict:
        e = self.env
        robots = []
        for r in self.robots:
            b = self.brains[r.id]
            b.status_text = r.status
            robots.append({
                "id": r.id, "kind": r.kind, "type": r.type, "index": r.index,
                "pose": r.pose.copy(), "pose_est": r.pose + np.r_[self.rng.normal(0, 0.03, 3), 0, 0, 0],
                "link_tf": r.link_transforms(), "joint_pos": r.q.copy(), "ee_pos": r.ee.copy(),
                "tool_state": "holding" if r.held >= 0 else "open", "held_fruit": int(r.held),
                "battery": r.battery, "payload": r.payload, "payload_capacity": r.capacity,
                "status": r.status, "brain": b.type_name, "task": r.task, "collided": False,
                "path": [np.asarray(p, float) for p in r.path],
            })
        tasks = [{"id": t["id"], "kind": t["kind"], "assigned_to": t["assigned_to"],
                  "status": t["status"], "target": np.asarray(t["target"], float)} for t in self.tasks]
        return {
            "t": self.t, "step": self.n_steps, "wall_fps": 0.0, "robots": robots,
            "fruit": {"pos": e.fruit_pos, "state": e.fruit_state, "ripeness": e.fruit_ripeness,
                      "radius": e.fruit_radius, "bruise": e.fruit_bruise},
            "geometry_version": self.geometry_version,
            "belief": {"est_pos": self.belief_pos, "status": self.belief_status},
            "tasks": tasks, "events": self.events[-50:], "metrics": self.metrics(),
            "brain_traces": {rid: b.trace[-20:] for rid, b in self.brains.items()},
        }
