"""Vectorised *pick micro-environment* for fast learning (PPO / imitation).

Captures the core manipulation difficulty of a single fruit pick, for a batch of
``n_envs`` independent episodes stepped in lock-step with numpy (no Python loop
over envs). It is self-contained (does not need the orchard) so RL can run
~10^4-10^5 env-steps/s on one CPU core.

Physics (follows the difficulty model in ``agsim/world/base.py``; the world
team's ``agsim.world.orchard`` implementation did not exist when this was
written -> parameters are taken from that docstring + literature and can be
re-sampled from a real ``FruitField`` with :meth:`PickEnv.set_fruit_population`):

* Frame: world-aligned, origin at the *rest* peduncle anchor (point where the
  stem joins the branch), metres, z up. The robot approaches from -x.
* Compliant branch: the anchor is a branch tip with stiffness ``k_branch``
  (N/m). While a fruit is grasped and pulled with force F along unit vector d,
  the anchor deflects quasi-statically by ``min(F/k_branch, defl_max) * d``.
* Fruit on peduncle: spherical pendulum of length ``L = stem_len + radius``
  hanging from the anchor with rest direction ``u0`` (unit, anchor->fruit,
  tilted up to ``stem_tilt_max`` from straight down). Small-angle dynamics
  ``phi'' = -(g/L) phi - 2*zeta*w*phi' + wind/contact`` integrated with
  ``n_substeps`` semi-implicit Euler substeps (period 2*pi*sqrt(L/g), tested).
* Detachment (pull direction vs stem axis): with theta = angle between the
  pull direction d and the stem axis u (anchor->fruit; pulling *along* u is a
  straight axial pull away from the branch) the required force is
  ``F_req = F_axial * b / (b*cos(theta) + sin(theta))``  for cos(theta) >= 0,
  a linear axial/bending interaction criterion with ``b = bend_factor`` (< 1:
  bending detaches with less force). Optimum theta* = atan(1/b). For pulls
  toward the branch (cos(theta) < 0) only the bending component counts
  (cos clamped to 0); exactly the world model's ``detach_threshold_force``
  (agsim/world/orchard/env.py; cross-checked in the unit tests).
  Detach when applied force F >= F_req.
  ``F_axial ~ 26 - 12*ripeness (+N(0,2)) N`` clipped [6, 35] (apple
  pedicel tensile separation 10-30 N), ``bend_factor ~ U(0.4, 0.75)``.
* Grip slip: if F > ``F_slip`` (U(30,45) N) the fruit slips out of the gripper
  (grasp lost, bruise +0.1, reward -1).
* Cluster neighbours (0..3, at 6.5-10 cm, same branch): (a) knocked off by
  the snap-back when the target detaches with probability
  ``min(0.8, 0.35 * F / F_nb * prox)``, prox = 1 if touching
  (d < 1.15 (r + r_nb)) else 0.4 (same as the world model);
  (b) knocked off with prob 0.5 per step if the end effector (sphere r_ee=2 cm)
  touches them faster than 0.25 m/s.
* Occluders: 3-6 leaf spheres (pushable, cause observation noise
  ``sigma = 5 mm + 40 mm * occlusion`` on the fruit position and shake the
  fruit when touched) and, with prob ``p_branch``, a *rigid* branch capsule
  across the straight approach path (ee cannot penetrate: the move is
  rejected and the step counts as ``blocked``).
* Bruising: grasp contact speed above 0.3 m/s adds bruise 0.5*(v-0.3).

Action (n, 5) in [-1, 1]:
  ``[dx, dy, dz, grip, force]``; ee displacement = a[:3]*v_max*dt
  (v_max = 0.5 m/s, dt = 0.1 s); grip > 0 closes (grasps if fruit within
  ``r_fruit + 1.5 cm`` of the ee tip), grip < -0.5 releases; while grasped,
  pull direction = unit(a[:3]) (no pull if |a[:3]| < 0.1) and pull force
  F = (a[4]+1)/2 * F_max (F_max = 50 N).

Observation (n, OBS_DIM=27) float32, SI units, positions relative to ee:
  0:3 fruit centre - ee (noisy) | 3:6 fruit velocity (noisy) |
  6:9 stem axis estimate (unit anchor->fruit; noisy if stem observed else the
  prior (0,0,-1)) | 9:12 closest point of rigid branch axis - ee (0 if none) |
  12 branch radius | 13 branch flag | 14:17 nearest neighbour - ee (0 if none) |
  17 n_neighbours/3 | 18 grasped | 19 applied force / F_max | 20 ripeness |
  21 occlusion 0..1 | 22 t / T | 23 stem-observed flag |
  24:27 rigid branch axis unit vector (sign: y >= 0; 0 if none).
  :func:`make_obs` builds the same vector from simulator quantities (brains).

Reward: potential shaping 2*(d_prev - d) on ee-fruit distance (before grasp),
+1 grasp, +5 detach, -2 per knocked-off neighbour, -0.1 per blocked step,
-1 slip, -10*bruise, -0.001*F per pulling step, -0.01 per step.
Episode ends on detach, timeout (T = 80 steps) or ee > 0.8 m from fruit.
``info`` arrays: success (detached), clean (detached & no knock-off & bruise
< 0.05), knocked (count), blocked, grasped, slipped.
"""
from __future__ import annotations

import numpy as np

OBS_DIM = 27
ACT_DIM = 5
G = 9.81
V_MAX = 0.5
DT = 0.1
F_MAX = 50.0
R_EE = 0.02
MAX_NB = 3
KNOCK_COEFF = 0.35          # world default knock_coeff
N_LEAF = 6
OBS_NAMES = (["fruit_rel_x", "fruit_rel_y", "fruit_rel_z", "fruit_vx", "fruit_vy", "fruit_vz",
              "stem_x", "stem_y", "stem_z", "branch_rel_x", "branch_rel_y", "branch_rel_z",
              "branch_radius", "branch_flag", "nb_rel_x", "nb_rel_y", "nb_rel_z", "n_nb",
              "grasped", "force", "ripeness", "occlusion", "t_frac", "stem_observed",
              "branch_ax_x", "branch_ax_y", "branch_ax_z"])

DEFAULT_CFG = dict(
    horizon=80, p_branch=0.6, p_stem_observed=0.6, stem_tilt_max=0.6,
    n_substeps=8, zeta=0.08, wind_std=1.5, k_branch=(250.0, 700.0), defl_max=0.08,
    start_dist=(0.22, 0.38), p_neighbours=(0.25, 0.3, 0.3, 0.15),
)


def _unit(v, eps=1e-9):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + eps)


def point_segment(p, a, b):
    """Closest point on segment a-b to p (vectorised over leading dims) and distance."""
    ab = b - a
    t = np.clip(np.sum((p - a) * ab, -1) / (np.sum(ab * ab, -1) + 1e-12), 0.0, 1.0)
    c = a + t[..., None] * ab
    return c, np.linalg.norm(p - c, axis=-1)


def required_force(f_axial, bend, cos_t):
    """Detachment force (N) for a pull at angle theta to the stem axis (vectorised).
    Identical to the world model (agsim.world.orchard.env.detach_threshold_force):
    F* = F_axial * b / (b * max(cos theta, 0) + sin theta); inf when theta = pi."""
    cos_t = np.clip(cos_t, -1.0, 1.0)
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t ** 2))
    den = bend * np.maximum(cos_t, 0.0) + sin_t
    return np.where(den > 1e-9, f_axial * bend / np.maximum(den, 1e-9), np.inf)


def make_obs(fruit_rel, fruit_vel, stem_axis, branch_rel, branch_radius, branch_flag,
             nb_rel, n_nb, grasped, force, ripeness, occlusion, t_frac, stem_observed,
             branch_axis=(0.0, 0.0, 0.0)):
    """Assemble the (n, OBS_DIM) observation from (n, ...) arrays. Used by the env
    and by brains (which fill unknowns with priors, e.g. stem=(0,0,-1), flags 0)."""
    n = np.asarray(fruit_rel).reshape(-1, 3).shape[0]
    col = lambda x: np.broadcast_to(np.asarray(x, np.float64).reshape(-1, 1), (n, 1))
    vec = lambda x: np.broadcast_to(np.asarray(x, np.float64).reshape(-1, 3), (n, 3))
    return np.concatenate([vec(fruit_rel), vec(fruit_vel), vec(stem_axis), vec(branch_rel),
                           col(branch_radius), col(branch_flag), vec(nb_rel), col(n_nb / MAX_NB),
                           col(grasped), col(force / F_MAX), col(ripeness), col(occlusion),
                           col(t_frac), col(stem_observed), vec(branch_axis)], axis=1).astype(np.float32)


class PickEnv:
    """Batch of ``n_envs`` pick episodes. Gym-like (auto-reset):

    ``obs = env.reset(seed)``; ``obs, rew, done, info = env.step(action)``.
    Finished envs are reset automatically inside ``step``; ``info['final']``
    flags them and the info arrays hold the values of the finished episode.
    """

    obs_dim = OBS_DIM
    act_dim = ACT_DIM

    def __init__(self, n_envs: int = 16, cfg: dict | None = None, seed: int = 0):
        self.n = int(n_envs)
        self.cfg = {**DEFAULT_CFG, **(cfg or {})}
        self.T = int(self.cfg["horizon"])
        self.rng = np.random.default_rng(seed)
        self._population = None
        n = self.n
        z3 = lambda: np.zeros((n, 3))
        z = lambda: np.zeros(n)
        self.ee, self.anchor0, self.u0 = z3(), z3(), z3()
        self.phi, self.dphi = np.zeros((n, 2)), np.zeros((n, 2))
        self.defl = z3()
        self.L, self.radius, self.ripe, self.f_ax, self.bend, self.f_slip, self.k_b = (z() for _ in range(7))
        self.grasped = np.zeros(n, bool)
        self.force = z()
        self.t = np.zeros(n, int)
        self.bruise = z()
        self.knocked = np.zeros(n, int)
        self.blocked_steps = np.zeros(n, int)
        self.slipped = np.zeros(n, int)
        self.ever_grasped = np.zeros(n, bool)
        self.has_branch = np.zeros(n, bool)
        self.cap_a, self.cap_b, self.cap_r = z3(), z3(), z()
        self.nb_pos = np.zeros((n, MAX_NB, 3))
        self.nb_alive = np.zeros((n, MAX_NB), bool)
        self.nb_force = np.zeros((n, MAX_NB))
        self.leaf_c = np.zeros((n, N_LEAF, 3))
        self.leaf_r = np.zeros((n, N_LEAF))
        self.stem_obs = np.zeros(n, bool)
        self.stem_noise = z3()
        self.wind = np.zeros((n, 2))
        self.prev_dist = z()
        self.prev_ee = z3()

    # ------------------------------------------------------------------ setup
    def set_fruit_population(self, fruits) -> None:
        """Sample fruit parameters from a world ``FruitField`` (consistency with
        the orchard physics): stem_len, radius, ripeness, detach_force, bend_factor."""
        self._population = dict(stem=np.asarray(fruits.stem_len), radius=np.asarray(fruits.radius),
                                ripe=np.asarray(fruits.ripeness), f=np.asarray(fruits.detach_force),
                                bend=np.asarray(fruits.bend_factor))

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._reset_idx(np.arange(self.n))
        return self._obs()

    def _reset_idx(self, idx: np.ndarray) -> None:
        k = idx.size
        if k == 0:
            return
        r, c = self.rng, self.cfg
        if self._population is not None:
            j = r.integers(0, self._population["radius"].size, k)
            P = self._population
            stem, rad, ripe = P["stem"][j], P["radius"][j], P["ripe"][j]
            fax, bend = P["f"][j], P["bend"][j]
        else:
            stem = r.uniform(0.02, 0.04, k)
            rad = r.uniform(0.033, 0.045, k)
            ripe = r.uniform(0.3, 1.0, k)
            fax = np.clip(26.0 - 12.0 * ripe + r.normal(0, 2.0, k), 6.0, 35.0)
            bend = r.uniform(0.4, 0.75, k)
        self.radius[idx], self.ripe[idx], self.f_ax[idx], self.bend[idx] = rad, ripe, fax, bend
        self.L[idx] = stem + rad
        self.f_slip[idx] = r.uniform(30.0, 45.0, k)
        self.k_b[idx] = r.uniform(*c["k_branch"], k)
        tilt = r.uniform(0, c["stem_tilt_max"], k)
        az = r.uniform(-np.pi, np.pi, k)
        self.u0[idx] = np.stack([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), -np.cos(tilt)], 1)
        self.anchor0[idx] = 0.0
        self.phi[idx] = r.normal(0, 0.05, (k, 2))
        self.dphi[idx] = r.normal(0, 0.2, (k, 2))
        self.defl[idx] = 0.0
        fruit = self.L[idx, None] * self.u0[idx]
        # ee start: in front (-x) of the fruit, within a cone
        d0 = r.uniform(*c["start_dist"], k)
        dirn = _unit(np.stack([-np.ones(k), r.uniform(-0.5, 0.5, k), r.uniform(-0.4, 0.4, k)], 1))
        self.ee[idx] = fruit + d0[:, None] * dirn
        # rigid branch across the straight path (at 35-65 % of the way)
        hb = r.random(k) < c["p_branch"]
        s = r.uniform(0.35, 0.65, k)
        mid = self.ee[idx] + s[:, None] * (fruit - self.ee[idx]) + r.normal(0, 0.015, (k, 3))
        ang = r.uniform(-0.6, 0.6, k)          # tilt of branch axis in y-z plane
        ax = _unit(np.stack([r.uniform(-0.3, 0.3, k), np.cos(ang), np.sin(ang)], 1))
        half = r.uniform(0.15, 0.3, k)[:, None]
        self.has_branch[idx] = hb
        self.cap_a[idx] = np.where(hb[:, None], mid - half * ax, 0.0)
        self.cap_b[idx] = np.where(hb[:, None], mid + half * ax, 0.0)
        self.cap_r[idx] = np.where(hb, r.uniform(0.01, 0.025, k), 0.0)
        # cluster neighbours
        nn = r.choice(len(c["p_neighbours"]), k, p=c["p_neighbours"])
        alive = np.arange(MAX_NB)[None, :] < nn[:, None]
        nb_az = r.uniform(-np.pi, np.pi, (k, MAX_NB))
        nb_d = r.uniform(0.065, 0.10, (k, MAX_NB))
        nb_off = np.stack([np.cos(nb_az) * 0.6 + 0.5, np.sin(nb_az), r.uniform(-0.6, 0.3, (k, MAX_NB))], -1)
        self.nb_pos[idx] = fruit[:, None, :] + nb_d[..., None] * _unit(nb_off)
        self.nb_alive[idx] = alive
        self.nb_force[idx] = np.clip(26.0 - 12.0 * r.uniform(0.3, 1.0, (k, MAX_NB)) + r.normal(0, 2, (k, MAX_NB)), 6, 35)
        # leaves around the fruit
        nl = r.integers(3, N_LEAF + 1, k)
        lc = fruit[:, None, :] + r.normal(0, 0.07, (k, N_LEAF, 3)) + np.array([-0.04, 0, 0.02])
        lr = r.uniform(0.04, 0.08, (k, N_LEAF)) * (np.arange(N_LEAF)[None] < nl[:, None])
        self.leaf_c[idx], self.leaf_r[idx] = lc, lr
        self.stem_obs[idx] = r.random(k) < c["p_stem_observed"]
        self.stem_noise[idx] = r.normal(0, 0.15, (k, 3))
        self.wind[idx] = 0.0
        self.grasped[idx] = False
        self.ever_grasped[idx] = False
        self.force[idx] = 0.0
        self.t[idx] = 0
        self.bruise[idx] = 0.0
        self.knocked[idx] = 0
        self.blocked_steps[idx] = 0
        self.slipped[idx] = 0
        self.prev_dist[idx] = np.linalg.norm(self.ee[idx] - fruit, axis=1)

    # ------------------------------------------------------------------ state
    def anchor(self) -> np.ndarray:
        return self.anchor0 + self.defl

    def fruit_pos(self) -> np.ndarray:
        """Current fruit centre (n,3). When grasped the fruit moves with the ee."""
        u = self._stem_dir()
        return np.where(self.grasped[:, None], self.ee, self.anchor() + self.L[:, None] * u)

    def _stem_dir(self) -> np.ndarray:
        # rotate rest direction u0 by small angles phi about two axes orthogonal to u0
        e1 = _unit(np.cross(self.u0, np.array([0.0, 0.0, 1.0]) + 1e-6))
        e2 = np.cross(self.u0, e1)
        return _unit(self.u0 + np.tan(self.phi[:, :1]) * e1 + np.tan(self.phi[:, 1:]) * e2)

    def _fruit_vel(self) -> np.ndarray:
        e1 = _unit(np.cross(self.u0, np.array([0.0, 0.0, 1.0]) + 1e-6))
        e2 = np.cross(self.u0, e1)
        v = self.L[:, None] * (self.dphi[:, :1] * e1 + self.dphi[:, 1:] * e2)
        return np.where(self.grasped[:, None], 0.0, v)

    def occlusion(self) -> np.ndarray:
        """Fraction of the ee->fruit sight line blocked by leaves (0..1), approx:
        sum over leaves of chord overlap, clipped."""
        f = self.fruit_pos()
        _, d = point_segment(self.leaf_c, self.ee[:, None, :], f[:, None, :])
        cover = np.clip(1.0 - d / np.maximum(self.leaf_r, 1e-6), 0.0, 1.0) * (self.leaf_r > 0)
        return np.clip(cover.sum(1), 0.0, 1.0)

    def _obs(self) -> np.ndarray:
        r = self.rng
        f = self.fruit_pos()
        occ = self.occlusion()
        sig = 0.005 + 0.04 * occ
        fruit_rel = f - self.ee + r.normal(0, 1, (self.n, 3)) * sig[:, None]
        fvel = self._fruit_vel() + r.normal(0, 0.02, (self.n, 3))
        stem_true = _unit(f - self.anchor())
        stem_true = np.where(self.grasped[:, None], self.u0, stem_true)
        stem_est = np.where(self.stem_obs[:, None], _unit(stem_true + self.stem_noise),
                            np.array([0.0, 0.0, -1.0]))
        cp, _ = point_segment(self.ee, self.cap_a, self.cap_b)
        branch_rel = np.where(self.has_branch[:, None], cp - self.ee, 0.0)
        bax = _unit(self.cap_b - self.cap_a)
        bax = np.where(self.has_branch[:, None], bax * np.where(bax[:, 1:2] < 0, -1.0, 1.0), 0.0)
        dn = np.where(self.nb_alive, np.linalg.norm(self.nb_pos - self.ee[:, None], axis=-1), np.inf)
        j = np.argmin(dn, 1)
        nb_rel = self.nb_pos[np.arange(self.n), j] - self.ee
        any_nb = self.nb_alive.any(1)
        nb_rel = np.where(any_nb[:, None], nb_rel, 0.0)
        return make_obs(fruit_rel, fvel, stem_est, branch_rel, self.cap_r, self.has_branch.astype(float),
                        nb_rel, self.nb_alive.sum(1), self.grasped.astype(float), self.force, self.ripe,
                        occ, self.t / self.T, self.stem_obs.astype(float), bax)

    # ------------------------------------------------------------------ step
    def step(self, action: np.ndarray):
        n, c, r = self.n, self.cfg, self.rng
        a = np.clip(np.asarray(action, np.float64).reshape(n, ACT_DIM), -1.0, 1.0)
        rew = np.full(n, -0.01)
        dp = a[:, :3] * V_MAX * DT
        grip_close, grip_open = a[:, 3] > 0.0, a[:, 3] < -0.5
        F_cmd = (a[:, 4] + 1.0) * 0.5 * F_MAX
        fruit_before = self.fruit_pos()

        # ---------------- free ee motion (not grasped) with rigid-branch blocking
        free = ~self.grasped
        new_ee = self.ee + dp * free[:, None]
        _, dcap = point_segment(new_ee, self.cap_a, self.cap_b)
        _, dcap_mid = point_segment(0.5 * (new_ee + self.ee), self.cap_a, self.cap_b)
        blocked = free & self.has_branch & (np.minimum(dcap, dcap_mid) < self.cap_r + R_EE)
        new_ee = np.where(blocked[:, None], self.ee, new_ee)
        speed = np.linalg.norm(new_ee - self.ee, axis=1) / DT
        self.prev_ee = self.ee.copy()
        self.ee = new_ee
        self.blocked_steps += blocked
        rew -= 0.1 * blocked

        # ---------------- contact with neighbours (knock-off by fast contact)
        dn = np.linalg.norm(self.nb_pos - self.ee[:, None], axis=-1)
        touch = self.nb_alive & (dn < 0.04 + R_EE)
        fast = touch & (speed[:, None] > 0.25) & (r.random((n, MAX_NB)) < 0.5)
        self.nb_alive &= ~fast
        k1 = fast.sum(1)
        self.knocked += k1
        rew -= 2.0 * k1

        # ---------------- pendulum dynamics (fruit swing), leaves shake & ee pushes
        in_leaf = (np.linalg.norm(self.leaf_c - self.ee[:, None], axis=-1) < self.leaf_r).any(1)
        self.wind = 0.9 * self.wind + r.normal(0, c["wind_std"] * 0.3, (n, 2))
        dist_f = np.linalg.norm(fruit_before - self.ee, axis=1)
        push = free & (dist_f < self.radius + R_EE) & ~grip_close
        w2 = G / self.L
        w = np.sqrt(w2)
        h = DT / c["n_substeps"]
        u_ext = self.wind + in_leaf[:, None] * r.normal(0, 8.0, (n, 2))
        # contact push: impulse proportional to ee speed
        self.dphi += push[:, None] * r.normal(0, 1.0, (n, 2)) * speed[:, None] / np.maximum(self.L[:, None], 1e-3) * 0.3
        for _ in range(c["n_substeps"]):
            acc = -w2[:, None] * self.phi - 2 * c["zeta"] * w[:, None] * self.dphi + u_ext * free[:, None]
            self.dphi += h * acc
            self.phi += h * self.dphi
        self.phi = np.clip(self.phi, -1.0, 1.0)

        # ---------------- grasp
        fruit = self.fruit_pos()
        dist = np.linalg.norm(fruit - self.ee, axis=1)
        can = free & grip_close & (dist < self.radius + 0.015)
        rel_v = np.linalg.norm(self._fruit_vel() - (self.ee - self.prev_ee) / DT, axis=1)
        b_add = np.where(can, 0.5 * np.maximum(0.0, rel_v - 0.3), 0.0)
        new_grasp = can & ~self.ever_grasped
        rew += 1.0 * new_grasp
        self.ever_grasped |= can
        # snap ee onto the fruit centre at grasp; freeze swing
        self.ee = np.where(can[:, None], fruit, self.ee)
        self.u0 = np.where(can[:, None], _unit(fruit - self.anchor()), self.u0)
        self.phi[can] = 0.0
        self.dphi[can] = 0.0
        self.grasped |= can

        # ---------------- pull / detach (grasped envs, including just-grasped ones next step)
        held = self.grasped & ~can
        release = held & grip_open
        nd = np.linalg.norm(a[:, :3], axis=1)
        pulling = held & ~release & (nd > 0.1)
        d = _unit(a[:, :3])
        F = np.where(pulling, F_cmd, 0.0)
        self.force = F
        rew -= 0.001 * F
        cos_t = np.sum(d * self.u0, axis=1)
        F_req = required_force(self.f_ax, self.bend, cos_t)
        slip = pulling & (F > self.f_slip)
        detach = pulling & ~slip & (F >= F_req)
        # branch deflection (quasi-static, capped)
        defl = np.minimum(F / self.k_b, c["defl_max"])[:, None] * d
        self.defl = np.where(pulling[:, None], defl, 0.0 * self.defl)
        rest_fruit = self.anchor() + self.L[:, None] * self.u0
        self.ee = np.where(held[:, None] & ~release[:, None], rest_fruit, self.ee)
        # slip
        self.slipped += slip
        b_add += 0.1 * slip
        rew -= 1.0 * slip
        drop = slip | release
        self.grasped &= ~drop
        self.force = np.where(drop, 0.0, self.force)
        self.ee = np.where(drop[:, None], self.ee - np.array([0.03, 0.0, 0.0]), self.ee)
        self.defl = np.where(drop[:, None], 0.0, self.defl)
        # snap-back knock-off of neighbours at detachment (world model, env.py _knock_neighbours):
        # p = min(0.8, knock_coeff * F / F_nb * prox), prox = 1 touching (d < 1.15 (r_i + r_j)) else 0.4
        dnb = np.linalg.norm(self.nb_pos - (self.anchor0 + self.L[:, None] * self.u0)[:, None], axis=-1)
        prox = np.where(dnb < 1.15 * 2 * self.radius[:, None], 1.0, 0.4)
        p_knock = np.minimum(0.8, KNOCK_COEFF * F[:, None] / self.nb_force * prox)
        snap = detach[:, None] & self.nb_alive & (r.random((n, MAX_NB)) < p_knock)
        self.nb_alive &= ~snap
        k2 = snap.sum(1)
        self.knocked += k2
        rew -= 2.0 * k2
        rew += 5.0 * detach
        self.bruise += b_add
        rew -= 10.0 * b_add

        # ---------------- shaping & termination
        fruit = self.fruit_pos()
        dist = np.linalg.norm(fruit - self.ee, axis=1)
        shaped = np.where(self.grasped | detach, 0.0, 2.0 * (self.prev_dist - dist))
        shaped = np.where(can, 2.0 * self.prev_dist, shaped)
        rew += shaped
        self.prev_dist = np.where(self.grasped, 0.0, dist)
        self.t += 1
        far = dist > 0.8
        timeout = self.t >= self.T
        done = detach | far | timeout
        info = dict(final=done.copy(), success=detach.copy(), timeout=timeout & ~detach,
                    clean=detach & (self.knocked == 0) & (self.bruise < 0.05),
                    knocked=self.knocked.copy(), blocked=self.blocked_steps.copy(),
                    grasped=self.ever_grasped.copy(), slipped=self.slipped.copy(),
                    bruise=self.bruise.copy(), length=self.t.copy())
        if done.any():
            info["final_obs"] = self._obs()
        self._reset_idx(np.nonzero(done)[0])
        return self._obs(), rew.astype(np.float32), done, info


def evaluate(policy_fn, n_episodes: int = 200, n_envs: int = 50, seed: int = 123, cfg: dict | None = None):
    """Run ``policy_fn(obs (n,27)) -> action (n,5)`` until ``n_episodes`` episodes
    finish. Returns dict of rates (success, clean, knocked/episode, grasp, mean length)."""
    env = PickEnv(n_envs, cfg, seed)
    obs = env.reset(seed)
    stats = {k: [] for k in ("success", "clean", "knocked", "grasped", "length", "blocked")}
    reset_fn = getattr(policy_fn, "reset", None)
    if reset_fn:
        reset_fn(n_envs)
    while len(stats["success"]) < n_episodes:
        obs, _, done, info = env.step(policy_fn(obs))
        if done.any():
            if reset_fn and hasattr(policy_fn, "reset_idx"):
                policy_fn.reset_idx(np.nonzero(done)[0])
            for k in stats:
                stats[k].extend(np.asarray(info[k])[done].tolist())
    out = {k: float(np.mean(v[:n_episodes])) for k, v in stats.items()}
    out["n"] = n_episodes
    return out
