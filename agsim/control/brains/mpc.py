"""Sampling-based MPC (MPPI) for base and end-effector motion. OWNER: control-classical.

Model Predictive Path Integral control (Williams et al., "Information-theoretic
MPC for model-based reinforcement learning", ICRA 2017): sample K control
sequences around the nominal one, roll out a (vectorised numpy) model, weight
each by exp(-(J - J_min)/lambda) and average; warm-start by shifting.

* :class:`MPPI`            generic solver (dynamics(x, u, dt) and cost(x, u, t)
                            work on batches (K, n) / (K, m)).
* :func:`unicycle` / Ackermann via a control projection |wz| <= v / R_min
  (the feasible set is a convex cone, so the importance-weighted average of
  feasible samples is feasible).
* :class:`MPPIPathTracker`  drop-in replacement of ``nav.PathTracker`` used by
  ``goto`` when the skill ctx has ``tracker: mppi``: tracks a time-parametrised
  reference along the planned path and penalises trunk/canopy obstacle circles.
* :func:`mppi_ee_step`      3-D point-mass MPPI for the end effector (target
  attraction + clearance from neighbouring fruit).
* brain ``mpc``             FSM decision layer + MPPI motion (skill ctx
  tracker=mppi, ee_controller=mppi).
"""
from __future__ import annotations

import numpy as np

from agsim.control.executive import SkillBrain
from agsim.control.nav import PathTracker, TrackerParams
from agsim.core.registry import register


class MPPI:
    def __init__(self, dynamics, cost, u_dim: int, horizon: int = 25, samples: int = 256, dt: float = 0.1,
                 lam: float = 1.0, sigma=0.3, u_min=None, u_max=None, project=None, terminal=None,
                 seed: int = 0):
        self.f, self.c, self.term, self.project = dynamics, cost, terminal, project
        self.H, self.K, self.dt, self.lam = horizon, samples, dt, lam
        self.m = u_dim
        self.sigma = np.broadcast_to(np.asarray(sigma, float), (u_dim,)).copy()
        self.u_min = None if u_min is None else np.asarray(u_min, float)
        self.u_max = None if u_max is None else np.asarray(u_max, float)
        self.U = np.zeros((horizon, u_dim))
        self.rng = np.random.default_rng(seed)
        self.last_cost = np.inf

    def _clip(self, U):
        if self.u_min is not None:
            U = np.maximum(U, self.u_min)
        if self.u_max is not None:
            U = np.minimum(U, self.u_max)
        if self.project is not None:
            U = self.project(U)
        return U

    def rollout_cost(self, x0, U):
        """Cost of control sequences U (K,H,m) from x0 (n,). Returns (K,)."""
        K = U.shape[0]
        x = np.repeat(np.asarray(x0, float)[None], K, axis=0)
        J = np.zeros(K)
        for t in range(self.H):
            x = self.f(x, U[:, t], self.dt)
            J += self.c(x, U[:, t], t)
        if self.term is not None:
            J += self.term(x)
        return J

    def solve(self, x0, extra: np.ndarray | None = None) -> np.ndarray:
        """One MPPI iteration from state x0. ``extra`` (E,H,m): additional
        candidate sequences (e.g. a pure-pursuit rollout) evaluated alongside
        the samples, so the result is never worse than those seeds under the model."""
        eps = self.rng.standard_normal((self.K, self.H, self.m)) * self.sigma
        eps[0] = 0.0                                     # keep the nominal sequence as a sample
        U = self._clip(self.U[None] + eps)
        if extra is not None and len(extra):
            U = np.concatenate([U, self._clip(np.asarray(extra, float))], axis=0)
        J = self.rollout_cost(x0, U)
        Jmin = float(J.min())
        w = np.exp(-(J - Jmin) / self.lam)
        w /= w.sum()
        self.U = self._clip(np.tensordot(w, U, axes=1)[None])[0]
        self.last_cost = Jmin
        u0 = self.U[0].copy()
        self.U = np.vstack([self.U[1:], self.U[-1:]])    # warm start
        return u0


# ------------------------------------------------------------------ models
def unicycle(x, u, dt):
    """x (K,3) = x, y, yaw ; u (K,2) = v, wz."""
    out = x.copy()
    out[:, 0] += u[:, 0] * np.cos(x[:, 2]) * dt
    out[:, 1] += u[:, 0] * np.sin(x[:, 2]) * dt
    out[:, 2] += u[:, 1] * dt
    return out


def ackermann_projection(R: float):
    def proj(U):
        U = U.copy()
        U[..., 0] = np.maximum(U[..., 0], 0.0)
        lim = U[..., 0] / R
        U[..., 1] = np.clip(U[..., 1], -lim, lim)
        return U
    return proj


def point_mass(x, u, dt):
    return x + u * dt


# ------------------------------------------------------------------ path tracker
class MPPIPathTracker(PathTracker):
    """MPPI replacement for :class:`PathTracker` (same ``step`` signature).

    Contouring-style cost (cf. Liniger et al. 2015 MPCC): stage cost =
    w_c * (distance to the path)^2 + obstacle penalty + effort; terminal
    reward for progress along the path (arc length of the nearest densified
    path point inside a forward window) and distance to the goal near the end.
    Horizon 3 s (5 s for Ackermann so headland turns are visible).
    """

    def __init__(self, path, p: TrackerParams, obstacles=None, samples: int = 96, horizon: int | None = None,
                 dt: float = 0.15, seed: int = 0):
        super().__init__(path, p)
        self.obs_c, self.obs_r = obstacles if obstacles is not None else (np.zeros((0, 2)), np.zeros(0))
        R = p.min_turn_radius
        if R > 0 and horizon is None:
            dt = 0.25
        H = horizon or 16
        n = max(int(self.length / 0.1), 2)
        ss = np.linspace(0.0, self.length, n)
        self.dense_s = ss
        self.dense = np.array([self.point_at(v) for v in ss])
        self.win = (0, n)
        self.solver = MPPI(unicycle, self._cost, 2, horizon=H, samples=samples, dt=dt, lam=0.3,
                           sigma=(0.35, 0.7), u_min=(0.0, -p.max_yaw_rate), u_max=(p.max_speed, p.max_yaw_rate),
                           project=ackermann_projection(R) if R > 0 else None, terminal=self._terminal, seed=seed)

    def _nearest(self, xy):
        a, b = self.win
        P = self.dense[a:b]
        D = np.linalg.norm(xy[:, None, :] - P[None], axis=2)
        k = np.argmin(D, axis=1)
        return D[np.arange(xy.shape[0]), k], self.dense_s[a:b][k]

    def _cost(self, x, u, t):
        d, _ = self._nearest(x[:, :2])
        c = 3.0 * d ** 2 + 0.02 * u[:, 1] ** 2
        if self.obs_c.shape[0]:
            mid = self.dense[(self.win[0] + self.win[1]) // 2]
            near = np.linalg.norm(self.obs_c - mid, axis=1) < 8.0
            if near.any():
                D = np.linalg.norm(x[:, None, :2] - self.obs_c[near][None], axis=2) - self.obs_r[near][None]
                c += 100.0 * np.sum(D < 0, axis=1)
        return c

    def _terminal(self, x):
        d, s = self._nearest(x[:, :2])
        goal = self.dense[-1]
        dg = np.linalg.norm(x[:, :2] - goal, axis=1)
        return -8.0 * s + 4.0 * dg * (self.length - self.s < 4.0) + 5.0 * d ** 2

    def _pp_seed(self, x, y, yaw, v_des) -> np.ndarray:
        """Pure-pursuit rollout over the horizon (seed sequence; lets MPPI
        escape the local minimum of reversing headland turns)."""
        pp = PathTracker(self.path, self.p)
        pp.s = self.s
        H, dt = self.solver.H, self.solver.dt
        U = np.zeros((H, 2))
        for k in range(H):
            v, w, _ = pp.step(x, y, yaw, v_des)
            U[k] = (v, w)
            x += v * np.cos(yaw) * dt
            y += v * np.sin(yaw) * dt
            yaw += w * dt
        return U

    def step(self, x, y, yaw, v_des):
        s, cte = self.project(np.array([x, y]))
        H, dt = self.solver.H, self.solver.dt
        reach = self.p.max_speed * H * dt * 1.3 + 1.0
        a = int(np.searchsorted(self.dense_s, max(s - 0.5, 0.0)))
        b = int(np.searchsorted(self.dense_s, s + reach)) + 1
        self.win = (a, max(min(b, self.dense.shape[0]), a + 1))
        seed = self._pp_seed(x, y, yaw, v_des)
        goal = self.path[-1]
        car = self.point_at(s + 2.0)
        alpha = np.arctan2(car[1] - y, car[0] - x) - yaw
        alpha = (alpha + np.pi) % (2 * np.pi) - np.pi
        if self.p.min_turn_radius > 0 and abs(alpha) > np.pi / 2:
            # Ackermann reversing manoeuvre (headland turn): the contouring cost has a local
            # minimum here (creeping); execute the pure-pursuit manoeuvre and re-seed MPPI.
            self.solver.U = seed.copy()
            info = {"s": s, "cte": cte, "remaining": max(self.length - s, 0.0),
                    "dgoal": float(np.hypot(goal[0] - x, goal[1] - y)), "alpha": float(alpha), "carrot": car}
            return float(seed[0, 0]), float(seed[0, 1]), info
        u = self.solver.solve(np.array([x, y, yaw]), extra=seed[None])
        v = min(float(u[0]), v_des)
        w = float(u[1]) * (v / float(u[0]) if u[0] > 1e-6 and self.p.min_turn_radius > 0 else 1.0)
        info = {"s": s, "cte": cte, "remaining": max(self.length - s, 0.0),
                "dgoal": float(np.hypot(goal[0] - x, goal[1] - y)), "alpha": 0.0, "carrot": goal}
        return v, w, info


def mppi_ee_step(ee: np.ndarray, target: np.ndarray, neighbors=None, dt: float = 0.05, vmax: float = 0.3,
                 clearance: float = 0.05, seed: int = 0) -> np.ndarray:
    """One MPPI step of a 3-D point-mass end effector toward ``target``
    avoiding neighbouring fruit (spheres of radius ``clearance``). Returns the
    next ee waypoint (world)."""
    target = np.asarray(target, float)
    nb = np.zeros((0, 3)) if neighbors is None else np.asarray(neighbors, float).reshape(-1, 3)

    def cost(x, u, t):
        c = 10.0 * np.sum((x - target) ** 2, axis=1) + 0.01 * np.sum(u ** 2, axis=1)
        if nb.shape[0]:
            D = np.linalg.norm(x[:, None] - nb[None], axis=2)
            c += 50.0 * np.sum(np.maximum(0.0, clearance - D), axis=1)
        return c

    solver = MPPI(point_mass, cost, 3, horizon=10, samples=64, dt=dt, lam=0.05, sigma=0.1,
                  u_min=-vmax, u_max=vmax, seed=seed)
    u0 = (target - ee)
    n = np.linalg.norm(u0)
    solver.U[:] = u0 / max(n, 1e-9) * min(vmax, n / (dt * 10))
    u = solver.solve(np.asarray(ee, float))
    nxt = ee + u * dt * 4
    return nxt if np.linalg.norm(nxt - target) < np.linalg.norm(ee - target) else target


@register("brain", "mpc")
class MPCBrain(SkillBrain):
    """FSM decisions + MPPI motion control for goto (ground) and the pick servo."""

    def __init__(self, cfg, robot_id="", spec=None, skills=None, decider=None):
        cfg = dict(cfg)
        sc = dict(cfg.get("skill_ctx", {}) or {})
        sc.setdefault("tracker", "mppi")
        sc.setdefault("ee_controller", "mppi")
        cfg["skill_ctx"] = sc
        super().__init__(cfg, robot_id, spec, skills, decider)
