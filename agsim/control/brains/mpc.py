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

    def solve(self, x0) -> np.ndarray:
        eps = self.rng.standard_normal((self.K, self.H, self.m)) * self.sigma
        eps[0] = 0.0                                     # keep the nominal sequence as a sample
        U = self._clip(self.U[None] + eps)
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
    """MPPI replacement for :class:`PathTracker` (same ``step`` signature)."""

    def __init__(self, path, p: TrackerParams, obstacles=None, samples: int = 192, horizon: int = 20,
                 dt: float = 0.1, seed: int = 0):
        super().__init__(path, p)
        self.obs_c, self.obs_r = obstacles if obstacles is not None else (np.zeros((0, 2)), np.zeros(0))
        R = p.min_turn_radius
        self.ref = np.zeros((horizon, 2))
        vmin = 0.0 if R > 0 else -0.2
        self.solver = MPPI(unicycle, self._cost, 2, horizon=horizon, samples=samples, dt=dt, lam=0.5,
                           sigma=(0.3, 0.6), u_min=(vmin, -p.max_yaw_rate), u_max=(p.max_speed, p.max_yaw_rate),
                           project=ackermann_projection(R) if R > 0 else None, terminal=self._terminal, seed=seed)

    def _cost(self, x, u, t):
        d2 = np.sum((x[:, :2] - self.ref[t]) ** 2, axis=1)
        c = 4.0 * d2 + 0.05 * u[:, 1] ** 2 + 0.2 * np.minimum(u[:, 0], 0.0) ** 2
        if self.obs_c.shape[0]:
            near = np.linalg.norm(self.obs_c - self.ref[t], axis=1) < 4.0
            if near.any():
                D = np.linalg.norm(x[:, None, :2] - self.obs_c[near][None], axis=2) - self.obs_r[near][None]
                c += 200.0 * np.sum(np.maximum(0.0, 0.05 - D), axis=1) + 50.0 * np.sum(D < 0, axis=1)
        return c

    def _terminal(self, x):
        return 8.0 * np.sum((x[:, :2] - self.ref[-1]) ** 2, axis=1)

    def step(self, x, y, yaw, v_des):
        s, cte = self.project(np.array([x, y]))
        v = min(v_des, self.p.max_speed)
        H, dt = self.solver.H, self.solver.dt
        self.ref = np.array([self.point_at(s + v * dt * (k + 1)) for k in range(H)])
        u = self.solver.solve(np.array([x, y, yaw]))
        goal = self.path[-1]
        info = {"s": s, "cte": cte, "remaining": max(self.length - s, 0.0),
                "dgoal": float(np.hypot(goal[0] - x, goal[1] - y)), "alpha": 0.0, "carrot": self.ref[-1]}
        return float(u[0]), float(u[1]), info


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
