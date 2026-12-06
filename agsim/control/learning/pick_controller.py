"""Learned pick controller: PickEnv-trained policy -> simulator ``Command``.

``PickPolicyController(policy_fn)`` turns simulator quantities (world frame)
into the PickEnv observation, queries ``policy_fn(obs (1,27)) -> act (1,5)``
and maps the action to a ``Command``:

* Frame: PickEnv approaches along +x. The controller latches an *approach
  frame* per target (yaw = heading from ee to fruit in the horizontal plane at
  the first call after ``reset()``) and rotates all vectors into it, and the
  action back out. z stays up.
* ee motion: ``ee_target = ee + R(yaw) a[:3] * V_MAX * dt_cmd`` with
  dt_cmd = 1/control_hz scaled by ``step_scale`` (PickEnv: 0.5 m/s * 0.1 s).
* tool: not grasped -> 'close' if a[3] > 0 and |ee - fruit| <= close_dist else 'open';
  grasped -> 'pull' with pull_dir = R(yaw) unit(a[:3]) and
  pull_force = (a[4]+1)/2 * F_MAX (N), or 'open' if a[3] < -0.5.

Unknown observation parts use the same priors as PickEnv's "unobserved"
case: stem axis (0,0,-1) with stem_observed = 0, no branch (flag 0).
"""
from __future__ import annotations

import numpy as np

from agsim.robots.base import Command

from .pick_env import DT, F_MAX, V_MAX, make_obs


def rotz(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class PickPolicyController:
    def __init__(self, policy_fn, control_hz: float = 10.0, horizon_s: float = 8.0, close_dist: float = 0.045):
        self.policy_fn = policy_fn
        self.close_dist = float(close_dist)   # PickEnv semantics: 'close' only grasps within r + 1.5 cm
        self.dt = 1.0 / float(control_hz)
        self.horizon_s = horizon_s
        self.reset()

    def reset(self) -> None:
        self.yaw = None
        self.t0 = None
        self.last_force = 0.0
        if hasattr(self.policy_fn, "reset"):
            self.policy_fn.reset(1)

    def features(self, t, ee, fruit, fruit_vel=None, grasped=False, ripeness=0.7, stem_axis=None,
                 neighbours=None, branch_point=None, branch_axis=None, branch_radius=0.0, occlusion=0.0):
        ee, fruit = np.asarray(ee, float), np.asarray(fruit, float)
        if self.yaw is None:
            d = fruit - ee
            self.yaw = float(np.arctan2(d[1], d[0])) if np.hypot(d[0], d[1]) > 1e-6 else 0.0
            self.t0 = t
        Rt = rotz(self.yaw).T          # world -> approach frame
        fv = np.zeros(3) if fruit_vel is None else Rt @ np.asarray(fruit_vel, float)
        stem = np.array([0.0, 0.0, -1.0]) if stem_axis is None else Rt @ np.asarray(stem_axis, float)
        nb_rel, n_nb = np.zeros(3), 0
        if neighbours is not None and len(neighbours):
            nbs = np.asarray(neighbours, float).reshape(-1, 3)
            j = int(np.argmin(np.linalg.norm(nbs - ee, axis=1)))
            nb_rel, n_nb = Rt @ (nbs[j] - ee), min(len(nbs), 3)
        has_b = branch_point is not None
        b_rel = Rt @ (np.asarray(branch_point, float) - ee) if has_b else np.zeros(3)
        b_ax = Rt @ np.asarray(branch_axis, float) if (has_b and branch_axis is not None) else np.zeros(3)
        if b_ax[1] < 0:
            b_ax = -b_ax
        tf = min(1.0, (t - self.t0) / self.horizon_s)
        return make_obs(Rt @ (fruit - ee), fv, stem, b_rel, branch_radius, float(has_b), nb_rel, n_nb,
                        float(grasped), self.last_force, ripeness, occlusion, tf,
                        float(stem_axis is not None), b_ax)

    def action_to_command(self, a: np.ndarray, ee: np.ndarray, grasped: bool, base: Command | None = None,
                          fruit: np.ndarray | None = None) -> Command:
        a = np.clip(np.asarray(a, float).ravel(), -1, 1)
        R = rotz(self.yaw or 0.0)
        cmd = Command() if base is None else base
        step = a[:3] * V_MAX * self.dt
        if grasped:
            n = np.linalg.norm(a[:3])
            if a[3] < -0.5:
                cmd.tool, self.last_force = "open", 0.0
            elif n > 0.1:
                cmd.tool = "pull"
                cmd.pull_dir = R @ (a[:3] / n)
                cmd.pull_force = float((a[4] + 1) * 0.5 * F_MAX)
                self.last_force = cmd.pull_force
            else:
                cmd.tool, self.last_force = "close", 0.0
            cmd.ee_target = np.asarray(ee, float) + R @ step * 0.3
        else:
            # PickEnv: grip>0 only grasps when the fruit is within reach, otherwise the gripper
            # stays open. Robots whose 'close' acts immediately (closes on air) would miss, so
            # the close is gated by distance (ee-fruit-centre <= close_dist) when fruit is known.
            near = fruit is None or float(np.linalg.norm(np.asarray(fruit, float) - ee)) <= self.close_dist
            cmd.tool = "close" if (a[3] > 0 and near) else "open"
            cmd.ee_target = np.asarray(ee, float) + R @ step
            self.last_force = 0.0
        return cmd

    def command(self, t, ee, fruit, grasped=False, base: Command | None = None, **feat) -> Command:
        o = self.features(t, ee, fruit, grasped=grasped, **feat)
        a = np.asarray(self.policy_fn(o))[0]
        return self.action_to_command(a, ee, grasped, base, fruit=fruit)


def env_action_from_command(cmd: Command, ee: np.ndarray, yaw: float, dt: float, grasped: bool) -> np.ndarray:
    """Inverse of :meth:`PickPolicyController.action_to_command` (verification)."""
    Rt = rotz(yaw).T
    a = np.zeros(5)
    if grasped and cmd.tool == "pull":
        a[:3] = Rt @ np.asarray(cmd.pull_dir)
        a[3] = 1.0
        a[4] = 2 * cmd.pull_force / F_MAX - 1
    else:
        a[:3] = Rt @ (np.asarray(cmd.ee_target) - ee) / (V_MAX * dt)
        a[3] = 1.0 if cmd.tool == "close" else -0.2
        a[4] = -1.0
    return a


# ---------------------------------------------------------------- policy loaders
def load_ppo_policy(path: str | None):
    """-> (policy_fn, ActorCritic, loaded: bool). Random init (+warning) if missing."""
    import torch  # noqa: F401
    from . import checkpoint as ckpt
    from .pick_env import ACT_DIM, OBS_DIM
    from .ppo import ActorCritic
    ck = ckpt.load(path, "ppo_pick") if path else None
    if ck is None:
        ac = ActorCritic(OBS_DIM, ACT_DIM)
    else:
        c = ck["config"]["ppo"]
        ac = ActorCritic(ck["config"]["obs_dim"], ck["config"]["act_dim"], tuple(c["hidden"]),
                         c["init_log_std"], c["norm_obs"])
        ac.load_state_dict(ck["state_dict"])
    ac.eval()
    return (lambda o: ac.act(o)), ac, ck is not None


def load_diffusion_policy(path: str | None, infer_steps: int | None = None, n_action_steps: int | None = None):
    """-> (ChunkPolicy, DiffusionPolicy, loaded: bool). Random init (+warning) if missing."""
    from . import checkpoint as ckpt
    from .diffusion import ChunkPolicy, DiffusionConfig, DiffusionPolicy
    ck = ckpt.load(path, "diffusion_pick") if path else None
    cfg = DiffusionConfig(**ck["config"]) if ck else DiffusionConfig()
    if infer_steps:
        cfg.infer_steps = int(infer_steps)
    pol = DiffusionPolicy(cfg)
    if ck:
        pol.load_state_dict(ck["state_dict"])
    pol.eval()
    return ChunkPolicy(pol, n_action_steps), pol, ck is not None
