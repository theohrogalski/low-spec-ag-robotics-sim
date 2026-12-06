"""Scripted expert for :class:`PickEnv` (demonstrations for imitation learning).

Uses only the observation vector (so it is imitable):
  1. approach: if the straight line ee->fruit passes within (r_branch + 6 cm) of
     the observed rigid branch, steer to a via-point below/above the branch
     (side chosen by the fruit's height relative to the branch), else go
     straight; speed limited to ``min(v_max, 2.5 * distance)`` and to
     0.2 m/s near cluster neighbours (avoids knock-off);
  2. grasp when within 1.5 cm of the observed fruit centre;
  3. pull at theta* = atan(1/b_nom) (b_nom = 0.55, the mean bend factor) from
     the observed stem axis, tilted away from the tree (-x), with a force ramp
     6 N + 4 N per step (minimal sufficient force -> few snap-back knock-offs).
"""
from __future__ import annotations

import numpy as np

from .pick_env import DT, F_MAX, V_MAX, point_segment

B_NOM = 0.55


class ScriptedExpert:
    def __init__(self, noise: float = 0.0, seed: int = 0):
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.k = None

    def reset(self, n: int) -> None:
        self.k = np.zeros(n, int)

    def reset_idx(self, idx) -> None:
        if self.k is not None:
            self.k[idx] = 0

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, np.float64)
        n = obs.shape[0]
        if self.k is None or self.k.shape[0] != n:
            self.reset(n)
        fr = obs[:, 0:3]
        stem = obs[:, 6:9]
        br, brr, bflag = obs[:, 9:12], obs[:, 12], obs[:, 13] > 0.5
        nb, n_nb = obs[:, 14:17], obs[:, 17]
        grasped = obs[:, 18] > 0.5
        a = np.zeros((n, 5))
        # ---------------- approach
        dist = np.linalg.norm(fr, axis=1)
        target = fr.copy()
        # branch axis direction unknown from obs -> treat the closest point as an
        # obstacle sphere; check if straight path passes near it
        _, dline = point_segment(br, np.zeros_like(fr), fr)
        need_via = bflag & (dline < brr + 0.06) & (np.linalg.norm(br, axis=1) < dist)
        bax = obs[:, 24:27]
        s_dir = np.cross(bax, fr)
        s_dir = s_dir / (np.linalg.norm(s_dir, axis=1, keepdims=True) + 1e-9)
        side = np.sign(np.sum((fr - br) * s_dir, 1))
        side = np.where(side == 0, 1.0, side)
        via = br + side[:, None] * (brr + 0.07)[:, None] * s_dir
        target = np.where(need_via[:, None], via, target)
        td = np.linalg.norm(target, axis=1, keepdims=True) + 1e-9
        vmax = np.minimum(V_MAX, np.maximum(2.5 * dist, 0.02))
        near_nb = (n_nb > 0) & (np.linalg.norm(nb, axis=1) < 0.09)
        vmax = np.where(near_nb, np.minimum(vmax, 0.2), vmax)
        v = target / td * vmax[:, None]
        a[:, :3] = np.clip(v / V_MAX, -1, 1)
        a[:, 3] = np.where(dist < 0.015, 1.0, -0.2)
        a[:, 4] = -1.0
        # ---------------- pull
        th = np.arctan(1.0 / B_NOM)
        away = np.array([-1.0, 0.0, 0.0])
        perp = away - np.sum(away * stem, 1, keepdims=True) * stem
        perp = perp / (np.linalg.norm(perp, axis=1, keepdims=True) + 1e-9)
        pull = np.cos(th) * stem + np.sin(th) * perp
        F = 6.0 + 4.0 * self.k
        a_pull = np.concatenate([pull, np.ones((n, 1)), (2 * F / F_MAX - 1)[:, None]], 1)
        a = np.where(grasped[:, None], a_pull, a)
        self.k = np.where(grasped, self.k + 1, 0)
        if self.noise > 0:
            a = a + self.rng.normal(0, self.noise, a.shape)
        return np.clip(a, -1, 1).astype(np.float32)


def collect_demos(n_episodes: int, n_envs: int = 32, seed: int = 0, noise: float = 0.0,
                  cfg: dict | None = None, success_only: bool = True) -> dict:
    """Roll out the expert; returns recorder-format dict:
    ``{'obs_state': (N,27), 'action': (N,5), 'episode_id': (N,), 't': (N,)}``
    (only successful episodes if ``success_only``)."""
    from .pick_env import PickEnv
    env = PickEnv(n_envs, cfg, seed)
    obs = env.reset(seed)
    ex = ScriptedExpert(noise=0.0, seed=seed)
    ex.reset(n_envs)
    rng = np.random.default_rng(seed + 1)
    buf = [[] for _ in range(n_envs)]
    out_o, out_a, out_e, out_t = [], [], [], []
    ep = 0
    while ep < n_episodes:
        clean_act = ex(obs)     # label = clean expert action (DART-style noise injection)
        act = np.clip(clean_act + rng.normal(0, noise, clean_act.shape), -1, 1) if noise > 0 else clean_act
        for i in range(n_envs):
            buf[i].append((obs[i], clean_act[i]))
        obs, _, done, info = env.step(act)
        for i in np.nonzero(done)[0]:
            if (info["success"][i] or not success_only) and ep < n_episodes:
                o, a_ = zip(*buf[i])
                out_o.append(np.stack(o)); out_a.append(np.stack(a_))
                out_e.append(np.full(len(o), ep)); out_t.append(np.arange(len(o)) * DT)
                ep += 1
            buf[i] = []
        ex.reset_idx(np.nonzero(done)[0])
    return {"obs_state": np.concatenate(out_o).astype(np.float32),
            "action": np.concatenate(out_a).astype(np.float32),
            "episode_id": np.concatenate(out_e).astype(np.int64),
            "t": np.concatenate(out_t).astype(np.float64)}
