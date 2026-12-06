"""Oracle environments with known optimal policies, for verifying PPO.

``BanditEnv``: one-step continuous bandit, reward ``-|a - a*|^2``; optimum a*.

``LQREnv``: scalar discounted linear-quadratic regulator
``x' = A x + B u (+ noise)``, reward ``-(Q x^2 + R u^2)``, x0 ~ U(-1, 1),
episode length ``horizon`` treated as a *time limit* (bootstrapped). The
optimal stationary policy for the infinite-horizon discounted problem is
``u = -K x`` with ``K = gamma*A*B*P / (R + gamma*B^2*P)`` where P solves the
discounted Riccati equation
``P = Q + gamma*A^2*P - gamma^2*A^2*B^2*P^2 / (R + gamma*B^2*P)``
(certainty equivalence: additive Gaussian exploration does not change K).
Actions are scaled by ``u_scale`` so the policy output is O(1).
"""
from __future__ import annotations

import numpy as np


class BanditEnv:
    obs_dim, act_dim = 1, 2

    def __init__(self, n_envs=64, target=(0.4, -0.3), seed=0):
        self.n = n_envs
        self.target = np.asarray(target, np.float32)
        self.act_dim = self.target.size

    def reset(self, seed=None):
        return np.ones((self.n, 1), np.float32)

    def step(self, a):
        r = -np.sum((a - self.target) ** 2, 1).astype(np.float32)
        return np.ones((self.n, 1), np.float32), r, np.ones(self.n, bool), {}


class LQREnv:
    obs_dim, act_dim = 1, 1

    def __init__(self, n_envs=64, A=1.0, B=1.0, Q=1.0, R=1.0, gamma=0.9, horizon=30,
                 u_scale=2.0, noise=0.0, seed=0):
        self.n, self.A, self.B, self.Q, self.R = n_envs, A, B, Q, R
        self.gamma, self.horizon, self.u_scale, self.noise = gamma, horizon, u_scale, noise
        self.rng = np.random.default_rng(seed)
        self.x = np.zeros(n_envs)
        self.t = np.zeros(n_envs, int)

    def optimal_gain(self) -> float:
        A, B, Q, R, g = self.A, self.B, self.Q, self.R, self.gamma
        P = Q
        for _ in range(10000):
            Pn = Q + g * A * A * P - (g * A * B * P) ** 2 / (R + g * B * B * P)
            if abs(Pn - P) < 1e-12:
                break
            P = Pn
        return g * A * B * P / (R + g * B * B * P)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.x = self.rng.uniform(-1, 1, self.n)
        self.t[:] = 0
        return self.x[:, None].astype(np.float32)

    def step(self, a):
        u = np.clip(np.asarray(a).reshape(self.n), -1, 1) * self.u_scale
        r = -(self.Q * self.x ** 2 + self.R * u ** 2)
        self.x = self.A * self.x + self.B * u + self.rng.normal(0, self.noise, self.n)
        self.t += 1
        timeout = self.t >= self.horizon
        done = timeout.copy()
        final = self.x[:, None].astype(np.float32).copy()
        self.x[done] = self.rng.uniform(-1, 1, done.sum())
        self.t[done] = 0
        return self.x[:, None].astype(np.float32), r.astype(np.float32), done, {"timeout": timeout, "final_obs": final}
