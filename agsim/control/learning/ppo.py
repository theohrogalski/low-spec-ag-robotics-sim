"""Proximal Policy Optimisation (Schulman et al. 2017, arXiv:1707.06347), clean
single-file implementation for vectorised numpy envs (``reset() -> obs``,
``step(a) -> obs, rew, done, info`` with auto-reset; optional
``info['timeout']`` for time-limit bootstrapping).

Features: Gaussian actor with state-independent log-std, separate critic,
GAE(lambda) (Schulman et al. 2016, arXiv:1506.02438), clipped surrogate,
clipped value loss, entropy bonus, advantage normalisation, running
observation normalisation, gradient clipping, approximate KL early stop.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from . import torch_setup  # noqa: F401  (aarch64 mkldnn fix)
import torch.nn as nn


@dataclass
class PPOConfig:
    n_steps: int = 128            # rollout length per env
    epochs: int = 8
    minibatch: int = 2048
    gamma: float = 0.98
    lam: float = 0.95
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.002
    lr: float = 3e-4
    max_grad_norm: float = 0.5
    target_kl: float = 0.03
    hidden: tuple = (64, 64)
    init_log_std: float = -0.5
    norm_obs: bool = True
    seed: int = 0


class RunningNorm(nn.Module):
    """Running mean/var (Chan et al. parallel update); stored as buffers."""

    def __init__(self, dim: int, clip: float = 10.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.clip = clip

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta = bm - self.mean
        tot = self.count + bc
        self.mean += delta * bc / tot
        self.var = (self.var * self.count + bv * bc + delta ** 2 * self.count * bc / tot) / tot
        self.count = tot

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -self.clip, self.clip)


def mlp(i: int, hidden: tuple, o: int, out_gain: float) -> nn.Sequential:
    layers, d = [], i
    for h in hidden:
        lin = nn.Linear(d, h)
        nn.init.orthogonal_(lin.weight, math.sqrt(2)); nn.init.zeros_(lin.bias)
        layers += [lin, nn.Tanh()]
        d = h
    out = nn.Linear(d, o)
    nn.init.orthogonal_(out.weight, out_gain); nn.init.zeros_(out.bias)
    return nn.Sequential(*layers, out)


class ActorCritic(nn.Module):
    """Gaussian policy + value function. ``hidden=()`` gives a linear policy."""

    def __init__(self, obs_dim: int, act_dim: int, hidden=(64, 64), init_log_std=-0.5, norm_obs=True):
        super().__init__()
        self.obs_dim, self.act_dim = obs_dim, act_dim
        self.norm = RunningNorm(obs_dim) if norm_obs else None
        self.pi = mlp(obs_dim, tuple(hidden), act_dim, 0.01)
        self.v = mlp(obs_dim, tuple(hidden) or (64,), 1, 1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(init_log_std)))

    def _n(self, obs):
        return self.norm(obs) if self.norm is not None else obs

    def dist(self, obs):
        x = self._n(obs)
        return torch.distributions.Normal(self.pi(x), self.log_std.exp()), self.v(x).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        o = torch.as_tensor(np.asarray(obs, np.float32))
        if deterministic:
            return self.pi(self._n(o)).numpy()
        d, _ = self.dist(o)
        return d.sample().numpy()


def gae(rew, val, done, last_val, gamma, lam, timeout_val=None):
    """Generalised advantage estimation over (T, N) arrays. ``done[t]`` means the
    episode ended *after* step t. ``timeout_val[t]`` (optional) = V(s_{t+1}) of
    truncated (time-limit) episodes, added as a bootstrap to the reward."""
    T = rew.shape[0]
    adv = np.zeros_like(rew)
    r = rew if timeout_val is None else rew + gamma * timeout_val
    last = 0.0
    for t in reversed(range(T)):
        nv = last_val if t == T - 1 else val[t + 1]
        nonterm = 1.0 - done[t]
        delta = r[t] + gamma * nv * nonterm - val[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return adv, adv + val


class PPO:
    def __init__(self, env, cfg: PPOConfig | None = None, clip_actions: bool = True):
        self.env, self.cfg = env, cfg or PPOConfig()
        torch.manual_seed(self.cfg.seed)
        self.ac = ActorCritic(env.obs_dim, env.act_dim, self.cfg.hidden, self.cfg.init_log_std, self.cfg.norm_obs)
        self.opt = torch.optim.Adam(self.ac.parameters(), lr=self.cfg.lr, eps=1e-5)
        self.clip_actions = clip_actions
        self.obs = env.reset(self.cfg.seed)
        self.history: list[dict] = []
        self.ep_ret = np.zeros(env.n)
        self.total_steps = 0

    def collect(self):
        c, env = self.cfg, self.env
        T, N = c.n_steps, env.n
        O = np.zeros((T, N, env.obs_dim), np.float32)
        A = np.zeros((T, N, env.act_dim), np.float32)
        LP, R, V, D, TV = (np.zeros((T, N), np.float32) for _ in range(5))
        ep_stats = {"return": [], "success": []}
        for t in range(T):
            o = torch.as_tensor(self.obs)
            if self.ac.norm is not None:
                self.ac.norm.update(o)
            with torch.no_grad():
                d, v = self.ac.dist(o)
                a = d.sample()
                lp = d.log_prob(a).sum(-1)
            an = a.numpy()
            nobs, rew, done, info = env.step(np.clip(an, -1, 1) if self.clip_actions else an)
            O[t], A[t], LP[t], R[t], V[t], D[t] = self.obs, an, lp.numpy(), rew, v.numpy(), done
            to = info.get("timeout") if isinstance(info, dict) else None
            if to is not None and np.any(to):
                fo = info.get("final_obs")
                if fo is not None:   # bootstrap from V(s_T) of the truncated episode
                    with torch.no_grad():
                        _, fv = self.ac.dist(torch.as_tensor(np.asarray(fo, np.float32)))
                    TV[t] = np.where(to, fv.numpy(), 0.0)
                else:                # fallback approximation V(s_T) ~ V(s_{T-1})
                    TV[t] = np.where(to, v.numpy(), 0.0)
            self.ep_ret += rew
            if done.any():
                ep_stats["return"] += self.ep_ret[done].tolist()
                if isinstance(info, dict) and "success" in info:
                    ep_stats["success"] += np.asarray(info["success"])[done].tolist()
                self.ep_ret[done] = 0.0
            self.obs = nobs
        with torch.no_grad():
            _, lv = self.ac.dist(torch.as_tensor(self.obs))
        adv, ret = gae(R, V, D, lv.numpy(), c.gamma, c.lam, TV)
        self.total_steps += T * N
        flat = lambda x: x.reshape(T * N, *x.shape[2:])
        return dict(obs=flat(O), act=flat(A), logp=flat(LP), adv=flat(adv), ret=flat(ret), val=flat(V)), ep_stats

    def update(self, batch) -> dict:
        c = self.cfg
        t = {k: torch.as_tensor(v) for k, v in batch.items()}
        n = t["obs"].shape[0]
        mb = min(c.minibatch, n)
        stats = dict(pi_loss=0.0, v_loss=0.0, entropy=0.0, kl=0.0, clipfrac=0.0)
        k = 0
        for ep in range(c.epochs):
            perm = torch.randperm(n)
            for s in range(0, n, mb):
                i = perm[s:s + mb]
                d, v = self.ac.dist(t["obs"][i])
                lp = d.log_prob(t["act"][i]).sum(-1)
                ratio = torch.exp(lp - t["logp"][i])
                adv = t["adv"][i]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                pi_loss = -torch.min(ratio * adv, torch.clamp(ratio, 1 - c.clip, 1 + c.clip) * adv).mean()
                v_clip = t["val"][i] + torch.clamp(v - t["val"][i], -c.clip * 10, c.clip * 10)
                v_loss = 0.5 * torch.max((v - t["ret"][i]) ** 2, (v_clip - t["ret"][i]) ** 2).mean()
                ent = d.entropy().sum(-1).mean()
                loss = pi_loss + c.vf_coef * v_loss - c.ent_coef * ent
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), c.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    kl = ((ratio - 1) - torch.log(ratio)).mean().item()
                    stats["pi_loss"] += pi_loss.item(); stats["v_loss"] += v_loss.item()
                    stats["entropy"] += ent.item(); stats["kl"] += kl
                    stats["clipfrac"] += ((ratio - 1).abs() > c.clip).float().mean().item()
                    k += 1
            if c.target_kl and kl > 1.5 * c.target_kl:
                break
        return {key: val / max(k, 1) for key, val in stats.items()}

    def train(self, total_steps: int | None = None, seconds: float | None = None, log_every: int = 1,
              callback=None, verbose: bool = True) -> list[dict]:
        t0 = time.time()
        it = 0
        while True:
            if total_steps is not None and self.total_steps >= total_steps:
                break
            if seconds is not None and time.time() - t0 >= seconds:
                break
            batch, ep = self.collect()
            st = self.update(batch)
            it += 1
            rec = dict(iter=it, steps=self.total_steps, wall=time.time() - t0,
                       ep_return=float(np.mean(ep["return"])) if ep["return"] else float("nan"),
                       success=float(np.mean(ep["success"])) if ep["success"] else float("nan"),
                       std=float(self.ac.log_std.detach().exp().mean()), **st)
            self.history.append(rec)
            if callback:
                callback(self, rec)
            if verbose and it % log_every == 0:
                print(f"it {it:4d} steps {rec['steps']:8d} t {rec['wall']:6.1f}s ret {rec['ep_return']:7.3f} "
                      f"succ {rec['success']:.3f} kl {rec['kl']:.4f} std {rec['std']:.3f}", flush=True)
        return self.history

    def config_dict(self) -> dict:
        d = asdict(self.cfg)
        d["hidden"] = list(d["hidden"])
        return d
