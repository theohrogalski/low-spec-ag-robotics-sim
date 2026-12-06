"""Diffusion Policy (Chi et al., RSS 2023, arXiv:2303.04137) - small CPU version.

* Actions are predicted as *chunks* of ``horizon`` steps (A-dim each), normalised
  to [-1, 1] per dimension (min/max of the training set); observations are
  z-scored.
* Denoiser: residual MLP over the flattened noisy chunk, conditioned (FiLM) on
  [observation embedding, sinusoidal timestep embedding]. Predicts the noise eps.
* Training: DDPM (Ho et al. 2020) epsilon-prediction MSE with T diffusion steps.
* Inference: DDIM (Song et al. 2021, eta=0, deterministic) with ``infer_steps``
  (default 10) sub-sampled steps, or full ancestral DDPM sampling.

Noise schedules: ``linear`` (beta 1e-4..0.02 scaled to T) and ``cosine``
(Nichol & Dhariwal 2021, beta clipped at 0.999); both satisfy
0 < alpha_bar_T < ... < alpha_bar_1 < 1 (strictly decreasing).
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from . import torch_setup  # noqa: F401  (aarch64 mkldnn fix)
import torch.nn as nn


# ------------------------------------------------------------------ schedule
class NoiseSchedule:
    def __init__(self, T: int = 50, kind: str = "cosine"):
        self.T, self.kind = T, kind
        if kind == "linear":
            scale = 1000.0 / T
            betas = torch.linspace(scale * 1e-4, scale * 0.02, T, dtype=torch.float64).clamp(1e-6, 0.999)
        elif kind == "cosine":
            s = 0.008
            x = torch.linspace(0, T, T + 1, dtype=torch.float64)
            ac = torch.cos(((x / T) + s) / (1 + s) * math.pi * 0.5) ** 2
            ac = ac / ac[0]
            betas = torch.clamp(1 - ac[1:] / ac[:-1], 1e-6, 0.999)
        else:
            raise ValueError(kind)
        self.betas = betas.float()
        self.alphas = (1 - betas).float()
        self.alphas_cumprod = torch.cumprod(1 - betas, 0).float()

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Forward noising x_t = sqrt(ab_t) x0 + sqrt(1-ab_t) eps (t is 0-based)."""
        ab = self.alphas_cumprod[t].view(-1, *([1] * (x0.dim() - 1)))
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    f = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
    a = t.float()[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


class ResBlock(nn.Module):
    def __init__(self, d: int, c: int):
        super().__init__()
        self.n = nn.LayerNorm(d)
        self.l1, self.l2 = nn.Linear(d, d), nn.Linear(d, d)
        self.film = nn.Linear(c, 2 * d)
        nn.init.zeros_(self.l2.weight); nn.init.zeros_(self.l2.bias)

    def forward(self, x, c):
        g, b = self.film(c).chunk(2, -1)
        h = self.n(x) * (1 + g) + b
        return x + self.l2(torch.nn.functional.mish(self.l1(h)))


class Denoiser(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, horizon: int, hidden: int = 128, n_blocks: int = 3,
                 cond_dim: int = 64):
        super().__init__()
        self.inp = nn.Linear(act_dim * horizon, hidden)
        self.obs_enc = nn.Sequential(nn.Linear(obs_dim, cond_dim), nn.Mish(), nn.Linear(cond_dim, cond_dim))
        self.t_dim = 64
        self.t_enc = nn.Sequential(nn.Linear(self.t_dim, cond_dim), nn.Mish(), nn.Linear(cond_dim, cond_dim))
        self.blocks = nn.ModuleList([ResBlock(hidden, cond_dim) for _ in range(n_blocks)])
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, act_dim * horizon))

    def forward(self, x, t, obs):
        B = x.shape[0]
        c = self.obs_enc(obs) + self.t_enc(timestep_embedding(t, self.t_dim))
        h = self.inp(x.reshape(B, -1))
        for b in self.blocks:
            h = b(h, c)
        return self.out(h).reshape(x.shape)


@dataclass
class DiffusionConfig:
    obs_dim: int = 27
    act_dim: int = 5
    horizon: int = 8              # predicted chunk length
    n_action_steps: int = 4       # executed before replanning (receding horizon)
    T: int = 50
    schedule: str = "cosine"
    infer_steps: int = 10
    hidden: int = 128
    n_blocks: int = 3
    lr: float = 1e-3
    batch: int = 256
    seed: int = 0


class DiffusionPolicy(nn.Module):
    def __init__(self, cfg: DiffusionConfig | None = None):
        super().__init__()
        self.cfg = c = cfg or DiffusionConfig()
        self.sched = NoiseSchedule(c.T, c.schedule)
        self.net = Denoiser(c.obs_dim, c.act_dim, c.horizon, c.hidden, c.n_blocks)
        self.register_buffer("obs_mean", torch.zeros(c.obs_dim))
        self.register_buffer("obs_std", torch.ones(c.obs_dim))
        self.register_buffer("act_lo", -torch.ones(c.act_dim))
        self.register_buffer("act_hi", torch.ones(c.act_dim))

    # normalisation
    def fit_normalizer(self, obs: np.ndarray, act: np.ndarray) -> None:
        self.obs_mean.copy_(torch.as_tensor(obs.mean(0)))
        self.obs_std.copy_(torch.as_tensor(obs.std(0) + 1e-3))
        lo, hi = act.min(0), act.max(0)
        span = np.maximum(hi - lo, 1e-3)
        self.act_lo.copy_(torch.as_tensor(lo)); self.act_hi.copy_(torch.as_tensor(lo + span))

    def norm_obs(self, o):
        return (o - self.obs_mean) / self.obs_std

    def norm_act(self, a):
        return 2 * (a - self.act_lo) / (self.act_hi - self.act_lo) - 1

    def unnorm_act(self, a):
        return (a + 1) * 0.5 * (self.act_hi - self.act_lo) + self.act_lo

    def loss(self, obs: torch.Tensor, act_chunk: torch.Tensor) -> torch.Tensor:
        x0 = self.norm_act(act_chunk)
        t = torch.randint(0, self.cfg.T, (x0.shape[0],))
        eps = torch.randn_like(x0)
        xt = self.sched.q_sample(x0, t, eps)
        return ((self.net(xt, t, self.norm_obs(obs)) - eps) ** 2).mean()

    @torch.no_grad()
    def sample(self, obs: torch.Tensor, steps: int | None = None, method: str = "ddim",
               generator: torch.Generator | None = None) -> torch.Tensor:
        """obs (B, obs_dim) -> action chunk (B, horizon, act_dim) in env units."""
        c, s = self.cfg, self.sched
        B = obs.shape[0]
        on = self.norm_obs(obs)
        x = torch.randn(B, c.horizon, c.act_dim, generator=generator)
        ab = s.alphas_cumprod
        if method == "ddpm":
            for t in reversed(range(c.T)):
                tt = torch.full((B,), t, dtype=torch.long)
                eps = self.net(x, tt, on)
                mean = (x - s.betas[t] / (1 - ab[t]).sqrt() * eps) / s.alphas[t].sqrt()
                if t > 0:
                    var = s.betas[t] * (1 - ab[t - 1]) / (1 - ab[t])
                    x = mean + var.sqrt() * torch.randn(x.shape, generator=generator)
                else:
                    x = mean
        else:
            n = steps or c.infer_steps
            ts = np.linspace(c.T - 1, 0, n).round().astype(int)
            for i, t in enumerate(ts):
                tt = torch.full((B,), int(t), dtype=torch.long)
                eps = self.net(x, tt, on)
                x0 = (x - (1 - ab[t]).sqrt() * eps) / ab[t].sqrt()
                x0 = x0.clamp(-1.5, 1.5)
                if i + 1 < len(ts):
                    tp = ts[i + 1]
                    eps = (x - ab[t].sqrt() * x0) / (1 - ab[t]).sqrt()
                    x = ab[tp].sqrt() * x0 + (1 - ab[tp]).sqrt() * eps
                else:
                    x = x0
        return self.unnorm_act(x.clamp(-1, 1))


def make_chunks(d: dict, horizon: int, obs: np.ndarray | None = None):
    from .datasets import chunk_indices, flat_obs
    o = flat_obs(d) if obs is None else obs
    idx = chunk_indices(d["episode_id"], horizon)
    return o.astype(np.float32), d["action"][idx].astype(np.float32)


def train_diffusion(data: dict, cfg: DiffusionConfig, epochs: int | None = None, seconds: float | None = None,
                    val: dict | None = None, verbose: bool = True) -> tuple[DiffusionPolicy, list[dict]]:
    torch.manual_seed(cfg.seed)
    O, A = make_chunks(data, cfg.horizon)
    cfg.obs_dim, cfg.act_dim = O.shape[1], A.shape[2]
    pol = DiffusionPolicy(cfg)
    pol.fit_normalizer(O, data["action"])
    opt = torch.optim.AdamW(pol.parameters(), lr=cfg.lr, weight_decay=1e-6)
    Ot, At = torch.as_tensor(O), torch.as_tensor(A)
    n = len(Ot)
    hist, t0, ep = [], time.time(), 0
    total_ep = epochs or 10 ** 9
    while ep < total_ep and (seconds is None or time.time() - t0 < seconds):
        perm = torch.randperm(n)
        tot = 0.0
        for s in range(0, n, cfg.batch):
            i = perm[s:s + cfg.batch]
            loss = pol.loss(Ot[i], At[i])
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
            # cosine LR annealing over the epoch or wall-clock budget
            prog = (ep / epochs) if epochs else min(1.0, (time.time() - t0) / (seconds or 1e9))
            for g in opt.param_groups:
                g["lr"] = cfg.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * prog)))
            opt.step()
            tot += loss.item() * len(i)
        ep += 1
        rec = dict(epoch=ep, loss=tot / n, wall=time.time() - t0)
        if val is not None and (ep % 10 == 0):
            rec["val_mse"] = action_mse(pol, val)
        hist.append(rec)
        if verbose and (ep % 10 == 0 or ep == 1):
            print({k: round(v, 5) if isinstance(v, float) else v for k, v in rec.items()}, flush=True)
    pol.eval()
    return pol, hist


@torch.no_grad()
def action_mse(pol: DiffusionPolicy, d: dict, max_rows: int = 2000, seed: int = 0) -> float:
    """MSE between the first sampled action of each chunk and the expert action
    (env action units, averaged over dims) on dataset ``d``."""
    O, A = make_chunks(d, pol.cfg.horizon)
    rng = np.random.default_rng(seed)
    i = rng.choice(len(O), min(max_rows, len(O)), replace=False)
    g = torch.Generator().manual_seed(seed)
    pred = pol.sample(torch.as_tensor(O[i]), generator=g)
    return float(((pred[:, 0] - torch.as_tensor(A[i, 0])) ** 2).mean())


class ChunkPolicy:
    """Closed-loop wrapper ``obs (n, D) -> action (n, A)`` executing the first
    ``n_action_steps`` of each sampled chunk before replanning (vectorised)."""

    def __init__(self, pol: DiffusionPolicy, n_action_steps: int | None = None, seed: int = 0):
        self.pol = pol
        self.k = n_action_steps or pol.cfg.n_action_steps
        self.g = torch.Generator().manual_seed(seed)
        self.queue = None
        self.ptr = None

    def reset(self, n: int) -> None:
        self.queue = np.zeros((n, self.pol.cfg.horizon, self.pol.cfg.act_dim), np.float32)
        self.ptr = np.full(n, 10 ** 6)

    def reset_idx(self, idx) -> None:
        self.ptr[idx] = 10 ** 6

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        n = obs.shape[0]
        if self.queue is None or self.queue.shape[0] != n:
            self.reset(n)
        need = self.ptr >= self.k
        if need.any():
            ch = self.pol.sample(torch.as_tensor(obs[need], dtype=torch.float32), generator=self.g).numpy()
            self.queue[need] = ch
            self.ptr[need] = 0
        a = self.queue[np.arange(n), self.ptr]
        self.ptr += 1
        return a


def config_dict(cfg: DiffusionConfig) -> dict:
    return asdict(cfg)
