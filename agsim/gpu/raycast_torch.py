"""torch ray caster (batched, tiled brute force). Registered as ``torch``.

=====================  GPU-OPTIONAL SECTION (see agsim/gpu/__init__.py)  =====================
Runs on the GPU only when ``agsim.gpu.gpu_enabled()`` (config ``compute.gpu``
or AGSIM_GPU=1, and a CUDA/MPS device present); otherwise on CPU torch with
identical semantics. That CPU path is what tests/verification/
test_raycast_oracle.py verifies against the numpy oracle.

Semantics are exactly those of ``agsim.sensors.raycast.cast_rays`` (same
signature/returns, foliage golden-ratio Beer-Lambert sampling with the global
sphere index, argmin tie-break = lowest index, category order ground <
foliage < branch < box < fruit with strict <, max_range masking).

Precision: float64 by default (CPU and CUDA). Set AGSIM_TORCH_RAY_FP32=1 to
compute in float32 on GPU (MPS has no float64 so it is always float32 there):
then distances agree to ~1e-5 relative and kinds may differ at near-ties.

Memory: work is tiled ``ray_tile x prim_tile`` (default 1024 x 4096 =>
~32 MB float64 per temporary); no acceleration structure (brute force is
what GPUs are good at; on CPU use the numba/native backends instead).
==============================================================================================
"""
from __future__ import annotations

import os

import numpy as np
import torch

from agsim.gpu import device as _gpu_device, gpu_enabled
from agsim.sensors.raycast import (GOLDEN, HIT_BOX, HIT_BRANCH, HIT_FOLIAGE, HIT_FRUIT,
                                   HIT_GROUND, HIT_NONE, register_backend)
from agsim.sensors.raycast import accel

RAY_TILE = 1024
PRIM_TILE = 4096


def _device_dtype():
    if gpu_enabled():                                   # ---- GPU path
        dev = _gpu_device()
        fp32 = dev.type == "mps" or os.environ.get("AGSIM_TORCH_RAY_FP32", "0") == "1"
        return dev, (torch.float32 if fp32 else torch.float64)
    return torch.device("cpu"), torch.float64           # ---- CPU path (default)


_CACHE: dict = {}


def _static(geom, dev, dt):
    key = accel._key(geom) + (str(dev), str(dt))
    ent = _CACHE.get(key)
    if ent is not None and ent[0] is geom:
        return ent[1]
    arrs = accel.scene_arrays(geom)
    T = tuple(_t(a, dt, dev) for a in arrs)
    _CACHE.clear()
    _CACHE[key] = (geom, T)
    return T


def _t(a, dt, dev):
    return torch.tensor(np.asarray(a), dtype=dt, device=dev)   # copies (inputs may be read-only)


def _sphere(o, d, c, r):
    """(R,3),(R,3),(S,3),(S,) -> hit mask, t0, t1 (R,S)."""
    oc = o[:, None, :] - c[None, :, :]
    b = (d[:, None, :] * oc).sum(-1)
    cc = (oc * oc).sum(-1) - (r * r)[None, :]
    disc = b * b - cc
    hit = disc >= 0
    sq = torch.sqrt(torch.clamp(disc, min=0.0))
    return hit, -b - sq, -b + sq


def _solid_sphere(o, d, c, r, inf):
    hit, t0, t1 = _sphere(o, d, c, r)
    z = torch.zeros_like(t0)
    t = torch.where(t0 >= 0, t0, torch.where(t1 >= 0, z, inf))
    return torch.where(hit, t, inf)


def _capsule(o, d, p0, p1, r, inf):
    ba = p1 - p0
    baba = (ba * ba).sum(-1)[None, :]
    oa = o[:, None, :] - p0[None, :, :]
    bard = (ba[None, :, :] * d[:, None, :]).sum(-1)
    baoa = (oa * ba[None]).sum(-1)
    rdoa = (oa * d[:, None, :]).sum(-1)
    oaoa = (oa * oa).sum(-1)
    a = baba - bard * bard
    b = baba * rdoa - baoa * bard
    c = baba * oaoa - baoa * baoa - (r * r)[None, :] * baba
    h = b * b - a * c
    ok = (h >= 0) & (a.abs() > 1e-12)
    th = (-b - torch.sqrt(torch.clamp(h, min=0.0))) / torch.where(ok, a, torch.ones_like(a))
    y = baoa + th * bard
    body = ok & (y > 0) & (y < baba) & (th >= 0)
    t = torch.where(body, th, inf)
    t = torch.minimum(t, _solid_sphere(o, d, p0, r, inf))
    t = torch.minimum(t, _solid_sphere(o, d, p1, r, inf))
    return t


def _box(o, d, lo, hi, inf):
    dd = torch.where(d.abs() < 1e-12, torch.full_like(d, 1e-12), d)
    inv = 1.0 / dd
    t1 = (lo[None] - o[:, None]) * inv[:, None]
    t2 = (hi[None] - o[:, None]) * inv[:, None]
    tmin = torch.minimum(t1, t2).amax(-1)
    tmax = torch.maximum(t1, t2).amin(-1)
    t0 = torch.clamp(tmin, min=0.0)
    return torch.where(tmax >= t0, t0, inf)


def _reduce(fn, n, best, bidx, *prim):
    """Tile over primitives; keep min t, ties -> lowest index (earlier tile wins)."""
    for s in range(0, n, PRIM_TILE):
        t = fn(*(p[s:s + PRIM_TILE] for p in prim))
        tm, jm = torch.min(t, dim=1)        # first index among equal minima
        better = tm < best
        best = torch.where(better, tm, best)
        bidx = torch.where(better, jm + s, bidx)
    return best, bidx


@register_backend("torch")
def cast_rays(geom, origins, dirs, max_range, u=None, fruit_pos=None, fruit_radius=None,
              ground_z: float = 0.0, chunk: int = RAY_TILE):
    """torch ``cast_rays`` (oracle semantics). ``chunk`` = rays per tile.
    Returns numpy (dist (R,) float64, kind (R,) int8, index (R,) int32)."""
    dev, dt = _device_dtype()
    o_np, d_np, mr_np, u_np = accel.prepare_rays(origins, dirs, max_range, u)
    sc, sr, kext, cp0, cp1, cr, blo, bhi = _static(geom, dev, dt)
    fp_np, fr_np = accel.fruit_arrays(fruit_pos, fruit_radius)
    fp = _t(fp_np, dt, dev)
    fr = _t(fr_np, dt, dev)
    R = o_np.shape[0]
    dist = np.full(R, np.inf)
    kind = np.zeros(R, np.int8)
    index = np.full(R, -1, np.int32)
    S, C, B, F = sc.shape[0], cp0.shape[0], blo.shape[0], fp.shape[0]
    chunk = max(1, int(chunk))
    with torch.no_grad():
        for s0 in range(0, R, chunk):
            o = _t(o_np[s0:s0 + chunk], dt, dev)
            d = _t(d_np[s0:s0 + chunk], dt, dev)
            mr = _t(mr_np[s0:s0 + chunk], dt, dev)
            uu = _t(u_np[s0:s0 + chunk], dt, dev)
            n = o.shape[0]
            inf = torch.tensor(float("inf"), dtype=dt, device=dev)
            infv = torch.full((n,), float("inf"), dtype=dt, device=dev)
            m1 = torch.full((n,), -1, dtype=torch.int64, device=dev)
            # ground
            tg = torch.where(d[:, 2] < -1e-12, (ground_z - o[:, 2]) / d[:, 2], infv)
            tg = torch.where(tg >= 0, tg, infv)
            best = tg
            bk = torch.where(torch.isfinite(tg), HIT_GROUND, HIT_NONE).to(torch.int64)
            bi = m1.clone()
            cats = []
            if S:
                def fol(c, r, k, j0):
                    hit, t0, t1 = _sphere(o, d, c, r)
                    valid = hit & (t1 > 0)
                    tin = torch.clamp(t0, min=0.0)
                    L = torch.where(valid, t1 - tin, torch.zeros_like(t1))
                    j = j0[None, :]
                    uij = torch.remainder(uu[:, None] + GOLDEN * (j + 1), 1.0)
                    pblock = 1.0 - torch.exp(-k[None, :] * L)
                    blocked = valid & (uij < pblock)
                    th = tin - torch.log1p(-uij) / k[None, :]
                    return torch.where(blocked, th, inf)
                jidx = torch.arange(S, dtype=dt, device=dev)
                cats.append((HIT_FOLIAGE, _reduce(fol, S, infv, m1, sc, sr, kext, jidx)))
            if C:
                cats.append((HIT_BRANCH, _reduce(
                    lambda a, b, r: _capsule(o, d, a, b, r, inf), C, infv, m1, cp0, cp1, cr)))
            if B:
                cats.append((HIT_BOX, _reduce(
                    lambda lo, hi: _box(o, d, lo, hi, inf), B, infv, m1, blo, bhi)))
            if F:
                cats.append((HIT_FRUIT, _reduce(
                    lambda c, r: _solid_sphere(o, d, c, r, inf), F, infv, m1, fp, fr)))
            for k, (t, j) in cats:
                better = t < best
                best = torch.where(better, t, best)
                bk = torch.where(better, k, bk)
                bi = torch.where(better, j, bi)
            miss = best > mr
            best = torch.where(miss, infv, best)
            bk = torch.where(miss, HIT_NONE, bk)
            bi = torch.where(miss, -1, bi)
            dist[s0:s0 + n] = best.to(torch.float64).cpu().numpy()
            kind[s0:s0 + n] = bk.cpu().numpy().astype(np.int8)
            index[s0:s0 + n] = bi.cpu().numpy().astype(np.int32)
    return dist, kind, index
