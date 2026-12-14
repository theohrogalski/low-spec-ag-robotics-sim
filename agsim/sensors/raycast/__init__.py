"""Ray casting against SceneGeometry + dynamic fruit spheres.

THIS FILE IS THE REFERENCE (ORACLE) IMPLEMENTATION. It is pure numpy,
deliberately simple, chunked, and slow. Fast backends (numba grid/BVH,
C++ native, torch GPU) live next to it and MUST match it exactly given the
same uniforms ``u`` (verified in tests/verification/test_raycast_oracle.py).

Foliage model (Beer-Lambert): each foliage sphere has density d in [0,1)
= probability that a ray through its centre (chord 2r) is blocked. The
extinction coefficient is k = -ln(1-d) / (2 r). A ray crossing a chord of
length L is blocked with prob 1 - exp(-k L); the hit point is sampled from
the truncated exponential along the chord using the per-(ray) uniform
``u[i]`` combined with the sphere index via a hash so results are
deterministic and backend-independent:

    u_ij = frac(u[i] + 0.6180339887498949 * (j + 1))   (golden-ratio sequence)
    blocked iff u_ij < 1 - exp(-k L)
    t_hit = t_enter - ln(1 - u_ij) / k        (inverse CDF, < t_exit when blocked)

Hit kinds: 0 none, 1 ground, 2 foliage, 3 branch(capsule), 4 box, 5 fruit
"""
from __future__ import annotations

import warnings

import numpy as np

from agsim.core.registry import register as _registry_register

HIT_NONE, HIT_GROUND, HIT_FOLIAGE, HIT_BRANCH, HIT_BOX, HIT_FRUIT = 0, 1, 2, 3, 4, 5
GOLDEN = 0.6180339887498949

_BACKENDS = {}


def register_backend(name):
    """Register a cast_rays-compatible backend. It is also entered in the plugin registry
    (category "raycaster") so ``lookup("raycaster", name)`` / ``available("raycaster")`` work;
    a raycaster is a function, so use lookup() rather than build()."""
    def deco(fn):
        _BACKENDS[name] = fn
        _registry_register("raycaster", name)(fn)
        return fn
    return deco


_WARNED: set[str] = set()


def get_raycaster(name: str = "numpy", warn: bool = True):
    """Return cast_rays-compatible function for backend name; falls back to numpy
    (the slow reference) with a one-time warning if the backend is unavailable."""
    err = None
    if name not in _BACKENDS:
        try:
            if name == "numba":
                from . import numba_backend  # noqa: F401
            elif name == "native":
                from . import native_backend  # noqa: F401
            elif name == "torch":
                from agsim.gpu import raycast_torch  # noqa: F401
        except ImportError as e:
            err = e
    if name not in _BACKENDS and warn and name not in _WARNED:
        _WARNED.add(name)
        hint = {"numba": "pip install -e '.[fast]'", "native": "needs g++ or clang++",
                "torch": "pip install -e '.[ml]'"}.get(name, f"known: {sorted(_BACKENDS)}")
        warnings.warn(f"raycaster {name!r} unavailable ({err or 'unknown name'}); using the slow "
                      f"numpy reference instead ({hint})", RuntimeWarning, stacklevel=2)
    return _BACKENDS.get(name, _BACKENDS["numpy"])


def available_backends() -> list[str]:
    for n in ("numba", "native", "torch"):
        get_raycaster(n, warn=False)
    return sorted(_BACKENDS)


def _ray_sphere(o, d, c, r):
    """o,d (R,3); c (S,3); r (S,) -> t0,t1 (R,S) entry/exit, nan if miss."""
    oc = o[:, None, :] - c[None, :, :]
    b = np.einsum("rk,rsk->rs", d, oc)
    cc = np.einsum("rsk,rsk->rs", oc, oc) - (r * r)[None, :]
    disc = b * b - cc
    hit = disc >= 0
    sq = np.sqrt(np.where(hit, disc, 0.0))
    t0 = np.where(hit, -b - sq, np.nan)
    t1 = np.where(hit, -b + sq, np.nan)
    return t0, t1


def _ray_capsule(o, d, p0, p1, r):
    """Exact ray-capsule first intersection t (R,C), inf if miss.
    Capsule = cylinder segment p0-p1 with hemispherical caps."""
    R, C = o.shape[0], p0.shape[0]
    ba = (p1 - p0)                                  # (C,3)
    baba = np.einsum("ck,ck->c", ba, ba)            # (C,)
    oa = o[:, None, :] - p0[None, :, :]             # (R,C,3)
    bard = np.einsum("ck,rk->rc", ba, d)            # (R,C)
    baoa = np.einsum("ck,rck->rc", ba, oa)
    rdoa = np.einsum("rk,rck->rc", d, oa)
    oaoa = np.einsum("rck,rck->rc", oa, oa)
    a = baba[None, :] - bard * bard
    b = baba[None, :] * rdoa - baoa * bard
    c = baba[None, :] * oaoa - baoa * baoa - (r * r)[None, :] * baba[None, :]
    h = b * b - a * c
    t = np.full((R, C), np.inf)
    ok = (h >= 0) & (np.abs(a) > 1e-12)
    th = np.where(ok, (-b - np.sqrt(np.where(h >= 0, h, 0))) / np.where(ok, a, 1), np.inf)
    with np.errstate(invalid="ignore"):
        y = baoa + np.where(np.isfinite(th), th, 0.0) * bard
    body = ok & (y > 0) & (y < baba[None, :]) & (th >= 0)
    t = np.where(body, th, t)
    # caps
    for pc in (p0, p1):
        t0, t1 = _ray_sphere(o, d, pc, r)
        tc = np.where(np.isnan(t0), np.inf, np.where(t0 >= 0, t0, np.where(t1 >= 0, 0.0, np.inf)))
        t = np.minimum(t, tc)
    return t


def _ray_box(o, d, lo, hi):
    inv = 1.0 / np.where(np.abs(d) < 1e-12, 1e-12, d)
    t1 = (lo[None] - o[:, None]) * inv[:, None]
    t2 = (hi[None] - o[:, None]) * inv[:, None]
    tmin = np.max(np.minimum(t1, t2), axis=2)
    tmax = np.min(np.maximum(t1, t2), axis=2)
    hit = (tmax >= np.maximum(tmin, 0))
    return np.where(hit, np.maximum(tmin, 0), np.inf)


@register_backend("numpy")
def cast_rays(geom, origins, dirs, max_range, u=None, fruit_pos=None, fruit_radius=None,
              ground_z: float = 0.0, chunk: int = 512):
    """Cast R rays. Returns (dist (R,) float64 [inf if no hit within max_range],
    kind (R,) int8, index (R,) int32 primitive index or -1).

    origins, dirs: (R,3) (dirs need not be normalised; normalised here)
    max_range: float or (R,)
    u: (R,) uniforms in [0,1) for foliage sampling; None => foliage opaque
       only where density==1 (i.e. deterministic transparency u=0.999..)
    fruit_pos/radius: dynamic spheres (opaque), optional
    """
    o_all = np.asarray(origins, np.float64)
    d_all = np.asarray(dirs, np.float64)
    d_all = d_all / np.linalg.norm(d_all, axis=1, keepdims=True)
    Rn = o_all.shape[0]
    mr_all = np.broadcast_to(np.asarray(max_range, np.float64), (Rn,))
    u_all = np.full(Rn, 0.999999) if u is None else np.asarray(u, np.float64)
    dist = np.full(Rn, np.inf)
    kind = np.zeros(Rn, np.int8)
    index = np.full(Rn, -1, np.int32)

    sc = geom.sphere_center.astype(np.float64); sr = geom.sphere_radius.astype(np.float64)
    sd = np.clip(geom.sphere_density.astype(np.float64), 0.0, 0.999999)
    kext = -np.log1p(-sd) / np.maximum(2 * sr, 1e-9)
    cp0 = geom.capsule_p0.astype(np.float64); cp1 = geom.capsule_p1.astype(np.float64)
    cr = geom.capsule_radius.astype(np.float64)
    blo = geom.box_lo.astype(np.float64); bhi = geom.box_hi.astype(np.float64)
    fp = None if fruit_pos is None else np.asarray(fruit_pos, np.float64)
    fr = None if fruit_radius is None else np.asarray(fruit_radius, np.float64)

    for s in range(0, Rn, chunk):
        o = o_all[s:s + chunk]; d = d_all[s:s + chunk]; mr = mr_all[s:s + chunk]
        uu = u_all[s:s + chunk]
        R = o.shape[0]
        best = np.full(R, np.inf); bk = np.zeros(R, np.int8); bi = np.full(R, -1, np.int32)

        def take(t, k, idx):
            nonlocal best, bk, bi
            better = t < best
            best = np.where(better, t, best)
            bk = np.where(better, k, bk).astype(np.int8)
            bi = np.where(better, idx, bi).astype(np.int32)

        # ground plane
        with np.errstate(divide="ignore", invalid="ignore"):
            tg = np.where(d[:, 2] < -1e-12, (ground_z - o[:, 2]) / d[:, 2], np.inf)
        tg = np.where(tg >= 0, tg, np.inf)
        take(tg, HIT_GROUND, np.full(R, -1))

        if sc.shape[0]:
            t0, t1 = _ray_sphere(o, d, sc, sr)
            valid = ~np.isnan(t0) & (t1 > 0)
            tin = np.where(valid, np.maximum(t0, 0.0), np.inf)
            L = np.where(valid, t1 - np.maximum(t0, 0.0), 0.0)
            j = np.arange(sc.shape[0])[None, :]
            uij = np.mod(uu[:, None] + GOLDEN * (j + 1), 1.0)
            pblock = 1.0 - np.exp(-kext[None, :] * L)
            blocked = valid & (uij < pblock)
            with np.errstate(divide="ignore", invalid="ignore"):
                th = tin - np.log1p(-uij) / kext[None, :]
            th = np.where(blocked, th, np.inf)
            jmin = np.argmin(th, axis=1)
            take(th[np.arange(R), jmin], HIT_FOLIAGE, jmin)

        if cp0.shape[0]:
            tc = _ray_capsule(o, d, cp0, cp1, cr)
            jmin = np.argmin(tc, axis=1)
            take(tc[np.arange(R), jmin], HIT_BRANCH, jmin)

        if blo.shape[0]:
            tb = _ray_box(o, d, blo, bhi)
            jmin = np.argmin(tb, axis=1)
            take(tb[np.arange(R), jmin], HIT_BOX, jmin)

        if fp is not None and fp.shape[0]:
            t0, t1 = _ray_sphere(o, d, fp, fr)
            tf = np.where(np.isnan(t0), np.inf, np.where(t0 >= 0, t0, np.where(t1 >= 0, 0.0, np.inf)))
            jmin = np.argmin(tf, axis=1)
            take(tf[np.arange(R), jmin], HIT_FRUIT, jmin)

        miss = best > mr
        best[miss] = np.inf; bk[miss] = HIT_NONE; bi[miss] = -1
        dist[s:s + chunk] = best; kind[s:s + chunk] = bk; index[s:s + chunk] = bi
    return dist, kind, index
