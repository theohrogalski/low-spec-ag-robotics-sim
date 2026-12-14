"""numba ray caster: uniform-grid acceleration + ``prange`` over rays.

Exact semantics of the numpy oracle ``agsim.sensors.raycast.cast_rays``
(same signature, return types, foliage golden-ratio Beer-Lambert sampling,
hit kinds / indices / tie-breaks, max_range masking). All arithmetic is
float64 in the same operation order as the oracle, no fastmath, so distances
agree to ~1 ulp and kinds/indices agree except at measure-zero ties (see
docs/teams/perf.md).

Static geometry grid: ``accel.static_scene(geom)`` (cached by id+version).
Fruit grid: rebuilt per call with an O(N) counting sort (``_build_grid``).
Threads: ``agsim.perf.set_threads(n)`` (or ``numba.set_num_threads``).
"""
from __future__ import annotations

import math

import numpy as np

from agsim.perf import numba_cpu_workaround

numba_cpu_workaround()   # must precede the first numba compile (Oryon LLVM crash)
import numba  # noqa: E402
from numba import njit, prange  # noqa: E402

#: rays per dynamic work chunk (ray costs vary a lot: canopy vs open sky)
CHUNKSIZE = 256

from . import HIT_BOX, HIT_BRANCH, HIT_FOLIAGE, HIT_FRUIT, HIT_GROUND, HIT_NONE, GOLDEN, register_backend
from . import accel

INF = np.inf
_JIT = dict(cache=True, error_model="numpy", nogil=True)


@njit(**_JIT)
def _sphere(ox, oy, oz, dx, dy, dz, cx, cy, cz, r):
    """Oracle _ray_sphere for one pair -> (hit, t0, t1)."""
    ocx = ox - cx; ocy = oy - cy; ocz = oz - cz
    b = dx * ocx + dy * ocy + dz * ocz
    cc = (ocx * ocx + ocy * ocy + ocz * ocz) - r * r
    disc = b * b - cc
    if disc >= 0.0:
        sq = math.sqrt(disc)
        return True, -b - sq, -b + sq
    return False, 0.0, 0.0


@njit(**_JIT)
def _solid_sphere_t(ox, oy, oz, dx, dy, dz, cx, cy, cz, r):
    hit, t0, t1 = _sphere(ox, oy, oz, dx, dy, dz, cx, cy, cz, r)
    if not hit:
        return INF
    if t0 >= 0.0:
        return t0
    if t1 >= 0.0:
        return 0.0
    return INF


@njit(**_JIT)
def _capsule_t(ox, oy, oz, dx, dy, dz, ax, ay, az, bx, by, bz, r):
    bax = bx - ax; bay = by - ay; baz = bz - az
    baba = bax * bax + bay * bay + baz * baz
    oax = ox - ax; oay = oy - ay; oaz = oz - az
    bard = bax * dx + bay * dy + baz * dz
    baoa = bax * oax + bay * oay + baz * oaz
    rdoa = dx * oax + dy * oay + dz * oaz
    oaoa = oax * oax + oay * oay + oaz * oaz
    a = baba - bard * bard
    b = baba * rdoa - baoa * bard
    c = baba * oaoa - baoa * baoa - (r * r) * baba
    h = b * b - a * c
    t = INF
    if h >= 0.0 and abs(a) > 1e-12:
        th = (-b - math.sqrt(h)) / a
        y = baoa + th * bard
        if y > 0.0 and y < baba and th >= 0.0:
            t = th
    tc = _solid_sphere_t(ox, oy, oz, dx, dy, dz, ax, ay, az, r)
    if tc < t:
        t = tc
    tc = _solid_sphere_t(ox, oy, oz, dx, dy, dz, bx, by, bz, r)
    if tc < t:
        t = tc
    return t


@njit(**_JIT)
def _slab(o, d, lo, hi, tmin, tmax):
    dd = d if abs(d) >= 1e-12 else 1e-12
    inv = 1.0 / dd
    t1 = (lo - o) * inv
    t2 = (hi - o) * inv
    if t1 <= t2:
        a, b = t1, t2
    else:
        a, b = t2, t1
    return max(tmin, a), min(tmax, b)


@njit(**_JIT)
def _box_t(ox, oy, oz, dx, dy, dz, lo, hi):
    tmin = -INF; tmax = INF
    tmin, tmax = _slab(ox, dx, lo[0], hi[0], tmin, tmax)
    tmin, tmax = _slab(oy, dy, lo[1], hi[1], tmin, tmax)
    tmin, tmax = _slab(oz, dz, lo[2], hi[2], tmin, tmax)
    t0 = max(tmin, 0.0)
    if tmax >= t0:
        return t0
    return INF


@njit(**_JIT)
def _clip(o, d, lo, hi, tn, tf):
    if d != 0.0:
        t1 = (lo - o) / d
        t2 = (hi - o) / d
        if t1 > t2:
            t1, t2 = t2, t1
        return max(tn, t1), min(tf, t2)
    if o < lo or o > hi:
        return tn, -1.0
    return tn, tf


@njit(**_JIT)
def _axis(o, d, t, lo, cs, n):
    """Start cell and DDA state along one axis at ray parameter t."""
    c = int(math.floor(((o + t * d) - lo) / cs))
    c = min(max(c, 0), n - 1)
    if d > 0.0:
        return c, 1, ((lo + (c + 1) * cs) - o) / d, cs / d
    if d < 0.0:
        return c, -1, ((lo + c * cs) - o) / d, -cs / d
    return c, 0, INF, INF


@njit(**_JIT)
def _dda_init(ox, oy, oz, dx, dy, dz, glo, gcs, dims):
    """Clip ray to the grid AABB; returns (ok, t_start, ix,iy,iz, sx,sy,sz,
    tnext x,y,z, tdelta x,y,z)."""
    tn = 0.0; tf = INF
    tn, tf = _clip(ox, dx, glo[0], glo[0] + gcs[0] * dims[0], tn, tf)
    tn, tf = _clip(oy, dy, glo[1], glo[1] + gcs[1] * dims[1], tn, tf)
    tn, tf = _clip(oz, dz, glo[2], glo[2] + gcs[2] * dims[2], tn, tf)
    ix, sx, tx, ddx = _axis(ox, dx, tn, glo[0], gcs[0], dims[0])
    iy, sy, ty, ddy = _axis(oy, dy, tn, glo[1], gcs[1], dims[1])
    iz, sz, tz, ddz = _axis(oz, dz, tn, glo[2], gcs[2], dims[2])
    return tf >= tn, tn, ix, iy, iz, sx, sy, sz, tx, ty, tz, ddx, ddy, ddz


@njit(**_JIT)
def _dda_step(ix, iy, iz, sx, sy, sz, tx, ty, tz, ddx, ddy, ddz, dims):
    """Advance to the next cell -> (ok, ix, iy, iz, tx, ty, tz)."""
    if tx <= ty and tx <= tz:
        ix += sx; tx += ddx
        ok = sx != 0 and 0 <= ix < dims[0]
    elif ty <= tz:
        iy += sy; ty += ddy
        ok = sy != 0 and 0 <= iy < dims[1]
    else:
        iz += sz; tz += ddz
        ok = sz != 0 and 0 <= iz < dims[2]
    return ok, ix, iy, iz, tx, ty, tz


@njit(parallel=True, **_JIT)
def _cast_kernel(o, d, mr, u, ground_z,
                 sc, sr, kext, cp0, cp1, cr, blo, bhi,
                 glo, gcs, gdims, gstart, gitems,
                 fp, fr, flo, fcs, fdims, fstart, fitems,
                 out_d, out_k, out_i):
    R = o.shape[0]
    S = sc.shape[0]; C = cp0.shape[0]
    SC = S + C
    have_static = gitems.shape[0] > 0
    have_fruit = fitems.shape[0] > 0
    for i in prange(R):
        ox = o[i, 0]; oy = o[i, 1]; oz = o[i, 2]
        dx = d[i, 0]; dy = d[i, 1]; dz = d[i, 2]
        mri = mr[i]
        out_d[i] = INF; out_k[i] = HIT_NONE; out_i[i] = -1
        if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)
                and math.isfinite(ox) and math.isfinite(oy) and math.isfinite(oz)):
            continue
        ui = u[i]
        # ground
        tg = INF
        if dz < -1e-12:
            tg = (ground_z - oz) / dz
            if not (tg >= 0.0):
                tg = INF
        tf_ = INF; jf = -1     # foliage
        tc_ = INF; jc = -1     # capsule
        tb_ = INF; jb = -1     # box
        tr_ = INF; jr = -1     # fruit
        limit = min(tg, mri)
        if have_static:
            (ok, t0g, ix, iy, iz, sx, sy, sz, tx, ty, tz,
             ddx, ddy, ddz) = _dda_init(ox, oy, oz, dx, dy, dz, glo, gcs, gdims)
            if ok and t0g <= limit:
                while True:
                    cell = ix + gdims[0] * (iy + gdims[1] * iz)
                    for p in range(gstart[cell], gstart[cell + 1]):
                        it = gitems[p]
                        if it < S:
                            j = it
                            hit, t0, t1 = _sphere(ox, oy, oz, dx, dy, dz,
                                                  sc[j, 0], sc[j, 1], sc[j, 2], sr[j])
                            if hit and t1 > 0.0:
                                tin = max(t0, 0.0)
                                L = t1 - tin
                                x = ui + GOLDEN * (j + 1)
                                uij = x - math.floor(x)   # == np.mod(x, 1.0) exactly
                                pblock = 1.0 - math.exp(-kext[j] * L)
                                if uij < pblock:
                                    th = tin - math.log1p(-uij) / kext[j]
                                    if th < tf_ or (th == tf_ and j < jf):
                                        tf_ = th; jf = j
                        elif it < SC:
                            j = it - S
                            t = _capsule_t(ox, oy, oz, dx, dy, dz,
                                           cp0[j, 0], cp0[j, 1], cp0[j, 2],
                                           cp1[j, 0], cp1[j, 1], cp1[j, 2], cr[j])
                            if t < tc_ or (t == tc_ and t < INF and j < jc):
                                tc_ = t; jc = j
                        else:
                            j = it - SC
                            t = _box_t(ox, oy, oz, dx, dy, dz, blo[j], bhi[j])
                            if t < tb_ or (t == tb_ and t < INF and j < jb):
                                tb_ = t; jb = j
                    limit = min(limit, tf_, tc_, tb_)
                    if min(tx, min(ty, tz)) >= limit:
                        break
                    ok, ix, iy, iz, tx, ty, tz = _dda_step(
                        ix, iy, iz, sx, sy, sz, tx, ty, tz, ddx, ddy, ddz, gdims)
                    if not ok:
                        break
        if have_fruit:
            (ok, t0g, ix, iy, iz, sx, sy, sz, tx, ty, tz,
             ddx, ddy, ddz) = _dda_init(ox, oy, oz, dx, dy, dz, flo, fcs, fdims)
            if ok and t0g <= limit:
                while True:
                    cell = ix + fdims[0] * (iy + fdims[1] * iz)
                    for p in range(fstart[cell], fstart[cell + 1]):
                        j = fitems[p]
                        t = _solid_sphere_t(ox, oy, oz, dx, dy, dz,
                                            fp[j, 0], fp[j, 1], fp[j, 2], fr[j])
                        if t < tr_ or (t == tr_ and t < INF and j < jr):
                            tr_ = t; jr = j
                    limit = min(limit, tr_)
                    if min(tx, min(ty, tz)) >= limit:
                        break
                    ok, ix, iy, iz, tx, ty, tz = _dda_step(
                        ix, iy, iz, sx, sy, sz, tx, ty, tz, ddx, ddy, ddz, fdims)
                    if not ok:
                        break
        # merge in oracle order with strict <
        best = INF; bk = HIT_NONE; bi = -1
        if tg < best:
            best = tg; bk = HIT_GROUND; bi = -1
        if tf_ < best:
            best = tf_; bk = HIT_FOLIAGE; bi = jf
        if tc_ < best:
            best = tc_; bk = HIT_BRANCH; bi = jc
        if tb_ < best:
            best = tb_; bk = HIT_BOX; bi = jb
        if tr_ < best:
            best = tr_; bk = HIT_FRUIT; bi = jr
        if best > mri:
            continue
        out_d[i] = best; out_k[i] = bk; out_i[i] = bi


@njit(**_JIT)
def _build_grid(plo, phi, glo, gcs, dims):
    """Serial O(N) counting-sort CSR grid over AABBs (already padded)."""
    N = plo.shape[0]
    ncell = dims[0] * dims[1] * dims[2]
    start = np.zeros(ncell + 1, np.int64)
    rng = np.empty((N, 6), np.int64)
    for i in range(N):
        ok = True
        for k in range(3):
            a = (plo[i, k] - glo[k]) / gcs[k]
            b = (phi[i, k] - glo[k]) / gcs[k]
            if not (math.isfinite(a) and math.isfinite(b)):
                ok = False
                break
            rng[i, k] = min(max(int(math.floor(a)), 0), dims[k] - 1)
            rng[i, 3 + k] = min(max(int(math.floor(b)), 0), dims[k] - 1)
        if not ok:
            # empty range on ALL axes: rng is np.empty, so a half-marked row would leave the
            # y/z bounds as uninitialised memory and the loops below could spin for minutes
            for k in range(3):
                rng[i, k] = 1; rng[i, 3 + k] = 0
            continue
        for z in range(rng[i, 2], rng[i, 5] + 1):
            for y in range(rng[i, 1], rng[i, 4] + 1):
                for x in range(rng[i, 0], rng[i, 3] + 1):
                    start[x + dims[0] * (y + dims[1] * z) + 1] += 1
    for c in range(ncell):
        start[c + 1] += start[c]
    cur = start[:-1].copy()
    items = np.empty(start[ncell], np.int32)
    for i in range(N):
        for z in range(rng[i, 2], rng[i, 5] + 1):
            for y in range(rng[i, 1], rng[i, 4] + 1):
                for x in range(rng[i, 0], rng[i, 3] + 1):
                    c = x + dims[0] * (y + dims[1] * z)
                    items[cur[c]] = i
                    cur[c] += 1
    return start, items


def fruit_grid(fp, fr) -> accel.Grid:
    lay = accel.fruit_grid_layout(fp, fr)
    if lay is None:
        return accel.empty_grid()
    glo, cs, dims, pad = lay
    ar = np.abs(fr)[:, None]
    start, items = _build_grid(fp - ar - pad, fp + ar + pad, glo, cs, dims)
    return accel.Grid(glo, cs, dims, start, items, pad)


@register_backend("numba")
def cast_rays(geom, origins, dirs, max_range, u=None, fruit_pos=None, fruit_radius=None,
              ground_z: float = 0.0, chunk: int = 512):
    """numba-accelerated ``cast_rays`` (oracle semantics; ``chunk`` ignored).
    Returns (dist (R,) float64, kind (R,) int8, index (R,) int32)."""
    o, d, mr, uu = accel.prepare_rays(origins, dirs, max_range, u)
    st = accel.static_scene(geom)
    fp, fr = accel.fruit_arrays(fruit_pos, fruit_radius)
    fg = fruit_grid(fp, fr)
    g = st.grid
    R = o.shape[0]
    dist = np.empty(R, np.float64)
    kind = np.empty(R, np.int8)
    index = np.empty(R, np.int32)
    if R:
        with numba.parallel_chunksize(CHUNKSIZE):
            _cast_kernel(o, d, mr, uu, float(ground_z),
                         st.sc, st.sr, st.kext, st.cp0, st.cp1, st.cr, st.blo, st.bhi,
                         g.lo, g.cs, g.dims, g.start, g.items,
                         fp, fr, fg.lo, fg.cs, fg.dims, fg.start, fg.items,
                         dist, kind, index)
    return dist, kind, index
