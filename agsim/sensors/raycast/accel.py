"""Spatial acceleration for the fast ray casters (numba / native backends).

A **uniform grid** (CSR layout) over primitive AABBs. Shared by
``numba_backend`` and ``native_backend``; pure numpy, so it has no numba
dependency.

Correctness argument (why grid traversal reproduces the brute-force oracle
in ``agsim.sensors.raycast.cast_rays`` exactly):

* every primitive is registered in every cell its AABB (padded by ``pad``)
  overlaps; any hit point ``o + t d`` the oracle can report (sphere/capsule/box
  surface point, foliage sample point inside a sphere, or the ray origin when
  it starts inside a primitive) lies inside that padded AABB;
* cells are visited in ray order (3D-DDA); after processing a cell we stop
  only once the cell's exit parameter ``t_exit >= min(best_so_far, max_range)``.
  Any hit with ``t <= best`` lies in a closed, already-visited cell (the pad
  absorbs the ~1e-15 rounding of DDA boundaries), so the *per-category*
  minimum among hits that can still win is exact;
* per-category ties are broken by lowest primitive index (oracle uses
  ``argmin``), categories are merged in oracle order (ground, foliage,
  branch, box, fruit) with strict ``<``;
* foliage sampling uses the GLOBAL sphere index ``j`` and takes the minimum
  sampled ``t`` over *all* blocked spheres (we never stop at the first entered
  sphere), identical to the oracle.

Static geometry (spheres / capsules / boxes) is cached keyed by
``(id(geom), geom.version, array shapes)``; bump ``geom.version`` whenever the
geometry arrays are changed in place. Fruit spheres are dynamic and gridded
per call by the backends (O(N) counting sort).

Static item encoding: ``id < S`` sphere ``id``; ``S <= id < S+C`` capsule
``id-S``; ``id >= S+C`` box ``id-S-C``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: grid resolution heuristic: target number of cells per primitive
CELLS_PER_ITEM = 2.0
MAX_CELLS = 1 << 21
MAX_DIM = 1024


@dataclass
class Grid:
    lo: np.ndarray       # (3,) float64 grid min corner
    cs: np.ndarray       # (3,) float64 cell size per axis
    dims: np.ndarray     # (3,) int64 cells per axis
    start: np.ndarray    # (ncell+1,) int64 CSR offsets
    items: np.ndarray    # (M,) int32 primitive ids, ascending within a cell
    pad: float = 0.0

    @property
    def hi(self) -> np.ndarray:
        return self.lo + self.cs * self.dims

    @property
    def n_entries(self) -> int:
        return int(self.items.shape[0])


def empty_grid() -> Grid:
    return Grid(np.zeros(3), np.ones(3), np.ones(3, np.int64),
                np.zeros(2, np.int64), np.zeros(0, np.int32))


def grid_pad(lo: np.ndarray, hi: np.ndarray) -> float:
    """Registration padding (m): generous vs. float64 DDA rounding, tiny vs. cells."""
    m = float(np.max(np.abs(np.concatenate([lo, hi])))) if lo.size else 1.0
    return 1e-7 * (1.0 + m)


def choose_grid(lo, hi, n_items: int, cells_per_item: float = CELLS_PER_ITEM,
                max_cells: int = MAX_CELLS, max_dim: int = MAX_DIM):
    """Grid layout for bounds [lo, hi] and ``n_items`` primitives.
    Returns (lo (3,), cs (3,), dims (3,) int64). Cells are ~cubic."""
    lo = np.asarray(lo, np.float64)
    hi = np.asarray(hi, np.float64)
    ext = np.maximum(hi - lo, 1e-6)
    target = float(np.clip(n_items * cells_per_item, 1, max_cells))
    cs = (np.prod(ext) / target) ** (1.0 / 3.0)
    # flat scenes: do not let a thin axis shrink cells below its own extent
    for _ in range(2):
        thin = ext < cs
        if not thin.any() or thin.all():
            break
        # thin axes get a single cell; spread the cell budget over the others
        cs = (np.prod(ext[~thin]) / target) ** (1.0 / (~thin).sum())
    dims = np.clip(np.ceil(ext / cs), 1, max_dim).astype(np.int64)
    while np.prod(dims) > max_cells:
        dims = np.maximum(dims // 2, 1)
    return lo, ext / dims, dims


def build_grid(plo, phi, glo, cs, dims, valid=None) -> tuple[np.ndarray, np.ndarray]:
    """CSR cell lists for padded primitive AABBs [plo, phi] (N,3).
    Returns (start (ncell+1,) int64, items (M,) int32), items ascending per cell."""
    plo = np.asarray(plo, np.float64)
    phi = np.asarray(phi, np.float64)
    N = plo.shape[0]
    ncell = int(np.prod(dims))
    if N == 0:
        return np.zeros(ncell + 1, np.int64), np.zeros(0, np.int32)
    hi_i = dims - 1
    with np.errstate(invalid="ignore"):
        f0 = np.floor((plo - glo) / cs)
        f1 = np.floor((phi - glo) / cs)
    # finiteness BEFORE clipping: np.clip maps +-inf to a valid cell, which used to admit them
    ok = np.all(np.isfinite(f0) & np.isfinite(f1), axis=1)
    i0 = np.clip(np.nan_to_num(f0), 0, hi_i)
    i1 = np.clip(np.nan_to_num(f1), 0, hi_i)
    if valid is not None:
        ok &= valid
    i0 = np.where(ok[:, None], i0, 0).astype(np.int64)
    i1 = np.where(ok[:, None], i1, 0).astype(np.int64)
    ext = i1 - i0 + 1
    cnt = np.where(ok, np.prod(ext, axis=1), 0)
    total = int(cnt.sum())
    pid = np.repeat(np.arange(N), cnt)
    off = np.repeat(np.cumsum(cnt) - cnt, cnt)
    local = np.arange(total) - off
    ex = ext[pid]
    lx = local % ex[:, 0]
    rem = local // ex[:, 0]
    ly = rem % ex[:, 1]
    lz = rem // ex[:, 1]
    cell = (i0[pid, 0] + lx) + dims[0] * ((i0[pid, 1] + ly) + dims[1] * (i0[pid, 2] + lz))
    order = np.argsort(cell, kind="stable")
    items = pid[order].astype(np.int32)
    start = np.zeros(ncell + 1, np.int64)
    np.cumsum(np.bincount(cell, minlength=ncell), out=start[1:])
    return start, items


def make_grid(plo, phi, cells_per_item: float = CELLS_PER_ITEM) -> Grid:
    """Grid over AABBs (N,3) (unpadded); non-finite AABBs are skipped."""
    plo = np.asarray(plo, np.float64)
    phi = np.asarray(phi, np.float64)
    valid = np.all(np.isfinite(plo) & np.isfinite(phi), axis=1)
    if not valid.any():
        return empty_grid()
    lo = plo[valid].min(axis=0)
    hi = phi[valid].max(axis=0)
    pad = grid_pad(lo, hi)
    lo, cs, dims = choose_grid(lo - 2 * pad, hi + 2 * pad, int(valid.sum()), cells_per_item)
    start, items = build_grid(plo - pad, phi + pad, lo, cs, dims, valid)
    return Grid(lo, cs, dims, start, items, pad)


# ------------------------------------------------------------ static scene cache
@dataclass
class StaticScene:
    """float64 contiguous copies of SceneGeometry + derived data + grid."""
    sc: np.ndarray; sr: np.ndarray; kext: np.ndarray
    cp0: np.ndarray; cp1: np.ndarray; cr: np.ndarray
    blo: np.ndarray; bhi: np.ndarray
    grid: Grid
    key: tuple

    @property
    def counts(self):
        return self.sc.shape[0], self.cp0.shape[0], self.blo.shape[0]


def _f64(a, shape_tail=()):
    return np.array(np.asarray(a, np.float64).reshape((-1,) + shape_tail))   # writable copy


def scene_arrays(geom):
    """Exactly the oracle's float64 conversions (incl. Beer-Lambert k)."""
    sc = _f64(geom.sphere_center, (3,)); sr = _f64(geom.sphere_radius)
    sd = np.clip(np.asarray(geom.sphere_density).astype(np.float64), 0.0, 0.999999)
    kext = np.array(-np.log1p(-sd) / np.maximum(2 * sr, 1e-9))
    cp0 = _f64(geom.capsule_p0, (3,)); cp1 = _f64(geom.capsule_p1, (3,))
    cr = _f64(geom.capsule_radius)
    blo = _f64(geom.box_lo, (3,)); bhi = _f64(geom.box_hi, (3,))
    return sc, sr, kext, cp0, cp1, cr, blo, bhi


def static_aabbs(sc, sr, cp0, cp1, cr, blo, bhi):
    ar = np.abs(sr)[:, None]
    acr = np.abs(cr)[:, None]
    lo = np.concatenate([sc - ar, np.minimum(cp0, cp1) - acr, np.minimum(blo, bhi)])
    hi = np.concatenate([sc + ar, np.maximum(cp0, cp1) + acr, np.maximum(blo, bhi)])
    return lo, hi


def _key(geom):
    return (id(geom), getattr(geom, "version", 0),
            np.shape(geom.sphere_center), np.shape(geom.capsule_p0), np.shape(geom.box_lo))


_CACHE: dict = {}
_CACHE_MAX = 4


def static_scene(geom, cells_per_item: float = CELLS_PER_ITEM) -> StaticScene:
    """Cached StaticScene for ``geom`` (keyed by id + version + shapes)."""
    key = _key(geom) + (cells_per_item,)
    ent = _CACHE.get(key)
    if ent is not None and ent[0] is geom:
        return ent[1]
    arrs = scene_arrays(geom)
    sc, sr, kext, cp0, cp1, cr, blo, bhi = arrs
    lo, hi = static_aabbs(sc, sr, cp0, cp1, cr, blo, bhi)
    grid = make_grid(lo, hi, cells_per_item)
    st = StaticScene(*arrs, grid=grid, key=key)
    if len(_CACHE) >= _CACHE_MAX:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[key] = (geom, st)   # holding geom keeps id() from being reused
    return st


def clear_cache() -> None:
    _CACHE.clear()


# ------------------------------------------------------------ per-call helpers
def prepare_rays(origins, dirs, max_range, u):
    """Oracle-identical ray preprocessing -> (o, d, mr, u) float64 contiguous."""
    o = np.ascontiguousarray(np.asarray(origins, np.float64).reshape(-1, 3))
    d = np.asarray(dirs, np.float64).reshape(-1, 3)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.ascontiguousarray(d / np.linalg.norm(d, axis=1, keepdims=True))
    R = o.shape[0]
    # writable copies: one numba signature, no read-only array types
    mr = np.array(np.broadcast_to(np.asarray(max_range, np.float64), (R,)))
    uu = np.full(R, 0.999999) if u is None else np.array(
        np.broadcast_to(np.asarray(u, np.float64), (R,)))
    return o, d, mr, uu


def fruit_arrays(fruit_pos, fruit_radius):
    if fruit_pos is None or fruit_radius is None:
        return np.zeros((0, 3)), np.zeros(0)
    fp = np.array(np.asarray(fruit_pos, np.float64).reshape(-1, 3))
    fr = np.array(np.broadcast_to(np.asarray(fruit_radius, np.float64), (fp.shape[0],)))
    return fp, fr


def fruit_grid_layout(fp, fr, cells_per_item: float = CELLS_PER_ITEM):
    """Bounds/layout for the per-call fruit grid -> (lo, cs, dims, pad) or None."""
    if fp.shape[0] == 0:
        return None
    ar = np.abs(fr)[:, None]
    lo = fp - ar
    hi = fp + ar
    ok = np.all(np.isfinite(lo) & np.isfinite(hi), axis=1)
    if not ok.all():
        if not ok.any():
            return None
        lo, hi = lo[ok], hi[ok]
    lo = lo.min(axis=0); hi = hi.max(axis=0)
    pad = grid_pad(lo, hi)
    glo, cs, dims = choose_grid(lo - 2 * pad, hi + 2 * pad, int(ok.sum()), cells_per_item)
    return glo, cs, dims, pad


def make_fruit_grid(fp, fr, cells_per_item: float = CELLS_PER_ITEM) -> Grid:
    lay = fruit_grid_layout(fp, fr, cells_per_item)
    if lay is None:
        return empty_grid()
    glo, cs, dims, pad = lay
    ar = np.abs(fr)[:, None]
    start, items = build_grid(fp - ar - pad, fp + ar + pad, glo, cs, dims)
    return Grid(glo, cs, dims, start, items, pad)
