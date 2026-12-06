"""Native (C++17 / OpenMP) ray caster via ctypes. Registered as ``native``.

Exact semantics of the numpy oracle ``agsim.sensors.raycast.cast_rays``
(float64, same operation order, -ffp-contract=off). Same uniform-grid
acceleration as the numba backend (static grid from ``accel.static_scene``,
cached by id(geom)+version; fruit grid built in C++ per call).

The shared library is compiled automatically on first import if missing or
older than the source (``agsim/native/build.py``; needs g++/clang++). If no
compiler is available importing this module raises ``ImportError`` (subclass
``NativeBuildError``) with an explanation and ``get_raycaster("native")``
falls back to numpy.

Threads: ``set_num_threads(n)`` here, or ``agsim.perf.set_threads(n)``;
default = ``agsim.perf.get_threads()`` (OMP_NUM_THREADS or all cores).
"""
from __future__ import annotations

import ctypes as ct
import warnings

import numpy as np

from . import register_backend
from . import accel

try:
    from agsim.native import build as _build
    _LIBPATH = _build.build()
except ImportError as e:  # NativeBuildError
    warnings.warn(str(e), RuntimeWarning, stacklevel=2)
    raise

_lib = ct.CDLL(str(_LIBPATH))
_P = ct.c_void_p
_I64 = ct.c_int64
_D = ct.c_double
_lib.agsim_cast_rays.restype = ct.c_int
_lib.agsim_cast_rays.argtypes = [
    _I64, _P, _P, _P, _P, _D,           # R, o, d, mr, u, ground_z
    _I64, _P, _P, _P,                   # S, sc, sr, kext
    _I64, _P, _P, _P,                   # C, cp0, cp1, cr
    _I64, _P, _P,                       # B, blo, bhi
    _P, _P, _P, _P, _P, _I64,           # static grid lo, cs, dims, start, items, n_items
    _I64, _P, _P,                       # F, fp, fr
    _P, _P, _P, _D,                     # fruit grid lo, cs, dims, pad
    _P, _P, _P, ct.c_int,               # out dist, kind, index, nthreads
]
_lib.agsim_max_threads.restype = ct.c_int

_NTHREADS: int | None = None


def set_num_threads(n: int | None) -> None:
    """OpenMP threads for the native caster (None => agsim.perf.get_threads())."""
    global _NTHREADS
    _NTHREADS = None if n is None else max(1, int(n))


def get_num_threads() -> int:
    if _NTHREADS is not None:
        return _NTHREADS
    from agsim.perf import get_threads
    return get_threads()


def _p(a):
    return a.ctypes.data_as(_P)


def _i64(a):
    return np.ascontiguousarray(a, np.int64)


@register_backend("native")
def cast_rays(geom, origins, dirs, max_range, u=None, fruit_pos=None, fruit_radius=None,
              ground_z: float = 0.0, chunk: int = 512):
    """C++ ``cast_rays`` (oracle semantics; ``chunk`` ignored).
    Returns (dist (R,) float64, kind (R,) int8, index (R,) int32)."""
    o, d, mr, uu = accel.prepare_rays(origins, dirs, max_range, u)
    st = accel.static_scene(geom)
    fp, fr = accel.fruit_arrays(fruit_pos, fruit_radius)
    lay = accel.fruit_grid_layout(fp, fr)
    S, C, B = st.counts
    g = st.grid
    R = o.shape[0]
    dist = np.empty(R, np.float64)
    kind = np.empty(R, np.int8)
    index = np.empty(R, np.int32)
    if R == 0:
        return dist, kind, index
    gdims = _i64(g.dims)
    if lay is None:
        F, flo, fcs, fdims, fpad = 0, None, None, None, 0.0
    else:
        F = fp.shape[0]
        flo, fcs, fdims, fpad = lay
        flo = np.ascontiguousarray(flo); fcs = np.ascontiguousarray(fcs); fdims = _i64(fdims)
    _lib.agsim_cast_rays(
        R, _p(o), _p(d), _p(mr), _p(uu), float(ground_z),
        S, _p(st.sc), _p(st.sr), _p(st.kext),
        C, _p(st.cp0), _p(st.cp1), _p(st.cr),
        B, _p(st.blo), _p(st.bhi),
        _p(g.lo), _p(g.cs), _p(gdims), _p(g.start), _p(g.items), g.n_entries,
        F, _p(fp), _p(fr),
        None if flo is None else _p(flo), None if fcs is None else _p(fcs),
        None if fdims is None else _p(fdims), float(fpad),
        _p(dist), _p(kind), _p(index), int(get_num_threads()))
    return dist, kind, index
