"""AgSim: multi-robot orchard harvesting simulator."""
__version__ = "0.1.0"

# Must run before any numba compile: LLVM's Qualcomm Oryon ("oryon-1")
# scheduling model aborts the process on some njit code (see agsim/perf.py).
from agsim.perf import numba_cpu_workaround as _ncw  # noqa: E402
_ncw()
del _ncw
