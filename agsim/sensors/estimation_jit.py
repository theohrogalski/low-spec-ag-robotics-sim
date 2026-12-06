"""numba ``njit`` for sensor kernels, with a pure-Python fallback (numba is
optional). Applies ``agsim.perf.numba_cpu_workaround()`` first: LLVM in the
shipped numba crashes generating code for this host CPU model (see
docs/teams/perf.md)."""
try:
    try:
        from agsim.perf import numba_cpu_workaround
        numba_cpu_workaround()
    except ImportError:  # pragma: no cover
        pass
    from numba import njit  # noqa: F401
except ImportError:  # pragma: no cover
    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f
