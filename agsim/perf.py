"""Shared performance helpers (perf team).

* :class:`Profiler` -- lightweight named-section timers with rolling averages
  (ms) for the sim loop / GUI dashboard. Overhead ~1 us per section.
* :func:`set_threads` / :func:`get_threads` -- one knob for numba, torch and
  the native (OpenMP) ray caster.
* :func:`numba_cpu_workaround` -- avoids an LLVM crash on this machine's CPU
  (Qualcomm Oryon, LLVM name ``oryon-1``: incomplete scheduling model aborts
  the process with "UNREACHABLE ... TargetSchedule.cpp" when compiling e.g.
  any njit function with >~8 arguments or prange kernels). Sets
  NUMBA_CPU_NAME=generic (numba then also drops host feature flags: plain
  ARMv8-A + NEON). Must run before the first numba compile in the process;
  ideally ``agsim/__init__.py`` calls it (or export NUMBA_CPU_NAME=generic).

Usage::

    from agsim.perf import PROFILER
    with PROFILER.section("physics"):
        ...
    PROFILER.stats()   # {"physics": {"ms": 1.2, "max": 3.4, "last": 1.1, "n": 60}, ...}
"""
from __future__ import annotations

import os
import time
from collections import deque
from contextlib import contextmanager

# CPUs whose LLVM scheduling model crashes numba/llvmlite -> substitute model
_BAD_LLVM_CPUS = {"oryon-1": "generic"}


def numba_cpu_workaround() -> str | None:
    """If the host CPU is known to crash LLVM codegen, point numba at the
    generic CPU model (neoverse-v2 + host features was tried: also crashes).
    Respects an explicit ``NUMBA_CPU_NAME``. Returns the CPU name
    set, or None. Safe to call repeatedly; effective before the first compile."""
    if os.environ.get("NUMBA_CPU_NAME"):
        return None
    try:
        import llvmlite.binding as llb
        host = llb.get_host_cpu_name()
    except Exception:
        return None
    sub = _BAD_LLVM_CPUS.get(host)
    if sub is None:
        return None
    os.environ["NUMBA_CPU_NAME"] = sub
    try:
        import sys
        if "numba" in sys.modules:          # already imported: re-read env now
            from numba.core import config
            config.reload_config()
    except Exception:
        pass
    return sub


class _Stat:
    __slots__ = ("buf", "sum", "max", "last", "n")

    def __init__(self, window):
        self.buf = deque(maxlen=window)
        self.sum = 0.0
        self.max = 0.0
        self.last = 0.0
        self.n = 0

    def add(self, ms):
        if len(self.buf) == self.buf.maxlen:
            self.sum -= self.buf[0]
        self.buf.append(ms)
        self.sum += ms
        self.last = ms
        self.n += 1
        if len(self.buf) == 1 or self.n % self.buf.maxlen == 0:
            self.max = max(self.buf)   # refresh rolling max periodically
        else:
            self.max = max(self.max, ms)


class Profiler:
    """Named section timers with rolling-window averages (milliseconds).

    ``with prof.section("name"): ...`` or ``prof.add("name", ms)`` or
    ``t = prof.tic(); ...; prof.toc("name", t)``. ``enabled=False`` makes
    every call a cheap no-op. Not thread-safe per section name (fine for the
    single-threaded sim loop)."""

    def __init__(self, window: int = 60, enabled: bool = True):
        self.window = int(window)
        self.enabled = enabled
        self._s: dict[str, _Stat] = {}

    @contextmanager
    def section(self, name: str):
        if not self.enabled:
            yield
            return
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, (time.perf_counter() - t0) * 1e3)

    __call__ = section

    @staticmethod
    def tic() -> float:
        return time.perf_counter()

    def toc(self, name: str, t0: float) -> float:
        ms = (time.perf_counter() - t0) * 1e3
        self.add(name, ms)
        return ms

    def add(self, name: str, ms: float) -> None:
        if not self.enabled:
            return
        st = self._s.get(name)
        if st is None:
            st = self._s[name] = _Stat(self.window)
        st.add(float(ms))

    def mean(self, name: str) -> float:
        st = self._s.get(name)
        return st.sum / len(st.buf) if st and st.buf else 0.0

    def stats(self) -> dict:
        """{name: {"ms": rolling mean, "max": rolling max, "last", "n": total count}}"""
        return {k: {"ms": v.sum / len(v.buf), "max": v.max, "last": v.last, "n": v.n}
                for k, v in self._s.items() if v.buf}

    def summary(self, sort: bool = True) -> str:
        items = list(self.stats().items())
        if sort:
            items.sort(key=lambda kv: -kv[1]["ms"])
        return "  ".join(f"{k}:{v['ms']:.2f}ms" for k, v in items)

    def reset(self) -> None:
        self._s.clear()


#: process-wide default profiler (sim loop & GUI share it)
PROFILER = Profiler()


def profile(name: str):
    """Shortcut: ``with profile("lidar"): ...`` on the global PROFILER."""
    return PROFILER.section(name)


# ------------------------------------------------------------------ threads
_THREADS: int | None = None


def set_threads(n: int | None) -> int:
    """Set worker threads for numba, torch (intra-op) and the native OpenMP
    ray caster. ``None``/<=0 -> all cores. Returns the value applied."""
    global _THREADS
    ncpu = os.cpu_count() or 1
    n = ncpu if not n or n <= 0 else int(n)
    _THREADS = n
    os.environ["OMP_NUM_THREADS"] = str(n)
    try:
        numba_cpu_workaround()
        import numba
        numba.set_num_threads(min(n, numba.config.NUMBA_NUM_THREADS))
    except Exception:
        pass
    try:
        import sys
        if "torch" in sys.modules:
            sys.modules["torch"].set_num_threads(n)
    except Exception:
        pass
    return n


def get_threads() -> int:
    """Threads set by :func:`set_threads`, else OMP_NUM_THREADS, else cores."""
    if _THREADS is not None:
        return _THREADS
    try:
        return max(1, int(os.environ.get("OMP_NUM_THREADS", "")))
    except ValueError:
        return os.cpu_count() or 1
