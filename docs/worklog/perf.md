# perf work log
## Current state            (rewrite in place)
- Done:
  - `agsim/sensors/raycast/accel.py` — uniform-grid CSR accel (numpy builder), StaticScene cache keyed id(geom)+version+shapes, oracle-identical ray prep (`prepare_rays`), fruit grid layout.
  - `agsim/sensors/raycast/numba_backend.py` — registered "numba"; prange kernel, 3D-DDA over static grid + per-call fruit grid (njit counting sort `_build_grid`), cache=True, error_model=numpy, no fastmath.
  - `agsim/native/raycast.cpp` (C ABI `agsim_cast_rays`), `agsim/native/build.py` (auto g++ build, atomic), `agsim/native/CMakeLists.txt`; `agsim/sensors/raycast/native_backend.py` registered "native" via ctypes, OpenMP threads (`set_num_threads`).
  - `agsim/gpu/raycast_torch.py` registered "torch": tiled brute force, float64 on CPU, GPU only if gpu_enabled().
  - `agsim/perf.py` — Profiler (rolling ms), PROFILER/profile(), set_threads/get_threads, numba_cpu_workaround().
  - `agsim/__init__.py` — appended 3-line call to numba_cpu_workaround() (see Decisions; integrator please ack).
  - tests: `tests/verification/test_raycast_oracle.py`, `tests/unit/perf/test_perf_raycast.py`.
  - `scripts/bench_raycast.py` run; `docs/teams/perf.md` written (design, verification table, bench table, caveats).
- In progress: nothing — scope complete, final report sent.
- Last test run: `python -m pytest -q tests/unit/perf tests/verification/test_raycast_oracle.py` → 20 passed (1.4–2.3 s warm, 3 runs) @ 2026-12-05T22:02:51-05:00
- Last bench: native 4 thr 100k rays 6.7 M rays/s (5391x ref), numba 4 thr 3.7 M rays/s (2996x); 1 thr ~1.5–1.8 M rays/s.
## Next steps               (ordered; rewrite in place)
1. (optional) integrator: confirm keeping numba_cpu_workaround() call in agsim/__init__.py.
2. (optional) BVH or mailboxing if huge primitives appear; float32 GPU path tuning on real GPU.
## Decisions & rationale    (append)
- Uniform grid (not BVH) — simple, O(N) per-call rebuild for dynamic fruit; static grid cached.
- Separate static & fruit grids; per-category best with lowest-index tie-break, merged in oracle order with strict < — reproduces oracle argmin/take semantics exactly.
- Traversal stops only when cell t_exit >= min(best, max_range); AABBs padded 1e-7*(1+|scene|) — all hits that can win are found; foliage visits ALL candidate spheres (global j in u_ij).
- float64 everywhere, -ffp-contract=off, no fastmath — distances match to ~1e-13 rel.
- Grazing (exactly tangent) rays: ulp-level hit/miss coin flips vs np.einsum ordering — accepted only if the oracle itself flips under 1e-8 m origin perturbation; non-grazing rays require 0 mismatches.
- prepare_rays makes writable copies (read-only arrays caused a 2nd numba signature/compile).
- numba prange uses parallel_chunksize(256) — 1.5–2x better load balance (canopy vs sky rays).
- CELLS_PER_ITEM kept at 2 (0.5–8 tested; 1–2 best within noise).
## Contract requests / cross-team notes   (append)
- **CRITICAL for all numba users**: host CPU is Qualcomm Oryon (LLVM "oryon-1"); LLVM's sched model aborts the process ("UNREACHABLE ... TargetSchedule.cpp") when compiling njit funcs with many args / prange. neoverse-v2 also crashes. Fix: NUMBA_CPU_NAME=generic (also drops host features) set BEFORE the first numba compile in-process. Implemented in agsim.perf.numba_cpu_workaround(), called from agsim/__init__.py (integrator: please keep). agsim.sensors imports numba (estimation_jit, world/orchard/kernels) so it must be at package init.
- I deleted *.nbi/*.nbc numba cache files under agsim/ while debugging (harmless; they rebuild).
## Journal                  (append, newest last, timestamped `date -Is`)
- 2026-12-05T20:55:09-05:00 — accel, numba, native, torch backends, perf.py, oracle + unit tests written; 20 tests pass. Oryon LLVM crash diagnosed & worked around. Next: benchmark + docs.
- 2026-12-05T22:02:51-05:00 — bench run, docs/teams/perf.md written, numba chunksize 256. One unexplained 1 h pytest hang (killed; not reproducible in 3 reruns) noted as caveat. Done.
