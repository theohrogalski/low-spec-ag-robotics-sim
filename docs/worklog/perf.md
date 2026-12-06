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
- In progress: `scripts/bench_raycast.py` written, not yet run; `docs/teams/perf.md` not yet written.
- Last test run: `python -m pytest -q tests/unit/perf tests/verification/test_raycast_oracle.py` → 20 passed (18.9 s) @ 2026-12-05T20:55:09-05:00
## Next steps               (ordered; rewrite in place)
1. Run `python scripts/bench_raycast.py` (≤4 threads), tune accel.CELLS_PER_ITEM if needed, target ≥50x ref.
2. Write docs/teams/perf.md (design, verification stats, bench table, caveats).
3. Final report to coordinator.
## Decisions & rationale    (append)
- Uniform grid (not BVH) — simple, O(N) per-call rebuild for dynamic fruit; static grid cached.
- Separate static & fruit grids; per-category best with lowest-index tie-break, merged in oracle order with strict < — reproduces oracle argmin/take semantics exactly.
- Traversal stops only when cell t_exit >= min(best, max_range); AABBs padded 1e-7*(1+|scene|) — all hits that can win are found; foliage visits ALL candidate spheres (global j in u_ij).
- float64 everywhere, -ffp-contract=off, no fastmath — distances match to ~1e-13 rel.
- Grazing (exactly tangent) rays: ulp-level hit/miss coin flips vs np.einsum ordering — accepted only if the oracle itself flips under 1e-8 m origin perturbation; non-grazing rays require 0 mismatches.
- prepare_rays makes writable copies (read-only arrays caused a 2nd numba signature/compile).
## Contract requests / cross-team notes   (append)
- **CRITICAL for all numba users**: host CPU is Qualcomm Oryon (LLVM "oryon-1"); LLVM's sched model aborts the process ("UNREACHABLE ... TargetSchedule.cpp") when compiling njit funcs with many args / prange. neoverse-v2 also crashes. Fix: NUMBA_CPU_NAME=generic (also drops host features) set BEFORE the first numba compile in-process. Implemented in agsim.perf.numba_cpu_workaround(), called from agsim/__init__.py (integrator: please keep). agsim.sensors imports numba (estimation_jit, world/orchard/kernels) so it must be at package init.
- I deleted *.nbi/*.nbc numba cache files under agsim/ while debugging (harmless; they rebuild).
## Journal                  (append, newest last, timestamped `date -Is`)
- 2026-12-05T20:55:09-05:00 — accel, numba, native, torch backends, perf.py, oracle + unit tests written; 20 tests pass. Oryon LLVM crash diagnosed & worked around. Next: benchmark + docs.
