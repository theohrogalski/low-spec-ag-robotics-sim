# Perf team — fast ray casting, acceleration, profiling

## Scope / files
| File | What |
|---|---|
| `agsim/sensors/raycast/accel.py` | uniform-grid (CSR) acceleration, static-scene cache, oracle-identical ray prep |
| `agsim/sensors/raycast/numba_backend.py` | `numba` backend (prange over rays, cache=True) |
| `agsim/sensors/raycast/native_backend.py` | `native` backend (ctypes → C++ lib) |
| `agsim/native/raycast.cpp`, `build.py`, `CMakeLists.txt` | C++17/OpenMP kernel, plain C ABI `agsim_cast_rays`, auto-build |
| `agsim/gpu/raycast_torch.py` | `torch` backend, tiled brute force; GPU-optional section |
| `agsim/perf.py` | `Profiler`/`PROFILER`/`profile()`, `set_threads`/`get_threads`, `numba_cpu_workaround` |
| `scripts/bench_raycast.py` | rays/s benchmark |
| `tests/verification/test_raycast_oracle.py`, `tests/unit/perf/` | oracle verification + unit tests |

All three backends are drop-in `cast_rays` replacements:
`get_raycaster("numba"|"native"|"torch")(geom, origins, dirs, max_range, u, fruit_pos, fruit_radius, ground_z)`
→ `(dist float64 (R,), kind int8 (R,), index int32 (R,))`; same semantics as the numpy oracle
(`agsim/sensors/raycast/__init__.py`). Unavailable backends fall back to numpy.

## Design
* **Acceleration**: uniform grid, ~2 cells per primitive (`accel.CELLS_PER_ITEM`; flat scenes get 1 cell
  on the thin axis; ≤ 2M cells). Static spheres+capsules+boxes share one grid (item id encodes type),
  cached keyed by `(id(geom), geom.version, shapes)` — **bump `geom.version` when geometry changes in place**.
  Fruit spheres (dynamic) get their own grid rebuilt every call with an O(N) counting sort
  (~0.7 ms for 10k fruit).
* **Traversal**: 3D-DDA (Amanatides–Woo) in ray order. Each category keeps its own best t (ties → lowest
  index = oracle `argmin`); categories merged in oracle order ground < foliage < branch < box < fruit
  with strict `<`; then `best > max_range` → miss. Stop once a cell's exit t ≥ min(best, max_range);
  primitive AABBs are padded by 1e-7·(1+|scene|) so every hit that can still win is in a visited cell.
* **Foliage**: every candidate sphere along the ray is evaluated (never stop at the first entered); u_ij uses
  the **global** sphere index j; minimum sampled t over all blocked spheres — identical to the oracle.
* **Precision**: float64 throughout, same operation order as the oracle; C++ built with
  `-ffp-contract=off`, no fast-math; numba without fastmath. `frac(x)` computed as `x - floor(x)`
  (bit-identical to `np.mod(x, 1)` for x ≥ 0).
* **torch**: tiled (1024 rays × 4096 prims) brute force, float64. GPU only when `agsim.gpu.gpu_enabled()`;
  `AGSIM_TORCH_RAY_FP32=1` (or MPS) → float32 on GPU (~1e-5 rel, kinds may differ at near-ties).
  On CPU it is no faster than the oracle — use numba/native on CPU.
* **Threads**: `agsim.perf.set_threads(n)` sets numba, torch (if imported) and native OpenMP
  (`native_backend.set_num_threads` overrides). numba uses dynamic chunks of 256 rays.

## Build (native)
Automatic on first `get_raycaster("native")` (rebuilds when `raycast.cpp` is newer). Manual:
`python -m agsim.native.build --force` (g++ -O3 -march=native -fopenmp -ffp-contract=off) or
`cmake -S agsim/native -B agsim/native/build && cmake --build agsim/native/build`. Output
`agsim/native/build/libagsim_raycast.so`. No compiler → `NativeBuildError` (ImportError) + warning,
`get_raycaster` falls back to numpy.

## Verification
`python -m pytest -s tests/verification/test_raycast_oracle.py tests/unit/perf` → 20 passed (~3 s warm,
~15–20 s with cold numba cache). Randomised scenes (24 seeds + a dense 300/400/8/1500 scene): spheres
incl. density 0 and 1, capsules incl. degenerate p0==p1, boxes, fruit, duplicated primitives (index ties);
rays: random, starting inside spheres/fruit/capsules/boxes, aimed at centres, exactly tangent (grazing),
axis-aligned, components ±1e-13 / 1e-300 / 0, zero vectors; max_range scalar/inf/per-ray, u None/given,
random ground_z. Last results:

| backend | rays | non-grazing mismatches | grazing-ray mismatches (all explained ties) | unexplained | max rel. dist error (matching rays) |
|---|---|---|---|---|---|
| numba | 13,128 (+2,102 dense) | **0** | 117 / 2,800 (+25 / 450 dense) | 0 | 2.4e-8 (tangent rays); ~1e-13 otherwise |
| native | 13,128 (+2,102 dense) | **0** | 117 / 2,800 (+25 / 450 dense) | 0 | same |
| torch (CPU) | 6,584 | **0** | 52 / 1,400 | 0 | same |

Grazing ties: on an exactly tangent ray the discriminant is ~1e-16 and its sign is decided by ulp-level
summation order (np.einsum on ARM vs. our sequential sums); the test accepts such a mismatch only if
the oracle itself flips to the backend's answer under a 1e-8 m origin perturbation. Additional property
test: through-centre rays of a density-p sphere are blocked with frequency p (5σ), hit depth inside the chord.

## Benchmark (`python scripts/bench_raycast.py --threads 1 2 4`)
Orchard-like scene: 6×16 trees, 2,000 foliage spheres, 3,000 capsules, 4 boxes, 10,000 fruit; rays 50 %
LiDAR (16×360, 30 m) from lanes, 50 % camera rays into the canopy (8 m). ARM64 (Snapdragon X / Oryon)
WSL2, shared machine (other teams' tests running → ±30 % noise). numpy and torch timed on 2,000 rays.

| backend | threads | rays | time / call (ms) | rays/s | speed-up vs ref | matches ref |
|---|---|---|---|---|---|---|
| numpy (reference) | 1* | 2,000 | 1619.9 | 1,235 | 1x | - |
| torch (CPU, brute force) | 1 | 2,000 | 1664.7 | 1,201 | 1x | yes |
| torch (CPU, brute force) | 2 | 2,000 | 950.9 | 2,103 | 2x | yes |
| torch (CPU, brute force) | 4 | 2,000 | 578.3 | 3,459 | 3x | yes |
| numba | 1 | 10,000 | 7.1 | 1,403,716 | 1137x | yes |
| numba | 2 | 10,000 | 4.9 | 2,048,169 | 1659x | yes |
| numba | 4 | 10,000 | 6.3 | 1,595,667 | 1292x | yes |
| numba | 1 | 100,000 | 64.9 | 1,539,662 | 1247x | yes |
| numba | 2 | 100,000 | 60.2 | 1,662,163 | 1346x | yes |
| numba | 4 | 100,000 | 27.0 | 3,699,203 | 2996x | yes |
| native | 1 | 10,000 | 5.8 | 1,709,954 | 1385x | yes |
| native | 2 | 10,000 | 3.6 | 2,774,518 | 2247x | yes |
| native | 4 | 10,000 | 2.3 | 4,337,059 | 3513x | yes |
| native | 1 | 100,000 | 54.7 | 1,829,471 | 1482x | yes |
| native | 2 | 100,000 | 29.2 | 3,423,502 | 2773x | yes |
| native | 4 | 100,000 | 15.0 | 6,655,791 | 5391x | yes |
# numba: per-call overhead (10k-fruit grid rebuild etc.) 0.77 ms
# native: per-call overhead (10k-fruit grid rebuild etc.) 0.70 ms
# * numpy reference uses numpy's own threading (single-threaded elementwise).

Target ≥ 50× reference: met by >1000× on one thread (numba ≈ 1.4–1.5 M rays/s/thread, native ≈ 1.7–1.8 M).

## Profiler / helpers (`agsim.perf`)
```python
from agsim.perf import PROFILER, profile, set_threads
with profile("lidar"): ...            # or PROFILER.section("lidar")
PROFILER.stats()  # {"lidar": {"ms": rolling mean, "max", "last", "n"}}
PROFILER.summary()  # "lidar:1.20ms  physics:0.80ms"
set_threads(4)
```

## Known limitations / caveats
* **Oryon LLVM crash (affects every numba user)**: LLVM's scheduling model for this CPU (`oryon-1`) aborts
  the process ("UNREACHABLE … TargetSchedule.cpp") when numba compiles functions with many arguments or
  prange kernels; `neoverse-v2` crashed too. `agsim.perf.numba_cpu_workaround()` sets
  `NUMBA_CPU_NAME=generic` (plain ARMv8-A+NEON) and must run before the first numba compile; it is called
  from `agsim/__init__.py`. Scripts that import numba before agsim must export `NUMBA_CPU_NAME=generic`.
* Static grid cache relies on `geom.version` being bumped on in-place edits (also keyed by array shapes).
* Huge primitives (e.g. a scene-sized box) are registered in many cells — fine but memory grows.
* torch backend is brute force (O(R·N)); intended for GPU.
* Once, a pytest run of these tests hung (~1 h at 100 % CPU) right after editing numba_backend.py while
  other processes were compiling numba code concurrently; not reproducible (5 later runs 1.4–2.3 s).
  Suspect numba cache/compile contention; run with `timeout` in CI.
