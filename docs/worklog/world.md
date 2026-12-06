# world work log
## Current state            (rewrite in place)
- Done (agsim/world/orchard/): crops.py (apple/peach/pear/citrus presets), kernels.py (numba: wind, exact damped branch oscillator, Lie-group spherical pendulum fruit step, segment-capsule distance; uses agsim.perf.numba_cpu_workaround for Oryon LLVM crash), wind.py (WindField + FixedPointWind fast evaluator, Terrain), generator.py (standard / v_trellis / fruiting_wall / mixed trees, fruit + clusters w/ overlap rejection, lanes/bins/stations, branch_nodes), spatial.py (GridHash), visibility.py (per-tree culled raycast visibility), env.py (OrchardEnv registered "orchard": step, interact approach/grasp/detach/release(+hold), fruit_visibility, fruits_near, events), __init__.py.
- Smoke: default scenario 9748 fruits, 5484 capsules, 3741 spheres, 3069 branch nodes; gen ~1.6 s; env.step ~220 us idle.
- In progress: tuning leaf_extinction (default 2.4 in env.py) so visibility ordering standard < v_trellis < fruiting_wall and standard 1-side 20-40%+ hidden. Script: /tmp/claude-1000/s/702463532413/scratchpad/vis.py <fd> <lk>.
- Last test run: none yet (no tests written).
## Next steps               (ordered; rewrite in place)
1. Finish visibility tuning (after fruit-overlap rejection fix).
2. Write tests/unit/world/: test_generation (determinism, counts, geometry sanity), test_dynamics (pendulum period vs 2pi sqrt(L/g), zero-damping energy, sleep/wake), test_pick (threshold sweep vs detach_threshold_force, blocked, slip, knock-off, release/bin/damage, count conservation), test_visibility (ordering, monotone in foliage_density), test_perf (step time benchmark).
3. docs/teams/world.md: design, models, sources, params, verification numbers, limitations, contract requests.
## Decisions & rationale    (append)
- Env accepts env-section cfg or full scenario cfg; raycaster from cfg.raycaster or compute.raycaster else numpy — runtime passes only env section probably.
- reset(seed) uses RNGHub(seed).get("world") (gen), "world_wind", "world_pick" streams — determinism independent of other consumers.
- foliage_density only scales Beer-Lambert extinction (not primitive count) — keeps geometry identical, occlusion exactly monotone.
- Stem axis for detachment = hanging direction at grasp time; criterion linear interaction Fa/F + Fb/(bend F) + T/(twist_arm F) >= 1.
- Visibility: numpy backend gets culled sub-geometry; accelerated backends get full geometry (they cache grids keyed by geom id+version).
- Geometry static (branch deflection not reflected in capsules); branch_displacement() offered for GUI.
## Contract requests / cross-team notes   (append)
- Runtime: please pass compute.raycaster into env cfg (key 'raycaster') or pass full cfg.
## Journal                  (append, newest last, timestamped `date -Is`)
- 2026-12-05T20:54:50-05:00 — modules written, smoke-tested; wind eval sped up 650->~30 us via fixed-point phase precompute; fixed fruit interpenetration in generator.
