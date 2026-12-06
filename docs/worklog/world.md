# world work log
## Current state            (rewrite in place)
- DONE: agsim/world/orchard/* , tests/unit/world/* (42 tests), docs/teams/world.md (design, sources, verification numbers, limitations, contract requests).
- Last test run: `python -m pytest -q tests/unit/world/` → 42 passed in 31 s @ 2026-12-05T22:12:54-05:00
## Next steps               (ordered; rewrite in place)
1. (optional) visual branch deflection in geometry; fruit-fruit contact during swing; per-cultivar bruise calibration.
2. Respond to contract-request answers from runtime/robots/perf.
## Decisions & rationale    (append)
- Env accepts env-section cfg or full scenario cfg; raycaster from cfg.raycaster or compute.raycaster else numpy — runtime passes only env section probably.
- reset(seed) uses RNGHub(seed).get("world") (gen), "world_wind", "world_pick" streams — determinism independent of other consumers.
- foliage_density only scales Beer-Lambert extinction (not primitive count) — keeps geometry identical, occlusion exactly monotone.
- Stem axis for detachment = hanging direction at grasp time; criterion linear interaction Fa/F + Fb/(bend F) + T/(twist_arm F) >= 1.
- Visibility: numpy backend gets culled sub-geometry; accelerated backends get full geometry (they cache grids keyed by geom id+version).
- Geometry static (branch deflection not reflected in capsules); branch_displacement() offered for GUI.
## Contract requests / cross-team notes   (append)
- robots/control: call interact every tick while holding; detach ok=False+status 'grasped' = insufficient force (branch deflecting).
- perf: optional sphere-index offset in cast_rays to make culled foliage sampling identical.
- Runtime: please pass compute.raycaster into env cfg (key 'raycaster') or pass full cfg.
## Journal                  (append, newest last, timestamped `date -Is`)
- 2026-12-05T20:54:50-05:00 — modules written, smoke-tested; wind eval sped up 650->~30 us via fixed-point phase precompute; fixed fruit interpenetration in generator.
- 2026-12-05T22:08:07-05:00 — pendulum switched to Stormer-Verlet (energy fluct 5e-4 at 0.6 rad); fruit overlap rejection via 0.1 m hash; wall gets 2 twigs/branch + both faces; visibility culling for numpy only (u_ij depends on sphere index -> culled realisation differs, statistically equal; exact with foliage off). All world unit tests pass.
- 2026-12-05T22:12:54-05:00 — knock_coeff recalibrated to 0.08 (0.10 knocked/detach at F*, 0.42 at 3F*); generation fruit placement sped up; docs/teams/world.md written. Scope complete.
