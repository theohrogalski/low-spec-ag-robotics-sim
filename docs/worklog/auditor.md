# auditor (black-box verification) work log
## Goal
Independent black-box / oracle verification of AgSim from the public spec only
(ARCHITECTURE.md, docs/teams/*.md, docstrings, base classes, scenario YAMLs, CLIs).
Tests go in tests/verification/test_bb_<area>.py. Failing genuine discrepancies are
kept as xfail(strict=True, reason="AUDIT-n: ...") and logged below. Never fix implementation.
No git writes (integrator commits).

## Current state            (rewrite in place)
- DONE. 204 new tests in 10 files tests/verification/test_bb_*.py: sim_invariants 24, physics 22,
  sensors 11, coordination 87, registry_config 25, cli 8, world 12, rates 3, robots 8, spawn 4.
  201 pass, 3 strict xfail (AUDIT-1..3).
- Last runs: `python -m pytest -q tests -p no:cacheprovider` -> 1172 passed, 3 xfailed in 184 s
  (971 before + 201). `python -m pytest -q tests/verification -p no:cacheprovider` -> ~1 min wall
  (64 s wall measured: 211 passed, 3 xfailed incl. the pre-existing raycast oracle).
## Next steps               (ordered; rewrite in place)
1. Owners fix AUDIT-1..3; strict xfail will then turn XPASS -> remove the xfail marker.
2. Possible extra coverage not done: charging rate (cannot set SOC black-box; needs a public
   way to set initial SOC), comm-model drop statistics, decentralized coordinator, EKF NEES on
   other scenarios.
## Decisions & rationale    (append)
- Detector/IMU/GNSS/depth tested standalone with an auditor-written FlatEnv / VisEnv (duck-typed env)
  so inputs (visibility, geometry) are exactly controlled.
- Bin release "gentle" interpreted as release at the fill surface (drop 0) — the spec measures drop
  height to the fill surface, so a release at the top of an empty bin is a 0.57 m drop.
- Sim invariants use seed 2 / 90 s so that harvests actually happen (probed once: 6 binned in 120 s).
## Open findings (AUDIT-n)
- AUDIT-1 (medium, runtime/core sim): `sim.reset(seed=S)` after a run does NOT reproduce a fresh
  run with seed S. Spec: docs/teams/runtime.md §1 Determinism ("reset() reproduces the run") and
  agsim/core/sim.py module docstring ("bit-for-bit reproducible from (config, seed)").
  Expected identical metrics/poses; observed: first divergence at step 426 (t=4.26 s) on
  harvester_0 (pose+battery), after 15 s belief_confirmed 102 vs 77, collisions 1 vs 6.
  fresh Simulation + reset(seed) DOES match a fresh run -> state carried across reset in some
  per-robot component (robot/brain/skill/sensor cache). Repro:
  `python -m pytest -q tests/verification/test_bb_sim_invariants.py -k reset -p no:cacheprovider --runxfail`
- AUDIT-2 (low, integrator/perf registry): ARCHITECTURE.md "Plugin registry" lists category
  `raycaster` (provider agsim.sensors.raycast) but `available("raycaster") == []`; backends are only
  reachable via `agsim.sensors.raycast.get_raycaster(name)`, so `build("raycaster", ...)` cannot work.
  Repro: `python -c "from agsim.core.registry import available; print(available('raycaster'))"`.
- AUDIT-3 (medium-high, sensors EKF / runtime estimator wiring): in the real small_test sim the
  estimator's position covariance (Observation.pose_cov[:3,:3]) is overconfident. Spec:
  docs/teams/sensors.md EKF NEES claims (consistent, MC-avg NEES in band) and control/base.py
  (pose_cov from onboard estimator). Expected time-avg position NEES ~3 (allowing <6 for time
  correlation); observed (seed 2, t>10 s, every brain tick): scout 4.8, picker_drone 8.5 (x err rms
  0.15 m vs sigma 0.09), harvester 14.8 (p95 35 vs chi2_3 p95 7.8). Brains/belief that gate on
  pose_cov will over-trust the pose. Repro:
  `python -m pytest -q tests/verification/test_bb_sim_invariants.py -k estimator --runxfail -p no:cacheprovider`
## Journal                  (append, newest last)
- 2026-12-06 — started; baseline per STATUS: full suite 971 passed.
- 2026-12-06 — test_bb_sim_invariants.py written (small_test seed 2, 90 s, per-step checks + events.jsonl + determinism). AUDIT-1 found.
- 2026-12-06 — test_bb_physics.py written (pendulum, rigid peduncle, F*(a) formula + interact sweep 0.95/1.05, push, twist, fruit free fall, ackermann radius, skid straight/circle, hover thrust/power, drone free fall w/ drag ODE). All pass.
- 2026-12-06 — sensors/coordination/registry/cli files written, all pass except AUDIT-2 xfail.
- 2026-12-06 — test_bb_world.py (12), test_bb_rates.py (3), test_bb_robots.py (8) added, all pass. sim invariants extended (metric defs, SOC==energy, EKF NEES -> AUDIT-3 xfail).
- note: release at the TOP of an empty bin = 0.57 m drop -> DAMAGED (bruise 0.88); consistent with spec (drop measured to fill surface) — not an audit finding, but drones releasing above an empty bin will damage fruit.
- 2026-12-06 — test_bb_spawn.py (4) added. Full suite 1172 passed + 3 xfailed. Work complete.
