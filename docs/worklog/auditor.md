# auditor (black-box verification) work log
## Goal
Independent black-box / oracle verification of AgSim from the public spec only
(ARCHITECTURE.md, docs/teams/*.md, docstrings, base classes, scenario YAMLs, CLIs).
Tests go in tests/verification/test_bb_<area>.py. Failing genuine discrepancies are
kept as xfail(strict=True, reason="AUDIT-n: ...") and logged below. Never fix implementation.
No git writes (integrator commits).

## Current state            (rewrite in place)
- Done: read specs (ARCHITECTURE, world/runtime/robots/sensors team docs, base classes).
- In progress: writing test files.
- test_bb_sim_invariants.py: 21 passed 1 xfail (AUDIT-1), ~27 s. test_bb_physics.py: 22 passed, ~2 s.
## Next steps               (ordered; rewrite in place)
1. test_bb_sim_invariants.py (conservation, determinism, bounds, NaN, battery, observation hygiene)
2. test_bb_physics.py (pendulum, detach threshold, skid/ackermann, hover)
3. test_bb_sensors.py (GNSS NEES, depth sigma, IMU, detector recall)
4. test_bb_coordination.py (allocators vs brute force, belief)
5. test_bb_registry_config.py, test_bb_cli.py
## Decisions & rationale    (append)
## Open findings (AUDIT-n)
- AUDIT-1 (medium, runtime/core sim): `sim.reset(seed=S)` after a run does NOT reproduce a fresh
  run with seed S. Spec: docs/teams/runtime.md §1 Determinism ("reset() reproduces the run") and
  agsim/core/sim.py module docstring ("bit-for-bit reproducible from (config, seed)").
  Expected identical metrics/poses; observed: first divergence at step 426 (t=4.26 s) on
  harvester_0 (pose+battery), after 15 s belief_confirmed 102 vs 77, collisions 1 vs 6.
  fresh Simulation + reset(seed) DOES match a fresh run -> state carried across reset in some
  per-robot component (robot/brain/skill/sensor cache). Repro:
  `python -m pytest -q tests/verification/test_bb_sim_invariants.py -k reset -p no:cacheprovider --runxfail`
## Journal                  (append, newest last)
- 2026-12-06 — started; baseline per STATUS: full suite 971 passed.
- 2026-12-06 — test_bb_sim_invariants.py written (small_test seed 2, 90 s, per-step checks + events.jsonl + determinism). AUDIT-1 found.
- 2026-12-06 — test_bb_physics.py written (pendulum, rigid peduncle, F*(a) formula + interact sweep 0.95/1.05, push, twist, fruit free fall, ackermann radius, skid straight/circle, hover thrust/power, drone free fall w/ drag ODE). All pass.
