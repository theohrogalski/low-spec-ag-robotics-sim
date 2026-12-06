# runtime work log
## Current state            (rewrite in place)
- Done (on disk, import OK):
  - agsim/coordination/comm.py (CommModel range/latency/drop, adjacency, components)
  - agsim/coordination/belief.py (BeliefManager: gating, Hungarian/NN association, static KF, evidence/miss model, candidate timeout, BrainEvent lifecycle, read-only view(), detection_metrics)
  - agsim/coordination/allocators.py (greedy, hungarian, auction=CBBA-lite) ; coordinator.py (market, decentralized) ; __init__.py
  - agsim/core/sim.py (Simulation, RateTimer, TruthEstimator, _EstimatorAdapter, spawn, metrics, snapshot, set_brain/set_allocator, cfg 'plugins' key)
  - agsim/data/{dataset,recorder,loader,__init__}.py ; agsim/experiments/{cli,sweep,report}.py (not yet exercised)
  - configs/scenarios/{small_test,drones_only,ground_only,llm_fleet,vla_demo,fruiting_wall_vs_vtrellis}.yaml
  - tests/unit/runtime/runtime_fakes.py (fake env/robots/camera/brain + fake_cfg())
- Manual check: fake 3-robot sim 150 s -> 60 harvested, conservation OK, 0 belief duplicates, precision/recall 1.0.
- Tests: tests/unit/runtime/test_runtime_{allocators,comm,belief,sim,coordinator,recorder,integration}.py
- Last test run: `pytest -q tests/unit/runtime/` -> 166 passed (18.8 s) @ 2026-12-05T22:06:21-05:00
- Real stack (world/robots/sensors/fsm) present: small_test end-to-end runs 6.6x RT; integration+determinism tests pass.
## Next steps               (ordered; rewrite in place)
1. Perf check orchard_default; docs/teams/runtime.md
2. Optional: q_pos for swaying fruit (duplicates grow over time), track merging
## Decisions & rationale    (append)
- reset() rebuilds robots/sensors/brains/coordinator from RNGHub(seed) — guarantees bit-identical reruns.
- Estimator: sensors.build_estimator_for(robot, sensors, cfg) when available; ground truth if estimation.type=truth, module missing, or robot has no IMU/odom/GNSS (flagged sim.info['estimator_fallback']).
- Robot keeps self-attached sensors if fleet entry has no 'sensors' key (for fakes).
- Task.fruit_ids hold BELIEF ids. Harvest tasks per (tree, side, height band) by default.
- fruit_lost -> belief PICKED + lost flag (no new status value to keep GUI LUTs valid).
- Test modules have no __init__.py (repo convention) -> unique names test_runtime_*.py, fakes = runtime_fakes.py.
- Belief defaults now min_obs 3, cov_scale 2, min_sigma 0.02 — tuned offline on recorded real detections (P 0.58->0.82, dup 90->20).
- pick_failed + task_failed for one fruit count as ONE attempt.
- agsim-run --out implies recording.
## Contract requests / cross-team notes   (append)
- sensors: fruit_detector position_cov ~3x optimistic (mahal^2 mean 10.6 vs 3), mostly lateral axis.
- control-classical: small_test 180 s -> 0 harvested; scan_tree ~40 s/tree side; pick_visible never succeeds.
- ROS: RosBus.robot_dicts reads est.pose; sensors Estimator exposes pose_est -> falls back to true pose. sim exposes sim.task_queues and honours bus.estopped(rid).
## Journal                  (append, newest last, timestamped)
- 2026-12-05T20:55:09-05:00 — rate-limit interruption recovered; all files above written; worklog created.
- 2026-12-05T22:02:30-05:00 — fixed belief bug (new track penalised by miss model in its own frame); allocator/comm/belief/sim tests pass. Integrator owns git: no git writes.
- 2026-12-05T22:06:21-05:00 — coordinator/recorder/cli/sweep/integration tests pass; belief calibrated on real detector.
