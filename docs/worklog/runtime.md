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
- Tests done: test_runtime_{allocators,comm,belief,sim}.py
- In progress: test_runtime_{coordinator,recorder,cli,integration}.py
- Last test run: `pytest -q tests/unit/runtime/` -> 147 passed (7.5 s)
## Next steps               (ordered; rewrite in place)
1. Tests: allocators (oracle), belief (RMSE, dupes, P/R), comm, sim (determinism, conservation, RateTimer, snapshot, hot-swap), recorder round-trip, coordinator, cli/sweep, integration small_test (skip if modules missing)
2. Exercise agsim-run / agsim-sweep / report on fakes
3. docs/teams/runtime.md ; perf check on default scenario when world/robots exist
## Decisions & rationale    (append)
- reset() rebuilds robots/sensors/brains/coordinator from RNGHub(seed) — guarantees bit-identical reruns.
- Estimator: sensors.build_estimator_for(robot, sensors, cfg) when available; ground truth if estimation.type=truth, module missing, or robot has no IMU/odom/GNSS (flagged sim.info['estimator_fallback']).
- Robot keeps self-attached sensors if fleet entry has no 'sensors' key (for fakes).
- Task.fruit_ids hold BELIEF ids. Harvest tasks per (tree, side, height band) by default.
- fruit_lost -> belief PICKED + lost flag (no new status value to keep GUI LUTs valid).
- Test modules have no __init__.py (repo convention) -> unique names test_runtime_*.py, fakes = runtime_fakes.py.
## Contract requests / cross-team notes   (append)
- ROS: RosBus.robot_dicts reads est.pose; sensors Estimator exposes pose_est -> falls back to true pose. sim exposes sim.task_queues and honours bus.estopped(rid).
## Journal                  (append, newest last, timestamped)
- 2026-12-05T20:55:09-05:00 — rate-limit interruption recovered; all files above written; worklog created.
- 2026-12-05T22:02:30-05:00 — fixed belief bug (new track penalised by miss model in its own frame); allocator/comm/belief/sim tests pass. Integrator owns git: no git writes.
