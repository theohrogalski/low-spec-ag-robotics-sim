# runtime work log
## Current state            (rewrite in place)
- 2026-12-06 (agent_core): sim passes compute.raycaster to env + sensors, pose provider + cov to detectors, extra_msgs published, ee_target/pull_dir mapped est->true (_cmd_est_to_true). Belief: confirm_score, merge_dist (1 Hz KD-tree in maintain), max_new_sigma, batched updates. tests/unit/runtime 171 passed. Perf table in docs/teams/runtime.md 6b.
- ALL deliverables done: sim.py, coordination (comm/belief/allocators/coordinator), data (recorder/loader/dataset), experiments (cli/sweep/report), 6 scenario variants, docs/teams/runtime.md.
- Last test run: `pytest -q tests/unit/runtime/` -> 167 passed (~16 s) @ 2026-12-05T22:12:02-05:00
- Real stack: small_test integration + determinism pass; all scenario yamls build & step (drones_only, ground_only, llm_fleet (llm allocator), vla_demo, fruiting_wall_vs_vtrellis).
- Perf: orchard_default 0.8x RT (sensors 11.7 ms/step, physics 1.5, runtime ~0.5). Belief ingest 1.1 ms/msg (batched).
## Next steps               (ordered; rewrite in place)
1. (optional) q_pos for swaying fruit; track merging; batch _update_track
2. Re-run small_test once control-classical/robots fix picking; check harvest metrics non-zero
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
- obs.sensors['tool'] <- robot.state.last_pick / robot.last_pick[_outcome] (control-classical request).
- Estimator feed binding resolved once (_binder) — inspect.signature per msg cost 14% of runtime.
## Contract requests / cross-team notes   (append)
- sensors: fruit_detector position_cov ~3x optimistic (mahal^2 mean 10.6 vs 3), mostly lateral axis.
- control-classical: small_test 180 s -> 0 harvested; scan_tree ~40 s/tree side; pick_visible never succeeds.
- ROS: RosBus.robot_dicts reads est.pose; sensors Estimator exposes pose_est -> falls back to true pose. sim exposes sim.task_queues and honours bus.estopped(rid).
## Journal                  (append, newest last, timestamped)
- 2026-12-05T20:55:09-05:00 — rate-limit interruption recovered; all files above written; worklog created.
- 2026-12-05T22:02:30-05:00 — fixed belief bug (new track penalised by miss model in its own frame); allocator/comm/belief/sim tests pass. Integrator owns git: no git writes.
- 2026-12-05T22:06:21-05:00 — coordinator/recorder/cli/sweep/integration tests pass; belief calibrated on real detector.
- 2026-12-05T22:12:02-05:00 — perf fixes (estimator binder, batched belief gating 3.7->1.1 ms/msg), last_pick wiring, docs/teams/runtime.md written, scenario smoke OK. Final report sent.
