# agent_core (Agent A, core integration) work log
## Current state            (rewrite in place)
- Inherits: world, robots, sensors, runtime, control_classical, perf. Tasks 1-4 done; final report sent.
- Harvest: ground arm robots harvest steadily (small_test fsm 6.6 +- 3.4 fruit / 300 s, success 0.41, 5 seeds); drone
  picker 0 picks (open); mpc brain 0 (open: MPPI base tracker can not reach stand-off). Belief precision 0.2 -> 0.7-0.8.
- Perf: orchard_default 1.03x -> 1.22x RT (10x not reached; see docs/teams/runtime.md 6b); small_test 6.3x.
- Tests (2026-12-06 final): world 42, robots 108, sensors 67, runtime 171, control_classical 102, perf 10,
  verification 10 = 510 passed.
## Next steps               (ordered; rewrite in place)
1. drone picker: grasp accuracy under float RTK / wrist servo (0 picks); picker_drone_1 30 failed tasks on default.
2. mpc: MPPI base tracker final approach (dithers ~0.3 m short; watchdog accepts but stand-off pose bad).
3. perf: skill-dependent sensor rates, numba visibility + detector batch, per-message KD-tree in belief.
## Decisions & rationale    (append)
## Contract requests / cross-team notes   (append)
## Journal                  (append, newest last, timestamped)
- 2026-12-06T03:02:34-05:00 — started; read README, STATUS, team logs.
- 2026-12-06T03:15:01-05:00 — 1a/1b done. Harvest debug: B1-B6 fixed (urdf_robot._fruit_at fallback; skills.camera_yaw_offset;
  sim._cmd_est_to_true; ground._body_rate; sensors.factory detector_left/right; scan no-spin). First fruit binned.
- 2026-12-06T03:23:43-05:00 — more harvest bugs fixed: B7 pick_visible events only at skill end (now drained per pick, executive);
  B8 failed grasp re-rolled every tick (robot: closed-on-nothing until 'open'); B9 drone grasp at 1 m/s (slow servo, no yaw near fruit,
  grasp_max_speed); B10 drone yaw limit cycle (kernel yaw set-point anti-windup 0.5->0.1 rad; goto holds position while yawing);
  B11 drone route detour for 0.45 m aisle moves (nav._aisle_move_clear); B12 pick_visible picked unconfirmed FP tracks;
  B13 side cams too low / in_view z-axis. small_test 180 s: 4 harvested, success 0.67 (ground only). Next: drone picker.
- 2026-12-06T04:10-05:00 — B14 drone wind offset (PI servo); B15 drone IMU showed hover during collision stop -> EKF
  drift + GNSS rejections (drone.py reports the stop impulse); B16 drone goto never gave up when wedged on V-trellis wires
  (stall -> egress to aisle centre -> 'blocked'; scan skips blocked viewpoints); B17 drone egress/descend points from
  push_out() left the aisle (nav._aisle_point). Drone picker: body stand-off + arm reach (skills._drone_arm_cmd),
  wrist detector. Collision gate allows sliding (pen not increasing). All suites green.
- 2026-12-06T05:00-05:00 — Agent B findings. B18 belief FPs/duplicates: confirmed foliage FPs (score ~0.5) and
  duplicate tracks 4-7 cm apart (occlusion depth bias). Added BeliefManager confirm_score (0.65) + merge_dist (0.05 m)
  in configs/scenarios/orchard_default.yaml. small_test 60 s: confirmed FPs 241->1, dups 66->18, precision 0.20->0.89.
  (Note: an earlier probe mask st>=1 counted REJECTED tracks; fixed.) Perf profile 10 s default: detector 6.7 s
  (visibility rays 3.3), belief ingest 4.3, collision gate 2.6, lidar 1.4 (of 19.8 s under cProfile; 1.03x RT plain).
- 2026-12-06T05:40-05:00 — Root cause of B's belief duplicates = drone pose error (picker p90 1.0 m, scout 0.37 m):
  B19 baro fused as absolute altitude (0.5 m GM bias) -> z followed baro bias under float RTK; now Schmidt baro-bias
  estimate learned only while an accepted GNSS fix pins z (estimation._on_baro). B15b BMI088 preset +-6 g clipped
  collision stops (now +-24 g as PX4 configures). B20 float/DGPS GNSS errors are GM-correlated (tau 60 s) but fused as
  white -> P 8 cm vs 0.3 m true; R *= gnss_corr_scale (25) for non-fixed; detector propagates EKF pose cov into
  position_cov (sim passes cov_fn); belief max_new_sigma 0.15 (badly localised dets update, never seed).
  Tried adaptive association radius: worse (shared frame bias), reverted. small_test 200 s: precision 0.26->0.82,
  recall 0.94, dups 639->50. Also: scan new_fruit counts this tree's confirmed tracks only; pick navigation failures
  report goto reason (blocked/timeout) instead of 'unreachable'; 'missing' needs 2 s without sighting too.
  Tests: ekf_harness matches estimator to white GNSS / zero baro bias; new regression tests (belief x3, baro).
- 2026-12-06T06:20-05:00 — Perf: collision idle-skip + broadphase; belief batched updates + 1 Hz KD-tree merge;
  detector vectorised _make_batch + still-camera visibility cache; compute.raycaster wired to sensors.
  orchard_default 1.03x -> 1.22x RT (10x NOT reached; table + next levers in docs/teams/runtime.md 6b). small_test 6.3x.
- 2026-12-06T08:50-05:00 — ground goto near-goal stall watchdog (mpc dithered forever); MPPI ee speed scaled near fruit.
  bt/hybrid harvest (2 in 240 s), mpc 0. Full regression 510 passed. agsim-run default 300 s: 7 harvested (0.9x RT while
  sharing CPU with compare_brains). compare_brains 300 s x 5 seeds -> docs/results/brains_comparison.md. Final report sent.
