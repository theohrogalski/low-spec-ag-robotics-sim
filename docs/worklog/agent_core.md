# agent_core (Agent A, core integration) work log
## Current state            (rewrite in place)
- Inherits: world, robots, sensors, runtime, control_classical, perf.
- Done: 1a robots docs + body-twist test; 1b wiring (agsim/core/sim.py). Harvest debug B1-B17 (see Journal).
- small_test fsm 240 s: ground small_4w_arm harvests steadily (6-8 fruit, cycle ~14-18 s/fruit, success 0.5-0.75,
  failure modes missed/knocked_off/dropped). Drone picker: navigates/escapes/aims now but 0 picks (open issue:
  wrist view lost during approach -> 'missing'; earlier grasp misses at err ~40 mm, v ~0.3 m/s).
- Regression tests added: robots (IMU collision, yaw loop, body-frame twist, omega_body, target -1, one-attempt grasp),
  runtime (_cmd_est_to_true), sensors (pick detectors), control_classical/test_harvest_regressions.py.
- Last test run (all green): world 42, robots 108, sensors 66, runtime 168, control_classical 102, perf 10, verification 10.
## Next steps               (ordered; rewrite in place)
1. perf to >=10x RT on orchard_default (profile first)
2. bt/mpc/hybrid harvest check
3. full regression + e2e agsim-run 300 s; team docs current state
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
