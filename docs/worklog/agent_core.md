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
