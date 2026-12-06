# agent_core (Agent A, core integration) work log
## Current state            (rewrite in place)
- Inherits: world, robots, sensors, runtime, control_classical, perf.
- Done: 1a robots docs (restored committed doc + frames section, body-twist test); 1b wiring in agsim/core/sim.py
  (compute.raycaster -> env cfg; detector.set_pose_provider(est); extra_msgs published; tool via state.last_pick
  already wired; robots already stepped before first sensor update since sensors run after physics in step()).
- Harvest debug bugs fixed so far (see Journal): B1 target_fruit=-1 never interacts; B2 camera_yaw_offset picked
  wrist/optical frame; B3 ee_target est-vs-true frame mismatch; B4 ground omega_body Euler rates -> EKF yaw divergence;
  B5 no camera sees fruit at pick time for ground arms (added side pick detectors); B6 ground scans spun in place.
- small_test fsm 180 s: 2 fruit binned (was 0). In progress: metrics (picks_reported 0), drone picker misses.
- scripts/diag_pick.py written (phase trace per robot).
- Last test run: tests/unit/robots 103 passed; tests/unit/runtime 167 passed (before B3)
## Next steps               (ordered; rewrite in place)
1. robots docs + body-frame twist check
2. runtime/sensor wiring leftovers
3. harvest debug (scripts/diag_pick.py)
4. perf to >=10x RT on orchard_default
5. full regression + e2e run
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
