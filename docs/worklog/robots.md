# robots work log
## Current state            (rewrite in place)
- 2026-12-06 (agent_core): ground omega_body = true body rate (was Euler rates); drone IMU reports the collision-stop impulse; drone yaw set-point anti-windup 0.1 rad; target_fruit=-1 grasps the fruit at the tcp; failed grasp = one attempt; collision gate allows sliding, skips idle robots, broad phase vs fleet. tests/unit/robots 108 passed.
- Done:
  - agsim/robots/urdf_model.py — pure-python URDF parser (links/joints/inertials/visuals/collisions, <agsim> block), kinematic tree, fk(), mass_properties(), to_urdf() round trip, load_urdf() cache.
  - agsim/robots/urdf_gen.py — generator for the 6 URDFs (`python -m agsim.robots.urdf_gen`); agsim/robots/urdf/*.urdf generated, all pass `check_urdf`.
  - agsim/robots/manipulator.py — SerialArm (FK, positional Jacobian, DLS IK w/ restarts + joint limits, resolved-rate track(), track_joints()).
  - agsim/robots/collision.py — rigid-capsule grid hash + boxes (cached on env), fleet registry on env (_agsim_fleet), robot-robot cylinders.
  - agsim/robots/urdf_robot.py — URDFRobot base: spec, arms, tool/pick protocol -> env.interact, unload to bin/cart, battery, collision gate, visuals/link_transforms/sensor_pose.
  - agsim/robots/drone.py — Multirotor (drone_scout, drone_picker): cascaded vel->att(Lee SO3)->rate ctrl, motor lag, yaw-priority mixer, drag, wind, momentum-theory power, ground contact, gimbal.
  - agsim/robots/ground.py — SkidSteer (tank_arm, small_4w_arm, transport_cart), Ackermann (large_4w_platform), terrain following, IMU outputs.
  - agsim/robots/factory.py (make_robot), __init__.py imports all; tests/unit/robots/mockenv.py (MockEnv).
  - agsim/robots/base.py: added RobotState.last_tool_status (defaulted, additive).
  - agsim/robots/_kernels.py — numba (cache=True) kernels: quad_step (drone ctrl+dynamics), _allocate (yaw-priority mixer), chain_fk/chain_jacobian/arm_track (arms). SerialArm keeps *_ref numpy versions for verification.
  - Perf: 35-45 us/step per robot incl. arm tracking (8 robots ~0.33 ms/step).
  - tests/unit/robots/test_urdf.py, test_kinematics.py written.
  - tests/unit/robots/: test_urdf.py, test_kinematics.py, test_drone.py, test_ground.py, test_tool.py, test_perf.py (+ mockenv.py).
  - Fixed: URDF precision (10 sig. digits), drone yaw-state int dtype bug, ground roll sign, at_bin aligned to orchard env (bin pos = top centre, margin 0.3).
  - Collision shape: ground robots = chain of k=ceil(2.5 L/W) cylinders (platform no longer jammed in lanes); platform collision height 1.85 m (masts excluded).
  - control-classical requests (docs/teams/control_classical.md §5): state.last_pick dict + state.charging (RobotState, additive), charging at env.charging_stations(), arm_mounts now xyz+rpy, release semantics documented. Landed drones idle motors.
- In progress: docs/teams/robots.md; 60 s Simulation smoke run.
- Last test run: `python -m pytest -q tests/unit/robots -p no:cacheprovider` -> 99 passed in ~4-9 s @ 2026-12-05T22:12
## Next steps               (ordered; rewrite in place)
1. Simulation smoke run of configs/scenarios/orchard_default.yaml with real robots.
2. Write docs/teams/robots.md (design, params, sources, verification numbers, limitations).
3. Final report via SubagentHandback.
## Decisions & rationale    (append)
- URDFs generated from python (urdf_gen.py) — keeps inertias/dims/agsim block consistent; test checks files are up to date.
- base_link massless root (KDL-friendly); ground base_link on ground plane at wheelbase centre; drone base_link at airframe centre.
- UR-type arms built from standard DH so URDF chain == DH product (oracle test).
- Arm tracking = one resolved-rate DLS step per tick (cheap), full ik() only on request.
- drone_picker payload_capacity=0 (holds 1 fruit, no storage) — matches control team's stow 'carry' mode; release at_bin when tcp OR body over env bin footprint.
- Ground robots: onboard bin fed by tube -> release at_bin = payload<capacity.
- Robot-robot collisions via fleet list stored on env object (no contract change needed).
- spec.params provides keys consumed by control/sim: arm_mounts, arm_mount, steering, min_turn_radius, bin_offset, max_pick_z, sensors, sources.
## Contract requests / cross-team notes   (append)
- world: optional env.set_held_pose(fid, ee_pos) (else robots write fruits.pos/vel of DETACHED_HELD fruit they hold); optional env.unload(robot_id, bin_id, n) for bin counts (robots also emit 'unload' events); bins() dicts may carry 'size' (default 1.2x1.2x0.75).
- control: optional Command.gimbal=(pitch, yaw) for drone_scout gimbal (read via getattr); multi-arm robots get only one arm command per tick (Command.arm).
- sensors: spec.sensor_frames gives (xyz,rpy) wrt base_link at home config; use robot.link_transforms()[frame] / robot.sensor_pose(frame) for gimbal/arm-mounted cameras; spec.params['sensors'] lists suggested sensors; robot.wheel_speeds (L,R rim m/s) for encoders.
## Journal                  (append, newest last, timestamped `date -Is`)
- 2026-12-05T20:54:50-05:00 — Parser, generator, URDFs, manipulator, collision, robot core, drone+ground dynamics written; smoke tests ok. Now perf + tests.
- 2026-12-05T22:02:27 — numba kernels for drone + arms; perf target met. Wrote test_urdf.py, test_kinematics.py.
- 2026-12-05T22:05:56 — all robot unit tests written & passing (97); integration with orchard env checked (drive in lane, pick protocol -> out_of_reach as expected).
- 2026-12-05T22:12:32 — Simulation (orchard_default) runs end-to-end with all 8 robots; fixed platform spawn jam, roll sign, landed power; implemented control-classical contract requests.
