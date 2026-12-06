# agent_interfaces (Agent C: ros + gui) work log
## Current state            (rewrite in place)
- ROS DONE so far (2026-12-06T03:11:51-05:00):
  - pose_est bug fixed: agsim/ros/bus.py estimator_readout() (pose_est>pose, cov, twist_est); robot_dicts adds twist_est.
    Test tests/unit/ros/test_bus_estimate.py (3 tests incl. real sim EKF != truth).
  - OdometryMsg.twist_cov converter (convert.py) + test_altitude/test_odometry in test_convert_roundtrip.py. AltitudeMsg was already done.
  - sim_node defaults: sim_impl=real, scenario small_test.yaml (launch _common/sim/distributed too). fake only via sim_impl:=fake.
  - New live tests: test_real_sim_live.py (real sim via sim_node.build_sim, subprocess listener: clock/imu/baro/scan/gnss/odom twist_cov/tf/status est!=truth/metrics/4 viz topics incl detections/services set_brain+set_allocator/estop) ;
    test_distributed.py::test_brain_node_drives_real_sim_robot (python -m agsim.ros.brain_node, fsm, real sim, tasks_done>=1).
  - Robustness: BrainNode republishes status each sim-second (fixed flaky fake distributed test); ExternalShutdownException handled in brain_node/sim_node.
  - Perf: RosBus._wanted(): periodic tf/status/metrics/belief/tasks/viz skipped with no subscriber; spin_period 0.005->0.02.
    scripts/bench_ros_bus.py: small_test 20 s: local 8.53x RT, ros_idle 7.96x (+7.2%, was +28.6%), ros_full (41 topics subscribed) 5.33x (+60%). JSON docs/teams/ros_bus_bench.json
  - Last run: `pytest -q tests/unit/ros` -> 74 passed in 45.7 s.
- In progress: colcon build+test (background), then docs/teams/ros.md. Then GUI.
## Next steps               (ordered; rewrite in place)
1. colcon build/test result -> docs/teams/ros.md.
2. GUI: perf, dashboard/app on real sim, bench, tests, screenshots, docs/teams/gui.md.
## Decisions & rationale    (append)
## Contract requests / cross-team notes   (append)
## Journal                  (append, newest last)
- 2026-12-06T03:02:35-05:00 — started; reading logs.
- 2026-12-06T03:11:51-05:00 — ROS milestone: pose_est fix, real-sim live + distributed tests, bus overhead bench; 74 ROS tests pass.
