# ros work log
## Current state            (rewrite in place)
- (Continued by consolidated agent C, see docs/worklog/agent_interfaces.md.) ROS work COMPLETE as of 2026-12-06T03:14:56-05:00.
- pose_est bug fixed (bus.estimator_readout) + test_bus_estimate.py; twist_cov converter; sim_node/launch default = REAL sim on small_test.
- Live tests on real sim: test_real_sim_live.py, test_distributed.py::test_brain_node_drives_real_sim_robot. Safety black-box, rosbus live, rviz/launch tests.
- Last test run: `pytest -q tests/unit/ros` -> 74 passed (46 s); `colcon build --symlink-install` OK; `colcon test` 14/0 failures.
- Bench: scripts/bench_ros_bus.py (ros idle +7%, full +60%). Docs: docs/teams/ros.md.
## Next steps               (ordered; rewrite in place)
1. none (open: rviz2 visual check by a human on a display).
## Decisions & rationale    (append)
- Wire type chosen by Python object type (convert.ros_type_for) with topic table as fallback for subscriptions; graph
  discovery for unknown topics — because sensor topic suffixes are owned by the sensors team.
- RosBus delivers local publications to local subscribers directly (zero copy) and ignores ROS echoes of topics it
  publishes itself — avoids duplicate delivery.
- skip_unsubscribed: no conversion when no ROS subscriber — keeps sim fast.
- Rates in sim time + wall cap (max_wall_hz) — 10x real-time sims don't flood rviz.
- Frame ids on /<rid>/... topics prefixed "<rid>/" on the wire, stripped on receipt; TF: map-><rid>/odom (true*est^-1),
  <rid>/odom-><rid>/base_link (estimate), <rid>/base_link-><rid>/<link> (link_tf), sensor_frames on /tf_static.
- Images: Image + sibling <topic>/camera_info carries K. NavSatFix: fix_type/num_sats in status.service bytes; ENU recomputed
  with WGS84 tangent plane at origin 38.5382,-121.7617,16 (matches sensors LocalENU).
- Safety monitor default mode "approach" (estop only while moving toward hazard) to avoid deadlocks; "latch" mode optional.
- Distributed brains: RemoteBrain proxy in sim publishes /<rid>/brain_obs (RobotStatus) + /<rid>/tasks; brain_node replies /<rid>/cmd.
## Contract requests / cross-team notes   (append)
- integrator: add "agsim.ros.bus" to registry _PROVIDERS["bus"] so build("bus","ros") works without explicit import
  (sim_node imports it explicitly meanwhile).
- runtime: already honours bus.attach(sim), bus.estopped(rid) -> cmd.stop, bus.spin_once(), task_queues. Thanks.
## Journal                  (append, newest last, timestamped `date -Is`)
- 2026-12-05T20:54:50-05:00 — interfaces built; converters, RosBus, viz, remote brain, fake sim, sim/brain nodes, launch, rviz, C++ safety written; first full colcon build running.
- 2026-12-05T22:02:34 — colcon build all OK; gtest 9/9; convert/topic tests 55 pass; AltitudeMsg + wrist_ft regex added after oracle test flagged them.
- 2026-12-06T03:14:56-05:00 — (agent C) finished: real-sim live/distributed tests, pose_est fix, bus perf, docs/teams/ros.md.
