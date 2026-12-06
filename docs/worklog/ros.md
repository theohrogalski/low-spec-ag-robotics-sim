# ros work log
## Current state            (rewrite in place)
- Done (files on disk):
  - ros2_ws/src/agsim_interfaces (ament_cmake/rosidl): msgs FruitDetection(s), FruitBelief, HarvestTask, TaskArray,
    RobotStatus, FleetStatus, HarvestEvent, FleetMetrics, RobotCommand, SafetyViolation(s); srvs SetBrain, SetAllocator,
    ResetSim; action PickFruit. Built OK (45 s) with colcon --symlink-install.
  - agsim/ros/__init__.py (ensure_interfaces(): imports agsim_interfaces from ros2_ws/install without sourcing overlay)
  - agsim/ros/convert.py (all dataclass<->ROS converters, to_ros/from_ros dispatch, array.array fast paths, WGS84 ENU)
  - agsim/ros/topics.py (topic regex -> type/QoS table), agsim/ros/bus.py (RosBus, @register("bus","ros"), attach(sim),
    periodic clock/tf/status/metrics/belief/tasks/events/viz, estop watch, rate limits)
  - agsim/ros/viz.py (MarkerArrays), agsim/ros/remote_brain.py (RemoteBrain "ros_remote" + BrainNode),
    agsim/ros/fake_sim.py (FakeSimulation, brain "ros_demo_circle", URDFs in agsim/ros/data/),
    agsim/ros/sim_node.py, agsim/ros/brain_node.py, agsim/ros/rviz_config.py
  - ros2_ws/src/agsim_ros (ament_python: sim_node, brain_node wrappers; launch sim/distributed/record; rviz/agsim.rviz; config/safety.yaml)
  - ros2_ws/src/agsim_safety (C++17: include/agsim_safety/safety_checker.hpp, src/safety_monitor.cpp, gtest test/test_safety_checker.cpp)
- Build: `cd ros2_ws && colcon build --symlink-install` → 3 packages OK, 0 warnings (33 s incremental; agsim_safety first build ~4 min). Added msg Altitude (baro, sensors' AltitudeMsg).
- gtest: `colcon test --packages-select agsim_safety` → 9/9 pass.
- In progress: tests/unit/ros live tests (rosbus live, safety black-box, distributed).
- Smoke test: FakeSimulation + RosBus, 5 s sim in 0.08-0.15 s wall, all topics published.
- Real Simulation (agsim/core/sim.py) exists and already calls bus.attach/estopped/spin_once; cannot run yet:
  world team's environment "orchard" not registered.
- Last test run: `pytest tests/unit/ros` → 55 passed (convert roundtrip + topics)
## Next steps               (ordered; rewrite in place)
1. Finish colcon build; fix errors; run colcon test (gtest) for agsim_safety.
2. Write tests/unit/ros/: test_convert_roundtrip.py, test_topics.py, test_rosbus_live.py (subprocess rclpy subscriber,
   /clock, throughput/latency), test_safety_blackbox.py (launch safety_monitor binary, publish FleetStatus), test_distributed.py.
   ROS_DOMAIN_ID=77 etc. Keep <60 s/file.
3. Add /viz/detections markers in RosBus (rviz config references it).
4. docs/teams/ros.md with exact commands + verification results; contract requests.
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
