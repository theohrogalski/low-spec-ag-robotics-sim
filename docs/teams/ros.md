# ROS 2 integration (agsim.ros + ros2_ws)

AgSim uses ROS 2 Jazzy as its communication architecture. `RosBus` (`agsim/ros/bus.py`,
registry `bus: ros`) implements the `agsim.core.bus.Bus` contract on an rclpy node. With it, the
**real** `agsim.core.sim.Simulation` publishes every sensor stream, TF, fleet state and
markers, and accepts commands, e-stops and remote brains.

## Packages

| Path | What |
|---|---|
| `ros2_ws/src/agsim_interfaces` | msgs: FruitDetection(s), FruitBelief, HarvestTask, TaskArray, RobotStatus, FleetStatus, HarvestEvent, FleetMetrics, RobotCommand, SafetyViolation(s), Altitude; srvs: SetBrain, SetAllocator, ResetSim; action: PickFruit |
| `ros2_ws/src/agsim_ros` | `sim_node` and `brain_node` executables, launch files `sim`/`distributed`/`record`, `rviz/agsim.rviz`, `config/safety.yaml` |
| `ros2_ws/src/agsim_safety` | C++17 `safety_monitor` node (separation / vertical clearance / geofence / overspeed, which issue e-stops) + gtest |
| `agsim/ros/convert.py` | dataclass <-> ROS converters for every `agsim.sensors.msgs` type, plus Command, Task, belief, events and metrics (array.array fast paths) |
| `agsim/ros/bus.py` | `RosBus`: attach(sim), /clock, /tf, /tf_static, status, metrics, belief, tasks, events, /viz/*, and e-stop watch. Periodic streams are built only when someone subscribes |
| `agsim/ros/remote_brain.py` | `RemoteBrain` (brain `ros_remote`, sim side) + `BrainNode` (brain side) for distributed brains |
| `agsim/ros/sim_node.py`, `brain_node.py` | node mains (the `agsim_ros` wrappers import these) |
| `agsim/ros/viz.py`, `rviz_config.py` | MarkerArrays (`/viz/robots`, `/viz/fruit`, `/viz/tasks`, `/viz/belief`, `/viz/detections`) and per-scenario rviz config |
| `agsim/ros/fake_sim.py` | tiny FakeSimulation, **unit tests only** |

## Build

```bash
source /opt/ros/jazzy/setup.bash
cd ~/ag_sim/ros2_ws
MAKEFLAGS=-j4 colcon build --symlink-install --parallel-workers 2   # first build of agsim_safety ~4 min, then ~3-30 s
colcon test --parallel-workers 2 && colcon test-result --verbose    # gtest + agsim_ros pytest
source install/setup.bash
```
The Python package `agsim` does not need the overlay sourced: `agsim.ros.ensure_interfaces()`
adds `ros2_ws/install/agsim_interfaces` to `sys.path`. Nodes run with the repo venv
(`.venv/bin/python`) through the launch `prefix`.

## Run

```bash
source /opt/ros/jazzy/setup.bash && source ~/ag_sim/ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=77          # any; tests use 77..81

# Real Simulation (default configs/scenarios/small_test.yaml) + C++ safety monitor + rviz2
ros2 launch agsim_ros sim.launch.py
ros2 launch agsim_ros sim.launch.py scenario:=$HOME/ag_sim/configs/scenarios/orchard_default.yaml \
     realtime_factor:=0 duration:=120 rviz:=false            # as fast as possible, headless
ros2 launch agsim_ros sim.launch.py overrides:=fleet.0.count=2,seed=3 record:=true bag_dir:=runs/bags

# Distributed: harvester_0's brain runs in its own process (brain_node), talking only over ROS
ros2 launch agsim_ros distributed.launch.py brains:=harvester_0 brain_type:=fsm
ros2 launch agsim_ros distributed.launch.py brains:=harvester_0 lockstep:=true   # deterministic
# or by hand:
ros2 run agsim_ros sim_node --ros-args -p external_brains:=[harvester_0] -p lockstep:=true
ros2 run agsim_ros brain_node --ros-args -p robot_id:=harvester_0 -p brain_type:=fsm

# rviz only (sim already running); config generated per robot set
python -c "from agsim.ros.rviz_config import write_rviz; write_rviz('/tmp/a.rviz', ['scout_0','picker_drone_0','harvester_0'])"
rviz2 -d /tmp/a.rviz --ros-args -p use_sim_time:=true      # or the static ros2_ws/src/agsim_ros/rviz/agsim.rviz

# Bags
ros2 launch agsim_ros record.launch.py bag_dir:=runs/bags        # images/depth excluded by default
ros2 bag record -o runs/bags/x /clock /tf /tf_static /fleet/status /harvester_0/scan
ros2 bag info runs/bags/x

# Runtime control
ros2 service call /agsim/set_brain agsim_interfaces/srv/SetBrain "{robot_id: scout_0, brain_type: bt, params_yaml: ''}"
ros2 service call /agsim/set_allocator agsim_interfaces/srv/SetAllocator "{allocator: auction}"
ros2 service call /agsim/reset agsim_interfaces/srv/ResetSim "{seed: -1}"
ros2 topic pub --once /harvester_0/estop std_msgs/msg/Bool "{data: true}"
```

`sim_node` parameters: `scenario`, `overrides` (string[]), `sim_impl` (`real` default,
`auto` = real with fake fallback, `fake` = unit-test sim), `external_brains` (string[]),
`lockstep`, `realtime_factor` (0 = max speed), `duration`, `bus_yaml` (RosBus cfg, e.g.
`"{tf_hz: 30, viz_fruit: false}"`) and `rviz_out`.

## Topics and services

| Topic | Type | QoS / rate |
|---|---|---|
| `/clock` | rosgraph_msgs/Clock | reliable, 100 Hz sim (wall cap 200) |
| `/tf`, `/tf_static` | tf2_msgs/TFMessage | `map -> <rid>/odom` (truth·est⁻¹), `<rid>/odom -> <rid>/base_link` (EKF estimate), `<rid>/base_link -> <rid>/<link>`; 30 Hz; sensor mounts on /tf_static |
| `/<rid>/imu` | sensor_msgs/Imu | sensor QoS, 200 Hz |
| `/<rid>/gnss` | sensor_msgs/NavSatFix | 10 Hz (fix type/sats in status.service) |
| `/<rid>/odom` | nav_msgs/Odometry | 50 Hz, pose_cov + twist_cov |
| `/<rid>/baro` | agsim_interfaces/Altitude | 50 Hz |
| `/<rid>/scan` / `/<rid>/points` | sensor_msgs/LaserScan / PointCloud2 | 10 Hz |
| `/<rid>/camera/rgb`, `/camera/depth` (+`/camera_info`) | sensor_msgs/Image (+CameraInfo) | 10 Hz |
| `/<rid>/camera/detections` | agsim_interfaces/FruitDetections | reliable, 5 Hz |
| `/<rid>/battery`, `/<rid>/wrist_ft` | BatteryState, WrenchStamped | 1 Hz, 100 Hz |
| `/<rid>/cmd` | agsim_interfaces/RobotCommand | in: from brain_node |
| `/<rid>/estop` | std_msgs/Bool | in: latched (safety monitor, operators) |
| `/<rid>/robot_description`, `/<rid>/robot_info` | std_msgs/String | latched (URDF, JSON) |
| `/<rid>/brain_obs`, `/<rid>/tasks`, `/<rid>/brain_events` | RobotStatus, TaskArray, HarvestEvent | distributed brains only |
| `/fleet/status` | agsim_interfaces/FleetStatus | 50 Hz: true pose, **EKF pose_est + cov**, twist_est, battery, payload, brain, e-stop |
| `/fleet/metrics` | agsim_interfaces/FleetMetrics | 1 Hz, keys/values + JSON |
| `/fleet/fruit_map`, `/fleet/tasks` | FruitBelief, TaskArray | 1 Hz, 2 Hz |
| `/world/fruit_events` | agsim_interfaces/HarvestEvent | reliable 100 |
| `/world/prior_map` | std_msgs/String | latched JSON |
| `/safety/violations` | agsim_interfaces/SafetyViolations | from safety_monitor |
| `/viz/robots`, `/viz/fruit`, `/viz/tasks`, `/viz/belief`, `/viz/detections` | visualization_msgs/MarkerArray | 2 Hz (wall cap) |

| Service | Type | Effect |
|---|---|---|
| `/agsim/set_brain` | agsim_interfaces/SetBrain | `sim.set_brain(robot_id, {type, **params_yaml})`, a hot swap |
| `/agsim/set_allocator` | agsim_interfaces/SetAllocator | `sim.set_allocator(name)` |
| `/agsim/reset` | agsim_interfaces/ResetSim | `sim.reset(seed or None)` |

## Verification (2026-12-06, ARM64 WSL2, ROS_DOMAIN_ID 77-81)

`timeout 900 python -m pytest -q tests/unit/ros -p no:cacheprovider` gives **74 passed in 46 s** (every file is under 20 s):

* `test_convert_roundtrip.py` (29): every message type round-trips, including Odometry twist_cov and Altitude. 640x480 image and 100k-point cloud fast paths.
* `test_topics.py`: topic-to-type/QoS table, with an oracle check of every sensor the sensors team defines.
* `test_bus_estimate.py`: **regression for the pose_est bug.** The ES-EKF exposes `pose_est`/`cov`/`twist_est`, while the bus read `est.pose` and published ground truth as the estimate. Fixed in `bus.estimator_readout`. The tests check that the estimate (and not the truth) is published, both on a fake and on the real Simulation.
* `test_real_sim_live.py`: the **real Simulation** (small_test, built by `sim_node.build_sim`) and a separate rclpy process. That process receives /clock (monotonic), IMU >100, baro, scan, GNSS, odom with twist_cov, TF tree, /fleet/status (3 robots, EKF estimate differs from truth, cov > 0), /fleet/metrics and all 4 `/viz/*` incl. detections. It calls `/agsim/set_brain` (scout_0 → bt, swapped in the sim) and `/agsim/set_allocator auction`, then e-stops harvester_0, which brakes (< 0.6 m) and then holds still (< 2 cm).
* `test_distributed.py`: (a) fake sim plus an in-process BrainNode, lockstep exact trajectory. (b) **real Simulation, with `python -m agsim.ros.brain_node` running the real FSM brain for harvester_0** in another process. The robot drives scan → pick tasks and its task_done events reach the coordinator (≥250 remote commands in 30 sim-s, about 7 s wall).
* `test_safety_blackbox.py` (5): the C++ `safety_monitor` binary, driven only through topics. Close or approaching ground robots and close drones get e-stopped, far ones are released, plus geofence and overspeed checks.
* `test_rosbus_live.py`: fake-sim unit-level live test (frame prefixes, robot_description), median IMU latency < 50 ms, plus throughput. Reliable acked publishing runs at about 1–2k IMU msgs/s to another process, and an unsubscribed publish costs < 50 µs.
* `test_launch_rviz.py`: generated rviz config and launch file parsing.

`colcon build --symlink-install` builds 3 packages OK. `colcon test` runs **14 tests, 0 failures** (gtest `test_safety_checker` 9/9 + its ctest wrapper, agsim_ros pytest 4/4).

Manual smoke test (also from this session):
* `ros2 launch agsim_ros sim.launch.py rviz:=false duration:=25` gives 43 topics, /clock at about 87 Hz at rtf 1 and the safety monitor up. `ros2 bag record` of /clock, /fleet/status, /tf and /harvester_0/scan worked, and `ros2 bag info` was OK.
* `ros2 launch agsim_ros distributed.launch.py brains:=harvester_0 duration:=20` shows `/brain_harvester_0` publishing FSM status (`TASK pick_visible ... [goto]`) on `/harvester_0/brain_events`. All processes exited cleanly.

### Bus overhead (`scripts/bench_ros_bus.py`, real sim, small_test, 20 sim-s)

| mode | RT factor | ms/step | overhead |
|---|---|---|---|
| LocalBus | 8.53× | 1.17 | — |
| RosBus, nobody subscribed | 7.96× | 1.26 | **+7 %** (was +29 %) |
| RosBus + subscriber on all 41 topics (images, clouds, markers) | 5.33× | 1.88 | +60 % |

The idle-overhead fix has two parts. Periodic TF/status/metrics/belief/tasks/viz messages are skipped when nothing subscribes (`RosBus._wanted`), and the executor is spun at 50 Hz wall instead of 200 Hz (`spin_period: 0.02`, so e-stop latency is ≤ 20 ms). Raw numbers are in `docs/teams/ros_bus_bench.json`.

## Design notes
* The wire type is chosen by Python object type, and the topic table is the fallback for subscriptions. Local subscribers get local publications directly (zero copy), and ROS echoes of the bus's own topics are ignored.
* Rates are in sim time with a wall-clock cap, so a sim running at 10× real time does not flood rviz.
* Frame ids on `/<rid>/...` are prefixed `<rid>/` on the wire and stripped on receipt.
* The safety monitor's default mode is `approach`: it e-stops a robot only while it is moving toward the hazard, which avoids deadlocks. Set `mode: latch` for strict latching.
* `RemoteBrain` (`lockstep: true`) blocks each act until the command for that tick arrives, which makes distributed runs deterministic. `BrainNode` re-sends its status text every sim-second.
