"""AgSim simulation on ROS 2.

ros2 launch agsim_ros sim.launch.py [scenario:=<yaml>] [overrides:=a.b=1,c=2]
    [sim_impl:=real|auto|fake] [rviz:=true] [safety:=true] [record:=false]
    [bag_dir:=runs/bags] [realtime_factor:=1.0] [duration:=0] [external_brains:=id1,id2]
    [lockstep:=false] [bus_yaml:="{tf_hz: 30}"]
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

from launch import LaunchDescription  # noqa: E402
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction  # noqa: E402
from launch.substitutions import LaunchConfiguration as LC  # noqa: E402
from launch_ros.actions import Node  # noqa: E402

import _common as C  # noqa: E402

ARGS = {"scenario": C.DEFAULT_SCENARIO, "overrides": "", "sim_impl": "real", "fake_robots": "",
        "rviz": "true", "safety": "true", "record": "false", "bag_dir": os.path.join(C.ROOT, "runs", "bags"),
        "realtime_factor": "1.0", "duration": "0.0", "external_brains": "", "lockstep": "false",
        "bus_yaml": "", "brain_type": "fsm", "spawn_brains": "false"}


def _setup(context, *_a, **_k):
    v = {k: LC(k).perform(context) for k in ARGS}
    overrides = C.split(v["overrides"])
    ext = C.split(v["external_brains"])
    params = {"scenario": v["scenario"], "sim_impl": v["sim_impl"], "fake_robots": v["fake_robots"],
              "realtime_factor": float(v["realtime_factor"]), "duration": float(v["duration"]),
              "lockstep": v["lockstep"].lower() == "true", "bus_yaml": v["bus_yaml"]}
    if overrides:
        params["overrides"] = overrides
    if ext:
        params["external_brains"] = ext
    acts = [Node(package="agsim_ros", executable="sim_node", name="agsim_sim", output="screen",
                 prefix=C.python_prefix(), parameters=[params])]
    if v["spawn_brains"].lower() == "true":
        for rid in ext:
            acts.append(Node(package="agsim_ros", executable="brain_node", name=f"brain_{rid}",
                             output="screen", prefix=C.python_prefix(),
                             parameters=[{"robot_id": rid, "brain_type": v["brain_type"]}]))
    if v["safety"].lower() == "true":
        from ament_index_python.packages import get_package_share_directory
        cfg = os.path.join(get_package_share_directory("agsim_ros"), "config", "safety.yaml")
        acts.append(Node(package="agsim_safety", executable="safety_monitor", name="agsim_safety_monitor",
                         output="screen", parameters=[cfg]))
    if v["rviz"].lower() == "true":
        try:
            ids = C.robot_ids(v["scenario"], overrides, v["sim_impl"], v["fake_robots"])
        except Exception as e:  # noqa: BLE001
            print(f"[sim.launch] cannot compute robot ids ({e}); rviz without robot models")
            ids = []
        from agsim.ros.rviz_config import write_rviz
        path = write_rviz(os.path.join(tempfile.gettempdir(), f"agsim_{os.getpid()}.rviz"), ids)
        acts.append(Node(package="rviz2", executable="rviz2", name="rviz2", arguments=["-d", path],
                         parameters=[{"use_sim_time": True}], output="log"))
    if v["record"].lower() == "true":
        os.makedirs(v["bag_dir"], exist_ok=True)
        acts.append(ExecuteProcess(
            cmd=["ros2", "bag", "record", "-a", "-x", r"(.*/image.*|.*/depth.*)", "--use-sim-time",
                 "-o", os.path.join(v["bag_dir"], "agsim_" + str(os.getpid()))],
            output="screen"))
    return acts


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument(k, default_value=d) for k, d in ARGS.items()]
                             + [OpaqueFunction(function=_setup)])
