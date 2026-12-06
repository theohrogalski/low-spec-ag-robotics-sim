"""Distributed AgSim: sim_node + one brain_node per robot in ``brains`` (each its own process).

ros2 launch agsim_ros distributed.launch.py brains:=harvester_0,scout_0 [brain_type:=fsm]
    [scenario:=...] [sim_impl:=real|auto|fake] [rviz:=false] [safety:=true] [lockstep:=false]
If ``brains`` is empty every robot of the scenario gets an external brain.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

from launch import LaunchDescription  # noqa: E402
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction  # noqa: E402
from launch.launch_description_sources import PythonLaunchDescriptionSource  # noqa: E402
from launch.substitutions import LaunchConfiguration as LC  # noqa: E402

import _common as C  # noqa: E402

ARGS = {"brains": "", "brain_type": "fsm", "scenario": C.DEFAULT_SCENARIO, "overrides": "",
        "sim_impl": "real", "fake_robots": "", "rviz": "false", "safety": "true",
        "lockstep": "false", "realtime_factor": "1.0", "duration": "0.0", "record": "false"}


def _setup(context, *_a, **_k):
    v = {k: LC(k).perform(context) for k in ARGS}
    ids = C.split(v["brains"]) or C.robot_ids(v["scenario"], C.split(v["overrides"]),
                                              v["sim_impl"], v["fake_robots"])
    here = os.path.dirname(os.path.realpath(__file__))
    args = {k: v[k] for k in ARGS if k != "brains"}
    args.update(external_brains=",".join(ids), spawn_brains="true")
    return [IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(here, "sim.launch.py")),
                                     launch_arguments=list(args.items()))]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument(k, default_value=d) for k, d in ARGS.items()]
                             + [OpaqueFunction(function=_setup)])
