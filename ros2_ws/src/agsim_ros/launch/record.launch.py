"""Record AgSim topics to a rosbag2 (MCAP if available, else sqlite3).

ros2 launch agsim_ros record.launch.py [bag_dir:=runs/bags] [topics:=all|/tf,/clock,...]
    [exclude:=(.*/image.*|.*/depth.*)]
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

from launch import LaunchDescription  # noqa: E402
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction  # noqa: E402
from launch.substitutions import LaunchConfiguration as LC  # noqa: E402

import _common as C  # noqa: E402


def _setup(context, *_a, **_k):
    d = LC("bag_dir").perform(context)
    topics = LC("topics").perform(context)
    exclude = LC("exclude").perform(context)
    os.makedirs(d, exist_ok=True)
    cmd = ["ros2", "bag", "record", "--use-sim-time", "-o", os.path.join(d, time.strftime("agsim_%Y%m%d_%H%M%S"))]
    cmd += (["-a"] + (["-x", exclude] if exclude else [])) if topics == "all" else C.split(topics)
    return [ExecuteProcess(cmd=cmd, output="screen")]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("bag_dir", default_value=os.path.join(C.ROOT, "runs", "bags")),
        DeclareLaunchArgument("topics", default_value="all"),
        DeclareLaunchArgument("exclude", default_value=r"(.*/image.*|.*/depth.*)"),
        OpaqueFunction(function=_setup)])
