"""``brain_node``: runs ONE robot's Brain as its own ROS 2 node (distributed architecture).

Parameters: robot_id (required), brain_type (default fsm), brain_params_yaml,
robot_type (optional; else from latched /<rid>/robot_info).
Subscribes /<rid>/robot_info, /<rid>/brain_obs, /<rid>/tasks, /<rid>/<sensor topics>,
/fleet/fruit_map, /fleet/status, /world/prior_map; publishes /<rid>/cmd and
/<rid>/brain_events. The sim side must run the robot as ``external_brains``.
"""
from __future__ import annotations

import sys

import yaml


def main(argv=None):
    import rclpy
    from rclpy.node import Node

    from agsim.ros.bus import RosBus
    from agsim.ros.remote_brain import BrainNode
    import agsim.ros.fake_sim  # noqa: F401  (demo brain "ros_demo_circle")
    rclpy.init(args=argv)
    node = Node("agsim_brain")
    for k, v in {"robot_id": "", "brain_type": "fsm", "brain_params_yaml": "", "robot_type": ""}.items():
        node.declare_parameter(k, v)
    p = {k: node.get_parameter(k).value for k in ("robot_id", "brain_type", "brain_params_yaml", "robot_type")}
    if not p["robot_id"]:
        node.get_logger().fatal("parameter robot_id is required")
        return 2
    brain = yaml.safe_load(p["brain_params_yaml"] or "") or {}
    brain["type"] = p["brain_type"]
    bus = RosBus({"skip_unsubscribed": False}, node=node)
    bn = BrainNode({"robot_id": p["robot_id"], "brain": brain, "robot_type": p["robot_type"] or None},
                   bus=bus)
    node.get_logger().info(f"brain_node {p['robot_id']}: brain {brain}")
    try:
        bn.spin()
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
