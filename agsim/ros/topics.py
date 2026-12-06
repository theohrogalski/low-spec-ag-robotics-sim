"""Topic name -> ROS message type and QoS map (OWNER: ros team).

Topic naming (ARCHITECTURE.md / ``agsim.core.bus``):

=================================  ================================  ============
topic                              type                              QoS
=================================  ================================  ============
/clock                             rosgraph_msgs/Clock               reliable, depth 1
/tf, /tf_static                    tf2_msgs/TFMessage                tf / tf_static (latched)
/<rid>/cmd                         agsim_interfaces/RobotCommand     reliable 10
/<rid>/cmd_vel                     geometry_msgs/Twist               reliable 10
/<rid>/estop                       std_msgs/Bool                     reliable, latched
/<rid>/**/camera_info              sensor_msgs/CameraInfo            sensor (best effort 5)
/<rid>/**/{image,rgb,depth,...}    sensor_msgs/Image                 sensor
/<rid>/**/detections               agsim_interfaces/FruitDetections  reliable 10
/<rid>/**/{scan}                   sensor_msgs/LaserScan             sensor
/<rid>/**/{points,cloud}           sensor_msgs/PointCloud2           sensor
/<rid>/**/imu                      sensor_msgs/Imu                   sensor
/<rid>/**/{gnss,gps,fix,navsat}    sensor_msgs/NavSatFix             sensor
/<rid>/**/odom*                    nav_msgs/Odometry                 sensor
/<rid>/**/battery                  sensor_msgs/BatteryState          sensor
/<rid>/**/*{wrench,ft,force_torque} geometry_msgs/WrenchStamped      sensor  (e.g. wrist_ft)
/<rid>/{baro,altitude}             agsim_interfaces/Altitude         sensor
/<rid>/robot_description           std_msgs/String                   reliable, latched
/<rid>/robot_info                  std_msgs/String (JSON)            reliable, latched
/<rid>/brain_obs                   agsim_interfaces/RobotStatus      reliable 10
/<rid>/tasks, /fleet/tasks         agsim_interfaces/TaskArray        reliable 10
/<rid>/brain_events                agsim_interfaces/HarvestEvent     reliable 100
/<rid>/status                      agsim_interfaces/RobotStatus      reliable 10
/fleet/status                      agsim_interfaces/FleetStatus      reliable 10
/fleet/fruit_map                   agsim_interfaces/FruitBelief      reliable 2
/fleet/metrics                     agsim_interfaces/FleetMetrics     reliable 10
/world/fruit_events                agsim_interfaces/HarvestEvent     reliable 100
/world/prior_map                   std_msgs/String (JSON)            reliable, latched
/safety/violations                 agsim_interfaces/SafetyViolations reliable 10
/viz/*                             visualization_msgs/MarkerArray    reliable 2
=================================  ================================  ============

Topics not matched here get their type from the first published Python object
(``convert.ros_type_for``) or, for subscriptions, from the ROS graph.
"""
from __future__ import annotations

import re

from agsim.ros import ensure_interfaces

ensure_interfaces()

from geometry_msgs.msg import Twist, WrenchStamped  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,  # noqa: E402
                       ReliabilityPolicy, qos_profile_sensor_data)
from rosgraph_msgs.msg import Clock  # noqa: E402
from sensor_msgs.msg import (BatteryState, CameraInfo, Image, Imu, LaserScan,  # noqa: E402
                             NavSatFix, PointCloud2)
from std_msgs.msg import Bool, String  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402
from visualization_msgs.msg import MarkerArray  # noqa: E402

from agsim_interfaces.msg import (Altitude, FleetMetrics, FleetStatus, FruitBelief,  # noqa: E402
                                  FruitDetections, HarvestEvent, RobotCommand, RobotStatus,
                                  SafetyViolations, TaskArray)

SENSOR_QOS = qos_profile_sensor_data          # best effort, keep last 5, volatile
RELIABLE_QOS = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
EVENT_QOS = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE)
LATCHED_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST)
CLOCK_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
BIG_QOS = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE)
TF_QOS = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE)
TF_STATIC_QOS = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE,
                           durability=DurabilityPolicy.TRANSIENT_LOCAL)

# (regex on full topic name, msg type, qos). First match wins.
TOPIC_TABLE: list[tuple[re.Pattern, type, QoSProfile]] = [(re.compile(p), t, q) for p, t, q in [
    (r"^/clock$", Clock, CLOCK_QOS),
    (r"^/tf$", TFMessage, TF_QOS),
    (r"^/tf_static$", TFMessage, TF_STATIC_QOS),
    (r"^/safety/violations$", SafetyViolations, RELIABLE_QOS),
    (r"^/viz/", MarkerArray, BIG_QOS),
    (r"^/fleet/status$", FleetStatus, RELIABLE_QOS),
    (r"^/fleet/metrics$", FleetMetrics, RELIABLE_QOS),
    (r"^/fleet/fruit_map$|/belief$", FruitBelief, BIG_QOS),
    (r"/tasks$", TaskArray, RELIABLE_QOS),
    (r"^/world/fruit_events$|/brain_events$|/events$", HarvestEvent, EVENT_QOS),
    (r"^/world/prior_map$|/robot_description$|/robot_info$", String, LATCHED_QOS),
    (r"/estop$", Bool, LATCHED_QOS),
    (r"/cmd$", RobotCommand, RELIABLE_QOS),
    (r"/cmd_vel$", Twist, RELIABLE_QOS),
    (r"/brain_obs$|/status$", RobotStatus, RELIABLE_QOS),
    (r"/camera_info$", CameraInfo, SENSOR_QOS),
    (r"/detections$", FruitDetections, RELIABLE_QOS),
    (r"/(image|image_raw|rgb|color|depth|image_rect|depth/image_raw)$", Image, SENSOR_QOS),
    (r"/scan$", LaserScan, SENSOR_QOS),
    (r"/(points|cloud|pointcloud)$", PointCloud2, SENSOR_QOS),
    (r"/imu$", Imu, SENSOR_QOS),
    (r"/(gnss|gps|fix|navsat)$", NavSatFix, SENSOR_QOS),
    (r"/odom[^/]*$", Odometry, SENSOR_QOS),
    (r"/battery$", BatteryState, SENSOR_QOS),
    (r"/[^/]*(wrench|ft|force_torque)$", WrenchStamped, SENSOR_QOS),
    (r"/(baro|altitude|barometer)$", Altitude, SENSOR_QOS),
]]

_SENSOR_TYPES = {Altitude, Image, LaserScan, PointCloud2, Imu, NavSatFix, Odometry, BatteryState,
                 WrenchStamped, CameraInfo}


def lookup(topic: str) -> tuple[type, QoSProfile] | None:
    for rx, t, q in TOPIC_TABLE:
        if rx.search(topic):
            return t, q
    return None


def qos_for(topic: str, msg_type: type) -> QoSProfile:
    hit = lookup(topic)
    if hit is not None and hit[0] is msg_type:
        return hit[1]
    if msg_type in _SENSOR_TYPES:
        return SENSOR_QOS
    if msg_type is String:
        return LATCHED_QOS
    if msg_type in (FruitBelief, MarkerArray):
        return BIG_QOS
    if msg_type is HarvestEvent:
        return EVENT_QOS
    return RELIABLE_QOS


def type_name(t: type) -> str:
    """ROS type string, e.g. 'sensor_msgs/msg/Image'."""
    mod = t.__module__.split(".")
    return f"{mod[0]}/msg/{t.__name__}"


def type_from_name(name: str) -> type:
    pkg, _, cls = name.split("/")
    import importlib
    return getattr(importlib.import_module(f"{pkg}.msg"), cls)


def robot_of(topic: str) -> str | None:
    """'/r1/camera/image' -> 'r1'; global namespaces (fleet, world, viz, safety, tf) -> None."""
    parts = topic.split("/")
    if len(parts) >= 3 and parts[1] not in ("fleet", "world", "viz", "safety", "tf", "tf_static",
                                             "clock", "agsim"):
        return parts[1]
    return None
