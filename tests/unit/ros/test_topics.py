"""Topic/type map consistency: table type == converter type for every sensor topic the
sensor classes declare; QoS sanity; robot_of()."""
import numpy as np
import pytest

pytestmark = pytest.mark.ros

T = pytest.importorskip("agsim.ros.topics")
from agsim.ros import convert as C  # noqa: E402
from agsim.sensors import msgs as M  # noqa: E402

H = M.Header(0.0, "x")
SAMPLES = {
    "/r/camera/rgb": M.ImageMsg(H, np.zeros((2, 2, 3), np.uint8), np.eye(3)),
    "/r/camera/depth": M.DepthMsg(H, np.zeros((2, 2), np.float32), np.eye(3)),
    "/r/camera/detections": M.DetectionsMsg(H, []),
    "/r/scan": M.LaserScanMsg(H, 0, 1, 0.1, 0.1, 10, np.zeros(10, np.float32)),
    "/r/points": M.PointCloudMsg(H, np.zeros((1, 3), np.float32)),
    "/r/imu": M.ImuMsg(H, np.array([0, 0, 0, 1.0]), np.zeros(3), np.zeros(3)),
    "/r/gnss": M.NavSatMsg(H, 0, 0, 0, np.zeros(3), np.eye(3), 4),
    "/r/odom": M.OdometryMsg(H, "base_link", np.zeros(6), np.zeros(6)),
    "/r/battery": M.BatteryMsg(H, 1, 24, 0),
    "/r/wrist_ft": M.ForceTorqueMsg(H, np.zeros(3), np.zeros(3)),
    "/r/baro": M.AltitudeMsg(H, 1.0, 101000.0, 0.01),
}


@pytest.mark.parametrize("topic", sorted(SAMPLES))
def test_table_matches_converter(topic):
    hit = T.lookup(topic)
    assert hit is not None, topic
    assert hit[0] is C.ros_type_for(SAMPLES[topic]), topic
    assert type(C.to_ros(SAMPLES[topic])) is hit[0]


def test_sensor_classes_topics_covered():
    """Every Sensor subclass registered by the sensors team publishes on a topic whose table type
    equals the converter type of its msg_type."""
    import inspect

    import agsim.sensors as S
    from agsim.sensors.base import Sensor
    seen = 0
    for mod in list(vars(S).values()):
        if not inspect.ismodule(mod):
            continue
        for obj in vars(mod).values():
            if inspect.isclass(obj) and issubclass(obj, Sensor) and obj is not Sensor \
                    and getattr(obj, "topic_suffix", None) and getattr(obj, "msg_type", None) in C.PY_TO_ROS:
                hit = T.lookup("/robot_0/" + obj.topic_suffix)
                assert hit is not None and hit[0] is C.PY_TO_ROS[obj.msg_type][0], \
                    f"{obj.__name__}: /{obj.topic_suffix} -> {hit} vs {C.PY_TO_ROS[obj.msg_type][0]}"
                seen += 1
    if seen == 0:
        pytest.skip("no sensor classes importable yet")


@pytest.mark.parametrize("topic,typ", [
    ("/clock", "rosgraph_msgs/msg/Clock"), ("/tf", "tf2_msgs/msg/TFMessage"),
    ("/r1/cmd", "agsim_interfaces/msg/RobotCommand"), ("/r1/estop", "std_msgs/msg/Bool"),
    ("/fleet/tasks", "agsim_interfaces/msg/TaskArray"), ("/fleet/fruit_map", "agsim_interfaces/msg/FruitBelief"),
    ("/fleet/status", "agsim_interfaces/msg/FleetStatus"), ("/fleet/metrics", "agsim_interfaces/msg/FleetMetrics"),
    ("/world/fruit_events", "agsim_interfaces/msg/HarvestEvent"), ("/r1/robot_description", "std_msgs/msg/String"),
    ("/safety/violations", "agsim_interfaces/msg/SafetyViolations"), ("/viz/belief", "visualization_msgs/msg/MarkerArray"),
    ("/r1/camera/rgb/camera_info", "sensor_msgs/msg/CameraInfo"), ("/r1/brain_obs", "agsim_interfaces/msg/RobotStatus"),
])
def test_fixed_topics(topic, typ):
    t, _q = T.lookup(topic)
    assert T.type_name(t) == typ
    assert T.type_from_name(typ) is t


def test_qos():
    from rclpy.qos import DurabilityPolicy, ReliabilityPolicy
    assert T.lookup("/r/camera/rgb")[1].reliability == ReliabilityPolicy.BEST_EFFORT
    assert T.lookup("/r/robot_description")[1].durability == DurabilityPolicy.TRANSIENT_LOCAL
    assert T.lookup("/r/estop")[1].durability == DurabilityPolicy.TRANSIENT_LOCAL
    assert T.lookup("/r/cmd")[1].reliability == ReliabilityPolicy.RELIABLE


def test_robot_of():
    assert T.robot_of("/harvester_0/camera/rgb") == "harvester_0"
    assert T.robot_of("/fleet/tasks") is None and T.robot_of("/clock") is None and T.robot_of("/viz/x") is None
