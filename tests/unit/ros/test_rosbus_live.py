"""Live RosBus test: sim process (RosBus + FakeSimulation) <-> a plain rclpy subscriber in another
process. Checks that messages, /clock, /tf, /fleet/status, robot_description arrive with correct
types/values, that e-stop from outside reaches the sim, and measures throughput / latency."""
import time

import numpy as np
import pytest

from ._ros_helpers import kill, result, spawn_py

pytestmark = pytest.mark.ros
DOMAIN = 78

LISTENER = r'''
import json, time, rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy, ReliabilityPolicy
from agsim.ros import ensure_interfaces; ensure_interfaces()
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, PointCloud2
from tf2_msgs.msg import TFMessage
from std_msgs.msg import String, Bool
from agsim_interfaces.msg import FleetStatus, FruitDetections
rclpy.init(); n = Node("listener")
st = {"clock": [], "imu": 0, "imu_lat": [], "pts": 0, "pts_n": 0, "tf_frames": set(), "status": None,
      "desc": "", "det": None, "imu_frame": ""}
def lat(info):
    return (info["received_timestamp"] - info["source_timestamp"]) * 1e-9
def on_imu(m, info):
    st["imu"] += 1; st["imu_lat"].append(lat(info)); st["imu_frame"] = m.header.frame_id
n.create_subscription(Clock, "/clock", lambda m: st["clock"].append(m.clock.sec + m.clock.nanosec * 1e-9), QoSProfile(depth=10))
n.create_subscription(Imu, "/drone_0/imu", on_imu, qos_profile_sensor_data)
def on_pts(m): st["pts"] += 1; st["pts_n"] = m.width
n.create_subscription(PointCloud2, "/drone_0/points", on_pts, qos_profile_sensor_data)
def on_tf(m):
    for t in m.transforms: st["tf_frames"].add(t.header.frame_id + ">" + t.child_frame_id)
n.create_subscription(TFMessage, "/tf", on_tf, 100)
def on_status(m): st["status"] = [(r.robot_id, r.kind, list(r.pose)) for r in m.robots]
n.create_subscription(FleetStatus, "/fleet/status", on_status, 10)
def on_det(m): st["det"] = [m.header.frame_id, len(m.detections), m.detections[0].fruit_id if m.detections else -1]
n.create_subscription(FruitDetections, "/drone_0/camera/detections", on_det, 10)
latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
n.create_subscription(String, "/ground_0/robot_description", lambda m: st.__setitem__("desc", m.data), latched)
estop = n.create_publisher(Bool, "/ground_0/estop", latched)
print("READY", flush=True)
end = time.time() + DURATION; sent = False; last_n = 0; last_change = time.time()
while time.time() < end:
    rclpy.spin_once(n, timeout_sec=0.01)
    if len(st["clock"]) != last_n:
        last_n = len(st["clock"]); last_change = time.time()
    elif last_n and time.time() - last_change > 3.0:
        break                                   # sim finished
    if not sent and len(st["clock"]) > 20:
        estop.publish(Bool(data=True)); sent = True
st["tf_frames"] = sorted(st["tf_frames"])
st["imu_lat_ms"] = 1e3 * float(sorted(st["imu_lat"])[len(st["imu_lat"]) // 2]) if st["imu_lat"] else None
del st["imu_lat"]
print(json.dumps(st), flush=True)
'''


@pytest.fixture
def bus():
    from agsim.ros.bus import RosBus
    b = RosBus({"node_name": "agsim_live_test", "domain_id": DOMAIN, "clock_hz": 100, "tf_hz": 20,
                "status_hz": 20, "max_wall_hz": {"tf": 50, "status": 50, "clock": 500}})
    yield b
    b.close()


def test_live_pubsub_clock_tf_estop(bus):
    from agsim.ros.fake_sim import FakeSimulation
    p = spawn_py("DURATION=25.0\n" + LISTENER, DOMAIN)
    try:
        sim = FakeSimulation({}, bus=bus)
        # wait for the listener's subscriptions to match (discovery)
        t0 = time.time()
        while time.time() - t0 < 15:
            bus.spin_once(force=True)
            if bus.node.count_subscribers("/fleet/status") > 0 and bus.node.count_subscribers("/drone_0/imu") > 0:
                break
            time.sleep(0.02)
        ground = sim.robot_by_id["ground_0"]
        x_at_estop = None
        w0 = time.perf_counter()
        while time.perf_counter() - w0 < 4.0:            # ~real time
            sim.step()
            if bus.estopped("ground_0") and x_at_estop is None:
                x_at_estop = ground.state.pose.x
            ahead = sim.t - (time.perf_counter() - w0)
            if ahead > 0:
                time.sleep(ahead)
        res = result(p, 30)
    finally:
        kill(p)
    # --- clock: monotonic sim time, many ticks
    clk = res["clock"]
    assert len(clk) > 50 and all(b >= a for a, b in zip(clk, clk[1:]))
    assert abs(clk[-1] - sim.t) < 0.5
    # --- sensors
    assert res["imu"] >= 20 and res["imu_frame"] == "drone_0/imu_link"     # frame prefixed
    assert res["pts"] >= 20 and res["pts_n"] == 360
    assert res["det"][0] == "drone_0/camera_link" and res["det"][1] == 1 and res["det"][2] == 7
    # --- TF tree
    for f in ("map>drone_0/odom", "drone_0/odom>drone_0/base_link", "drone_0/base_link>drone_0/top_link",
              "map>ground_0/odom"):
        assert f in res["tf_frames"], res["tf_frames"]
    # --- ground truth status matches sim
    st = {rid: (kind, pose) for rid, kind, pose in res["status"]}
    assert st["drone_0"][0] == "drone" and abs(st["drone_0"][1][2] - 3.0) < 1e-6
    # --- robot_description (latched) is the URDF
    assert "<robot" in res["desc"] and "fake_ground" in res["desc"]
    # --- e-stop from another process reached the sim and froze the robot
    assert bus.estopped("ground_0") and x_at_estop is not None
    assert abs(ground.state.pose.x - x_at_estop) < 0.05, "robot kept moving after e-stop"
    assert res["imu_lat_ms"] is not None and res["imu_lat_ms"] < 50
    print(f"\n[live] imu median latency {res['imu_lat_ms']:.2f} ms, clock msgs {len(clk)}")


def test_throughput_and_overhead(bus):
    """IMU-size messages through RosBus to a subscriber in another process; plus per-publish
    cost when nobody subscribes (skip_unsubscribed fast path)."""
    from agsim.sensors.msgs import Header, ImuMsg
    code = r'''
import json, time, rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from agsim.ros import ensure_interfaces; ensure_interfaces()
from sensor_msgs.msg import Imu
rclpy.init(); n = Node("thr"); c = {"n": 0, "first": None, "last": None}
def cb(m):
    c["n"] += 1; c["last"] = time.time(); c["first"] = c["first"] or c["last"]
n.create_subscription(Imu, "/bench/imu", cb, QoSProfile(depth=1000))
end = time.time() + 8
while time.time() < end: rclpy.spin_once(n, timeout_sec=0.01)
print(json.dumps(c), flush=True)
'''
    m = ImuMsg(Header(0.0, "imu_link"), np.array([0, 0, 0, 1.0]), np.zeros(3), np.zeros(3))
    # no subscriber yet: measure fast path
    t = time.perf_counter()
    for i in range(2000):
        bus.publish("/nobody/imu", m)
    idle_us = (time.perf_counter() - t) / 2000 * 1e6
    from rclpy.qos import QoSProfile
    bus._pubs["/bench/imu"] = (bus.node.create_publisher(__import__("sensor_msgs.msg", fromlist=["Imu"]).Imu,
                                                         "/bench/imu", QoSProfile(depth=1000)),
                               __import__("sensor_msgs.msg", fromlist=["Imu"]).Imu)
    p = spawn_py(code, DOMAIN)
    try:
        t0 = time.time()
        while bus.node.count_subscribers("/bench/imu") == 0 and time.time() - t0 < 15:
            time.sleep(0.05)
        n = 3000
        t = time.perf_counter()
        from rclpy.duration import Duration
        pub = bus._pubs["/bench/imu"][0]
        for i in range(n):
            m.header.stamp = i * 1e-3
            bus.publish("/bench/imu", m)
            if i % 250 == 249:                   # reliable end-to-end: wait for acks per batch
                pub.wait_for_all_acked(Duration(seconds=2))
        pub.wait_for_all_acked(Duration(seconds=2))
        pub_rate = n / (time.perf_counter() - t)
        res = result(p, 20)
    finally:
        kill(p)
    assert idle_us < 50, f"unsubscribed publish costs {idle_us:.1f} us"
    assert res["n"] >= 0.8 * n, f"received {res['n']}/{n}"
    assert pub_rate > 500, f"publish rate {pub_rate:.0f}/s"
    print(f"\n[throughput] reliable acked {pub_rate:.0f} imu/s (convert+send+ack), received {res['n']}/{n}, "
          f"idle publish {idle_us:.1f} us")
