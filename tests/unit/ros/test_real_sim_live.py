"""Live ROS test on the REAL Simulation (agsim.core.sim, configs/scenarios/small_test.yaml) built
exactly as ``sim_node`` builds it. A plain rclpy process (no agsim objects) subscribes to the
published graph, calls the /agsim/* services and e-stops a robot."""
import time

import pytest

from ._ros_helpers import kill, result, spawn_py

pytestmark = pytest.mark.ros
DOMAIN = 77
SCENARIO = "configs/scenarios/small_test.yaml"

LISTENER = r'''
import json, time, rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy, ReliabilityPolicy
from agsim.ros import ensure_interfaces; ensure_interfaces()
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, LaserScan, NavSatFix
from nav_msgs.msg import Odometry
from tf2_msgs.msg import TFMessage
from std_msgs.msg import Bool
from visualization_msgs.msg import MarkerArray
from agsim_interfaces.msg import FleetStatus, FleetMetrics, Altitude, FruitDetections
from agsim_interfaces.srv import SetBrain, SetAllocator
rclpy.init(); n = Node("real_listener")
st = {"clock": [], "imu": 0, "scan": 0, "scan_n": 0, "gnss": 0, "baro": 0, "odom_twist_cov": None, "det": 0,
      "tf": set(), "status": None, "metrics": None, "viz": set(), "srv": {}}
def cnt(k):
    def f(m): st[k] += 1
    return f
SD = qos_profile_sensor_data
n.create_subscription(Clock, "/clock", lambda m: st["clock"].append(m.clock.sec + m.clock.nanosec * 1e-9), 10)
n.create_subscription(Imu, "/scout_0/imu", cnt("imu"), SD)
def on_scan(m): st["scan"] += 1; st["scan_n"] = len(m.ranges)
n.create_subscription(LaserScan, "/harvester_0/scan", on_scan, SD)
n.create_subscription(NavSatFix, "/harvester_0/gnss", cnt("gnss"), SD)
n.create_subscription(Altitude, "/scout_0/baro", cnt("baro"), SD)
n.create_subscription(FruitDetections, "/harvester_0/camera/detections", cnt("det"), 10)
def on_odom(m): st["odom_twist_cov"] = float(m.twist.covariance[0])
n.create_subscription(Odometry, "/harvester_0/odom", on_odom, SD)
def on_tf(m):
    for t in m.transforms: st["tf"].add(t.header.frame_id + ">" + t.child_frame_id)
n.create_subscription(TFMessage, "/tf", on_tf, 100)
def on_status(m):
    st["status"] = {r.robot_id: {"kind": r.kind, "pose": list(r.pose), "est": list(r.pose_est),
                                 "cov0": r.pose_cov[0], "estop": bool(r.estopped), "brain": r.brain}
                    for r in m.robots}
n.create_subscription(FleetStatus, "/fleet/status", on_status, 10)
def on_metrics(m): st["metrics"] = dict(zip(m.keys, m.values))
n.create_subscription(FleetMetrics, "/fleet/metrics", on_metrics, 10)
def on_viz(name):
    def f(m): st["viz"].add(name) if m.markers else None
    return f
for v in ("robots", "fruit", "tasks", "detections"):
    n.create_subscription(MarkerArray, "/viz/" + v, on_viz(v), 10)
latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
estop = n.create_publisher(Bool, "/harvester_0/estop", latched)
cb = n.create_client(SetBrain, "/agsim/set_brain"); ca = n.create_client(SetAllocator, "/agsim/set_allocator")
print("READY", flush=True)
end = time.time() + DURATION; phase = 0; fut = None; last_n = 0; last_change = time.time()
while time.time() < end:
    rclpy.spin_once(n, timeout_sec=0.01)
    if len(st["clock"]) != last_n:
        last_n = len(st["clock"]); last_change = time.time()
    elif last_n and time.time() - last_change > 3.0:
        break
    if phase == 0 and len(st["clock"]) > 30 and cb.service_is_ready():
        fut = cb.call_async(SetBrain.Request(robot_id="scout_0", brain_type="bt", params_yaml="")); phase = 1
    elif phase == 1 and fut.done():
        st["srv"]["set_brain"] = [fut.result().success, fut.result().message]
        fut = ca.call_async(SetAllocator.Request(allocator="auction")); phase = 2
    elif phase == 2 and fut.done():
        st["srv"]["set_allocator"] = [fut.result().success, fut.result().message]
        estop.publish(Bool(data=True)); phase = 3
st["tf"] = sorted(st["tf"]); st["viz"] = sorted(st["viz"])
print(json.dumps(st), flush=True)
'''


def test_real_sim_over_ros():
    import numpy as np

    from agsim.ros.sim_node import add_services, build_sim
    sim, bus = build_sim({"scenario": SCENARIO,
                          "bus_yaml": "{domain_id: %d, node_name: agsim_real_live, clock_hz: 50, "
                                      "status_hz: 10, viz_hz: 2}" % DOMAIN})
    srvs = add_services(sim, bus)
    p = spawn_py("DURATION=45.0\n" + LISTENER, DOMAIN)
    try:
        assert type(sim).__module__ == "agsim.core.sim", "sim_node must build the REAL Simulation"
        t0 = time.time()
        while time.time() - t0 < 20:
            bus.spin_once(force=True)
            if (bus.node.count_subscribers("/fleet/status") and bus.node.count_subscribers("/scout_0/imu")
                    and bus.node.count_subscribers("/viz/detections")):
                break
            time.sleep(0.02)
        h = sim.robot_by_id["harvester_0"]
        x_stop = x_held = t_stop = None
        w0 = time.perf_counter()
        while time.perf_counter() - w0 < 12.0 and sim.t < 25.0:
            sim.step()
            if x_stop is None and bus.estopped("harvester_0"):
                x_stop = h.state.pose.position.copy()
                t_stop = sim.t
            if x_stop is not None and x_held is None and sim.t >= t_stop + 1.5:
                x_held = h.state.pose.position.copy()       # braking (<= ~1 s) is over
            ahead = sim.t / 2.0 - (time.perf_counter() - w0)     # ~2x real time
            if ahead > 0.002:
                bus.executor.spin_once(timeout_sec=min(ahead, 0.02))
        x_end, t_end = h.state.pose.position.copy(), sim.t
        res = result(p, 40)
    finally:
        kill(p)
        del srvs
        sim.close()
    clk = res["clock"]
    assert len(clk) > 50 and all(b >= a for a, b in zip(clk, clk[1:])) and abs(clk[-1] - t_end) < 1.0
    assert res["imu"] > 100 and res["baro"] > 20                        # 200 Hz / 50 Hz drone sensors
    assert res["scan"] > 10 and res["scan_n"] > 100 and res["gnss"] > 10
    assert res["odom_twist_cov"] is not None and res["odom_twist_cov"] > 0   # twist_cov converted
    for f in ("map>scout_0/odom", "scout_0/odom>scout_0/base_link", "map>harvester_0/odom"):
        assert f in res["tf"], res["tf"]
    st = res["status"]
    assert set(st) == {"scout_0", "picker_drone_0", "harvester_0"}
    assert st["scout_0"]["kind"] == "drone" and st["harvester_0"]["kind"] == "small_4w"
    # published estimate is the EKF output, not a copy of ground truth
    assert any(np.linalg.norm(np.subtract(s["pose"][:3], s["est"][:3])) > 1e-4 for s in st.values())
    assert all(s["cov0"] > 0 for s in st.values())
    assert res["metrics"] and res["metrics"]["fruit_total"] > 0
    assert {"robots", "fruit"} <= set(res["viz"]), res["viz"]
    # services reached the real sim
    assert res["srv"]["set_brain"][0], res["srv"]
    assert res["srv"]["set_allocator"][0], res["srv"]
    assert type(sim.brains["scout_0"]).__name__ != "FSMBrain"
    # e-stop from another process reached the real sim; the robot stayed put afterwards
    assert x_stop is not None, "e-stop never arrived"
    assert st["harvester_0"]["estop"]
    assert x_held is not None, "sim ended < 1.5 s after the e-stop"
    assert np.linalg.norm(x_held[:2] - x_stop[:2]) < 0.6, "no braking after e-stop"
    assert np.linalg.norm(x_end[:2] - x_held[:2]) < 0.02, ("robot moved while e-stopped", x_held, x_end)
    print(f"\n[real-live] sim {t_end:.1f}s, clock {len(clk)}, imu {res['imu']}, scan {res['scan']}, "
          f"viz {res['viz']}, det msgs {res['det']}")
