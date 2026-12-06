"""Property tests: dataclass -> ROS msg -> (serialize -> deserialize) -> dataclass == original.

The ROS message is pushed through the real rmw serializer (rclpy.serialization) so the
test also proves the wire format (array types, bounds) is valid, not just Python attrs.
"""
import math

import numpy as np
import pytest

pytestmark = pytest.mark.ros

from agsim.control.base import BrainEvent  # noqa: E402
from agsim.coordination.base import FruitBelief  # noqa: E402
from agsim.core.types import Task, Twist, rpy_to_quat  # noqa: E402
from agsim.robots.base import Command  # noqa: E402
from agsim.sensors.msgs import (BatteryMsg, DepthMsg, Detection, DetectionsMsg,  # noqa: E402
                                ForceTorqueMsg, Header, ImageMsg, ImuMsg, LaserScanMsg, NavSatMsg,
                                OdometryMsg, PointCloudMsg)

C = pytest.importorskip("agsim.ros.convert")
from rclpy.serialization import deserialize_message, serialize_message  # noqa: E402

RNG = np.random.default_rng(1234)
N_TRIALS = 25


def wire(m):
    """Serialize + deserialize through rmw (CDR)."""
    return deserialize_message(serialize_message(m), type(m))


def hdr(frame="base_link"):
    # stamps with ns resolution survive exactly (up to float rounding of 1e-9)
    return Header(float(RNG.integers(0, 10**6)) + float(RNG.integers(0, 10**9)) * 1e-9, frame)


def rand_cov(n):
    A = RNG.normal(size=(n, n))
    return A @ A.T


def assert_eq(a, b, path="", tol=1e-6):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        assert a.shape == b.shape, f"{path}: shape {a.shape} != {b.shape}"
        if a.dtype.kind in "fc" or b.dtype.kind in "fc":
            assert np.allclose(a, b, rtol=tol, atol=tol, equal_nan=True), f"{path} differs"
        else:
            assert np.array_equal(a, b), f"{path} differs"
    elif isinstance(a, float) or isinstance(b, float):
        if math.isinf(a) or math.isinf(b):
            assert a == b, path
        else:
            assert abs(a - b) <= tol * max(1.0, abs(a)), f"{path}: {a} != {b}"
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), f"{path}: len"
        for i, (x, y) in enumerate(zip(a, b)):
            assert_eq(x, y, f"{path}[{i}]", tol)
    elif isinstance(a, dict):
        assert set(a) == set(b), f"{path}: keys {set(a) ^ set(b)}"
        for k in a:
            assert_eq(a[k], b[k], f"{path}.{k}", tol)
    elif hasattr(a, "__dataclass_fields__"):
        assert type(a) is type(b), f"{path}: {type(a)} vs {type(b)}"
        for k in a.__dataclass_fields__:
            assert_eq(getattr(a, k), getattr(b, k), f"{path}.{k}", tol)
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


def roundtrip(obj, **kw):
    m = C.to_ros(obj)
    return C.from_ros(wire(m), **kw)


# ------------------------------------------------------------------ sensors
@pytest.mark.parametrize("trial", range(5))
def test_image_rgb(trial):
    h, w = RNG.integers(1, 120, size=2)
    img = ImageMsg(hdr("camera_link"), RNG.integers(0, 256, size=(h, w, 3), dtype=np.uint8),
                   np.array([[500.0, 0, w / 2], [0, 500.0, h / 2], [0, 0, 1]]))
    m = C.image_to_ros(img)
    assert m.encoding == "rgb8" and m.step == w * 3
    back = C.image_from_ros(wire(m), wire(C.camera_info_to_ros(img)))
    assert_eq(img, back)


def test_depth_with_nan():
    d = RNG.uniform(0.1, 10, size=(48, 64)).astype(np.float32)
    d[3, 4] = np.nan
    msg = DepthMsg(hdr("camera_link"), d, np.eye(3) * 400)
    m = C.image_to_ros(msg)
    assert m.encoding == "32FC1"
    assert_eq(msg, C.image_from_ros(wire(m), K=msg.K))


def test_image_640x480_fast():
    import time
    img = ImageMsg(hdr(), np.zeros((480, 640, 3), np.uint8), np.eye(3))
    t = time.perf_counter()
    for _ in range(20):
        back = C.image_from_ros(C.image_to_ros(img), K=img.K)
    dt = (time.perf_counter() - t) / 20
    assert back.data.shape == (480, 640, 3)
    assert dt < 0.01, f"VGA image round trip {dt*1e3:.2f} ms (no per-pixel python loops expected)"


@pytest.mark.parametrize("with_i", [True, False])
def test_pointcloud(with_i):
    for _ in range(N_TRIALS // 5):
        n = int(RNG.integers(0, 3000))
        pc = PointCloudMsg(hdr("lidar_link"), RNG.normal(size=(n, 3)).astype(np.float32),
                           RNG.uniform(0, 1, n).astype(np.float32) if with_i else None)
        assert_eq(pc, roundtrip(pc))


def test_pointcloud_100k_fast():
    import time
    pc = PointCloudMsg(hdr(), RNG.normal(size=(100_000, 3)).astype(np.float32),
                       np.ones(100_000, np.float32))
    t = time.perf_counter()
    back = C.pointcloud_from_ros(C.pointcloud_to_ros(pc))
    assert time.perf_counter() - t < 0.05
    assert_eq(pc, back)


def test_pointcloud_foreign_layout():
    """PointCloud2 from another producer: padded 32-byte points, intensity at offset 16."""
    from sensor_msgs.msg import PointCloud2, PointField
    n = 50
    raw = np.zeros((n, 8), np.float32)
    xyz = RNG.normal(size=(n, 3)).astype(np.float32)
    raw[:, 0:3] = xyz
    raw[:, 4] = 7.0
    f = [PointField(name=k, offset=o, datatype=7, count=1) for k, o in
         (("x", 0), ("y", 4), ("z", 8), ("intensity", 16))]
    pc = PointCloud2(height=1, width=n, fields=f, point_step=32, row_step=32 * n, is_dense=True)
    pc.data = raw.tobytes()
    back = C.pointcloud_from_ros(pc)
    assert np.allclose(back.points, xyz) and np.allclose(back.intensity, 7.0)


def test_laserscan():
    for i in range(N_TRIALS):
        n = int(RNG.integers(1, 1000))
        r = RNG.uniform(0.1, 30, n).astype(np.float32)
        r[RNG.random(n) < 0.1] = np.inf
        s = LaserScanMsg(hdr("lidar_link"), -1.5, 1.5, 3.0 / n, 0.1, 30.0, r,
                         RNG.uniform(0, 1, n).astype(np.float32) if i % 2 else None)
        assert_eq(s, roundtrip(s))


def test_imu():
    for _ in range(N_TRIALS):
        q = rpy_to_quat(*RNG.uniform(-1, 1, 3))
        m = ImuMsg(hdr("imu_link"), q, RNG.normal(size=3), RNG.normal(size=3), rand_cov(3),
                   rand_cov(3), rand_cov(3))
        assert_eq(m, roundtrip(m))


def test_navsat_full_roundtrip_with_enu_recompute():
    from agsim.sensors.gnss import LocalENU
    L = LocalENU()  # sensors team default origin == convert.GEO_ORIGIN
    for _ in range(N_TRIALS):
        enu = RNG.uniform(-500, 500, 3)
        lat, lon, alt = L.enu_to_geodetic(enu)
        m = NavSatMsg(hdr("gnss_link"), lat, lon, alt, enu, rand_cov(3),
                      int(RNG.choice([0, 1, 2, 4, 5])), int(RNG.integers(0, 40)))
        back = roundtrip(m)
        assert_eq(m, back, tol=1e-6)   # ENU recomputed: sub-micrometre agreement


def test_odometry():
    for _ in range(N_TRIALS):
        pose = np.concatenate([RNG.normal(size=3) * 10, RNG.uniform(-1.2, 1.2, 2), RNG.uniform(-3.1, 3.1, 1)])
        m = OdometryMsg(hdr("odom"), "base_link", pose, RNG.normal(size=6), rand_cov(6), rand_cov(6))
        back = roundtrip(m)
        assert_eq(m, back)
        np.testing.assert_allclose(back.twist_cov, m.twist_cov)   # twist covariance carried too


def test_altitude():
    from agsim.sensors.msgs import AltitudeMsg
    m = AltitudeMsg(hdr("base_link"), 12.34, 101178.5, 0.04)
    back = roundtrip(m)
    assert_eq(m, back, tol=1e-6)


def test_battery_wrench():
    b = BatteryMsg(hdr(), 0.73, 24.1, -3.2)
    assert_eq(b, roundtrip(b), tol=1e-6)
    w = ForceTorqueMsg(hdr("tool0"), RNG.normal(size=3), RNG.normal(size=3))
    assert_eq(w, roundtrip(w))


def test_detections():
    for _ in range(N_TRIALS // 2):
        dets = [Detection(int(RNG.integers(-1, 10000)), tuple(float(x) for x in RNG.uniform(0, 640, 4).astype(np.float32)),
                          float(np.float32(RNG.random())), RNG.normal(size=3), rand_cov(3),
                          float(np.float32(RNG.random())), float(np.float32(RNG.random())),
                          "fruit" if RNG.random() < .5 else "apple")
                for _ in range(int(RNG.integers(0, 20)))]
        m = DetectionsMsg(hdr("camera_link"), dets, RNG.normal(size=6))
        assert_eq(m, roundtrip(m))


# ------------------------------------------------------------------ control / coordination
def test_command_all_optional_combinations():
    for i in range(32):
        c = Command(twist=Twist(*RNG.normal(size=6)),
                    low_level=RNG.normal(size=4) if i & 1 else None, arm=int(RNG.integers(0, 3)),
                    ee_target=RNG.normal(size=3) if i & 2 else None,
                    joint_target=RNG.normal(size=6) if i & 4 else None,
                    tool=["open", "close", "pull", "release"][i % 4] if i & 8 else None,
                    pull_dir=RNG.normal(size=3) if i & 16 else None, pull_force=float(RNG.random()),
                    twist_torque=float(RNG.random()), target_fruit=int(RNG.integers(-1, 100)),
                    stop=bool(i & 1))
        assert_eq(c, roundtrip(c))


def _task(i):
    return Task(id=i, kind=str(RNG.choice(["scout_tree", "harvest_fruit", "goto"])),
                target=RNG.normal(size=3), tree_id=int(RNG.integers(-1, 90)),
                fruit_ids=[int(x) for x in RNG.integers(0, 10000, int(RNG.integers(0, 5)))],
                side=int(RNG.choice([-1, 0, 1])), priority=float(RNG.random()),
                deadline=float("inf") if i % 2 else float(RNG.random() * 100),
                assigned_to=None if i % 3 == 0 else f"r{i}", status="open",
                meta={"note": "x", "n": i, "lst": [1, 2]} if i % 2 else {})


def test_task_and_task_array():
    for i in range(N_TRIALS):
        t = _task(i)
        assert_eq(t, roundtrip(t))
    lst = [_task(i) for i in range(7)]
    assert_eq(lst, C.tasks_from_ros(wire(C.tasks_to_ros(lst))))
    # dict form fills assigned_to from key
    d = {"a": [Task(1, "goto")], "b": [Task(2, "goto"), Task(3, "unload")]}
    back = C.tasks_by_robot(C.tasks_from_ros(wire(C.to_ros(d))))
    assert [t.id for t in back["b"]] == [2, 3] and back["a"][0].assigned_to == "a"


def test_fruit_belief():
    for m in (0, 1, 257):
        b = FruitBelief(est_pos=RNG.normal(size=(m, 3)), cov=np.stack([rand_cov(3) for _ in range(m)]) if m else np.zeros((0, 3, 3)),
                        n_obs=RNG.integers(0, 50, m).astype(np.int32), last_seen=RNG.uniform(0, 600, m),
                        status=RNG.integers(0, 6, m).astype(np.int8),
                        ripeness=RNG.random(m).astype(np.float32), score=RNG.random(m).astype(np.float32),
                        tree_id=RNG.integers(-1, 96, m).astype(np.int32), gt_id=RNG.integers(-1, 10000, m).astype(np.int32),
                        attempts=RNG.integers(0, 3, m).astype(np.int32), best_visibility=RNG.random(m).astype(np.float32))
        assert_eq(b, roundtrip(b))


def test_belief_overallocated_sends_m_rows():
    class B:  # BeliefManager-like with capacity > m
        m = 2
        est_pos = np.arange(30.0).reshape(10, 3)
        cov = np.zeros((10, 3, 3)); n_obs = np.zeros(10, np.int32); last_seen = np.zeros(10)
        status = np.zeros(10, np.int8); ripeness = np.zeros(10, np.float32); score = np.zeros(10, np.float32)
        tree_id = np.zeros(10, np.int32); gt_id = np.zeros(10, np.int32); attempts = np.zeros(10, np.int32)
        best_visibility = np.zeros(10, np.float32)
    back = roundtrip(B())
    assert back.m == 2 and np.array_equal(back.est_pos, B.est_pos[:2])


def test_brain_event_and_world_event():
    e = BrainEvent(12.5, "harvester_0", "task_done", 42, {"picked": 3, "fruit_id": 17})
    back = roundtrip(e)
    assert_eq(e, back)
    w = {"t": 3.25, "kind": "fruit_dropped", "robot_id": "tank_0", "fruit": 99, "force": 12.0}
    m = C.to_ros(w)
    assert m.fruit_id == 99 and m.source == "world"
    bw = C.from_ros(wire(m))
    assert bw["kind"] == "fruit_dropped" and bw["fruit"] == 99 and bw["force"] == 12.0 and bw["t"] == 3.25


def test_metrics():
    md = {"picked": 12, "rate_per_h": 431.5, "ok": True, "per_robot": {"a": 1}}
    m = C.metrics_to_ros(md, 3.0)
    assert dict(zip(m.keys, m.values)) == {"picked": 12.0, "rate_per_h": 431.5, "ok": 1.0}
    assert C.from_ros(wire(m)) == md


def test_robot_status():
    from agsim.core.types import Pose
    r = {"id": "scout_0", "kind": "drone", "index": 3, "robot_type": "drone_scout",
         "pose": Pose(1, 2, 3, 0.1, 0.2, 0.3), "pose_est": np.arange(6.0), "pose_cov": rand_cov(6),
         "twist": Twist(1, 0, 0, 0, 0, 0.5), "twist_est": np.ones(6), "joint_pos": RNG.normal(size=5),
         "ee_pos": np.ones(3), "tool_state": "holding", "held_fruit": 5, "battery": 0.5, "payload": 2,
         "payload_capacity": 10, "status": "scanning", "brain": "fsm", "task": "scout #3",
         "collided": False, "estopped": True, "footprint_radius": 0.4, "height": 0.3, "max_speed": 5.0,
         "instruction": "pick ripe"}
    back = C.from_ros(wire(C.to_ros(r, 7.0)))
    assert back["t"] == 7.0
    assert np.allclose(back["pose"], [1, 2, 3, 0.1, 0.2, 0.3]) and np.allclose(back["pose_est"], np.arange(6))
    assert np.allclose(back["pose_cov"], r["pose_cov"]) and np.allclose(back["joint_pos"], r["joint_pos"])
    assert np.allclose(back["twist"], [1, 0, 0, 0, 0, 0.5])
    for k in ("id", "kind", "index", "robot_type", "tool_state", "held_fruit", "payload", "payload_capacity",
              "status", "brain", "task", "collided", "estopped", "instruction"):
        assert back[k] == r[k], k
    for k in ("battery", "footprint_radius", "height", "max_speed"):
        assert abs(back[k] - r[k]) < 1e-6


def test_clock_bool_string_twist():
    for t in RNG.uniform(0, 1e6, N_TRIALS):
        assert abs(C.from_ros(wire(C.clock_to_ros(t))) - t) <= 1e-9 * max(1, t) + 1e-9
    assert C.from_ros(wire(C.to_ros(True))) is True
    assert C.from_ros(wire(C.to_ros("<robot/>"))) == "<robot/>"
    tw = Twist(*RNG.normal(size=6))
    assert_eq(tw, roundtrip(tw))


def test_transform_matrix_roundtrip():
    from agsim.core.types import rpy_to_matrix
    for _ in range(N_TRIALS):
        T = np.eye(4)
        T[:3, :3] = rpy_to_matrix(*RNG.uniform(-3, 3, 3))
        T[:3, 3] = RNG.normal(size=3)
        back, parent, child, t = C.transform_from_ros(wire(C.transform_to_ros(T, "map", "r/base_link", 1.5)))
        assert np.allclose(back, T, atol=1e-9) and parent == "map" and child == "r/base_link" and t == 1.5


def test_every_dataclass_in_msgs_has_converter():
    """Oracle: every message dataclass in agsim.sensors.msgs (except helper types) is covered."""
    import dataclasses

    import agsim.sensors.msgs as M
    helpers = {"Header", "Detection"}
    for name in dir(M):
        obj = getattr(M, name)
        if isinstance(obj, type) and dataclasses.is_dataclass(obj) and obj.__module__ == M.__name__ \
                and name not in helpers:
            assert obj in C.PY_TO_ROS, f"{name} has no ROS converter"
