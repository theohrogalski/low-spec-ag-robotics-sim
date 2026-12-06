"""Factory: per-kind default suites, URDF frame mounting, overrides, registry,
estimator wiring; end-to-end with real robots when the robots package is built."""
import numpy as np
import pytest

from agsim.core.registry import available, build
from agsim.core.rng import RNGHub
from agsim.core.types import Pose
from agsim.sensors import build_estimator_for, build_sensors_for, default_sensor_cfgs
from agsim.sensors.factory import resolve_sensor_cfgs
from sensor_fakes import FakeEnv, FakeRobot, make_fruits

ALL = {"imu", "gnss", "wheel_odom", "lidar2d", "lidar3d", "rgbd_camera", "fruit_detector",
       "battery", "ft_sensor", "baro"}


def test_registry_complete():
    assert ALL <= set(available("sensor"))
    assert {"learned_model", "oracle"} <= set(available("detector"))


@pytest.mark.parametrize("kind,expect,absent", [
    ("drone", {"imu", "gnss", "baro", "battery", "camera", "detector"}, {"odom", "lidar"}),
    ("small_4w", {"imu", "gnss", "odom", "lidar", "battery", "camera", "detector"}, {"baro", "lidar3d"}),
    ("tank", {"odom"}, set()),
    ("large_4w", {"lidar3d"}, set()),
])
def test_default_suites(kind, expect, absent):
    cfgs = default_sensor_cfgs(kind)
    assert expect <= set(cfgs) and not (absent & set(cfgs))
    if kind == "tank":
        assert cfgs["odom"]["preset"] == "tracked"


def test_mount_from_urdf_frames_and_overrides():
    frames = {"camera_link": ((0.4, 0, 1.0), (0, 0.2, 0)),
              "camera_color_optical_frame": ((0.4, 0, 1.0), (-1.57, 0, -1.57)),
              "arm0_wrist_camera_link": ((0.9, 0, 1.2), (0, 0, 0)),
              "imu_link": ((0, 0, 0.3), (0, 0, 0)), "gnss_link": ((-0.3, 0.1, 0.8), (0, 0, 0)),
              "lidar_link": ((0.5, 0, 0.4), (0, 0, 0))}
    r = FakeRobot(kind="small_4w", frames=frames, n_arms=1)
    s = build_sensors_for(r, {"camera": {"render_images": True}, "battery": None,
                              "lidar": {"angle_increment_deg": 1.0}}, RNGHub(0), raycaster="numpy")
    assert "battery" not in s and "wrist_ft" in s
    assert np.allclose(s["camera"].mount.position, [0.4, 0, 1.0]) and s["camera"].mount.pitch == 0.2
    assert np.allclose(s["detector"].mount.position, [0.4, 0, 1.0])       # shares camera mount
    assert np.allclose(s["gnss"].mount.position, [-0.3, 0.1, 0.8])
    assert s["camera"].enabled and s["lidar"].angle_increment == pytest.approx(np.radians(1.0))
    assert s["lidar"].caster.backend == "numpy"
    est = build_estimator_for(r, s)
    assert np.allclose(est.gnss_lever, [-0.3, 0.1, 0.8])


def test_independent_deterministic_streams():
    r = FakeRobot()
    a = build_sensors_for(r, None, RNGHub(5))
    b = build_sensors_for(r, None, RNGHub(5))
    ma, mb = a["imu"].update(0, r), b["imu"].update(0, r)
    assert np.array_equal(ma.angular_velocity, mb.angular_velocity)
    assert not np.array_equal(a["imu"].b_on_g, a["gnss"].rng.standard_normal(3))


def test_rates_and_due():
    s = build_sensors_for(FakeRobot(kind="drone"), None, RNGHub(0))
    n = {k: 0 for k in s}
    for i in range(100):                      # 1 s at 100 Hz
        t = i * 0.01
        for k, v in s.items():
            n[k] += v.due(t)
    assert n["gnss"] == 10 and n["detector"] == 5 and n["baro"] == 50 and n["camera"] == 0
    assert n["imu"] == 100                    # 200 Hz IMU in a 100 Hz sim fires every step


def test_full_suite_updates_with_fakes():
    r = FakeRobot(kind="large_4w", n_arms=2)
    env = FakeEnv(fruits=make_fruits([[2.0, 0.0, 1.2]]), vis=np.ones(1))
    s = build_sensors_for(r, {"camera": {"render_images": True}}, RNGHub(0), raycaster="numpy")
    est = build_estimator_for(r, s)
    for name, sen in s.items():
        m = sen.update(0.0, r, env)
        assert m.header.stamp == 0.0 and isinstance(m, sen.msg_type)
        est.on_msg(name, m)
    assert np.all(np.isfinite(est.P))
    assert "camera/depth" in s["camera"].extra_msgs


def test_real_robots_if_available():
    names = set(available("robot"))
    if "small_4w_arm" not in names:
        pytest.skip("robots package not built")
    for rt in ("small_4w_arm", "drone_scout", "tank_arm", "large_4w_platform"):
        r = build("robot", {"type": rt}, robot_id="x", index=0)
        r.reset(Pose(0, 0, 2.0 if "drone" in rt else 0.0))
        cfgs = resolve_sensor_cfgs(r)
        if "camera_link" in r.spec.sensor_frames:
            assert np.allclose(cfgs["camera"]["mount_xyz"], r.spec.sensor_frames["camera_link"][0])
        s = build_sensors_for(r, None, RNGHub(1), raycaster="numpy")
        assert "imu" in s and "gnss" in s


def test_armed_robots_get_pick_detectors():
    """Regression B5 (2026-12-06): the only detector looked forward, so at pick time
    (arm working sideways into the canopy) the fruit was never in view and the visual
    servo ran blind. Armed ground robots get side detectors; drone pickers a wrist one."""
    from agsim.sensors.factory import default_sensor_cfgs
    g = default_sensor_cfgs("small_4w", n_arms=1)
    for side, sgn in (("left", 1), ("right", -1)):
        c = g[f"detector_{side}"]
        assert c["type"] == "fruit_detector" and c["topic"] == f"camera_{side}/detections"
        assert abs(c["mount_rpy"][2] - sgn * np.pi / 2) < 1e-9
    assert "detector_left" not in default_sensor_cfgs("small_4w", n_arms=0)
    d = default_sensor_cfgs("drone", n_arms=1)
    assert d["detector_wrist"]["parent_link"].endswith("wrist_camera_link")
