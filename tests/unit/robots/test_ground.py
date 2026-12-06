"""Ground vehicle oracle checks: skid-steer circle radius v/w, slip scaling,
Ackermann radius L/tan(delta), min turning radius, accel limits, terrain
following, IMU at rest / centripetal, collisions, power model."""
import math

import numpy as np
import pytest

from agsim.core.types import Twist
from agsim.robots import make_robot
from agsim.robots.base import Command
from tests.unit.robots.mockenv import MockEnv

G = 9.81
DT = 0.01


def fit_circle(xy):
    """Kasa algebraic least-squares circle fit -> (cx, cy, R). Independent of the model."""
    x, y = xy[:, 0], xy[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x * x + y * y
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = c[0] / 2, c[1] / 2
    return cx, cy, math.sqrt(c[2] + cx * cx + cy * cy)


def drive(r, env, cmd, n, record=None):
    r.apply_command(cmd)
    pts = []
    for _ in range(n):
        r.step(DT, env)
        if record is not None:
            pts.append(record(r))
    return np.array(pts)


@pytest.mark.parametrize("name", ["small_4w_arm", "tank_arm", "transport_cart"])
@pytest.mark.parametrize("v,w", [(0.6, 0.4), (0.5, -0.8), (-0.4, 0.3)])
def test_skid_circle_radius(name, v, w):
    r = make_robot(name, "g", 0, {"params": {"slip_lat": 0.0}})
    env = MockEnv()
    drive(r, env, Command(twist=Twist(vx=v, wz=w)), 300)          # transients
    xy = drive(r, env, Command(twist=Twist(vx=v, wz=w)), 1200, lambda r: r.state.pose.position[:2])
    _, _, R = fit_circle(xy)
    assert abs(R - abs(v / w)) / abs(v / w) < 1e-6
    s = r.params["slip_long"]
    assert abs(r.state.twist.vx - v * (1 - s)) < 1e-9
    assert abs(r.state.twist.wz - w * (1 - s)) < 1e-9


def test_skid_lateral_slip_radius_closed_form():
    r = make_robot("tank_arm", "g", 0)
    env = MockEnv()
    v, w = 0.8, 0.6
    drive(r, env, Command(twist=Twist(vx=v, wz=w)), 300)
    xy = drive(r, env, Command(twist=Twist(vx=v, wz=w)), 1200, lambda r: r.state.pose.position[:2])
    s, kl = r.params["slip_long"], r.params["slip_lat"]
    vx, wz = v * (1 - s), w * (1 - s)
    vy = -kl * vx * wz
    assert abs(fit_circle(xy)[2] - math.hypot(vx, vy) / wz) < 1e-6


def test_skid_track_saturation_preserves_curvature():
    r = make_robot("small_4w_arm", "g", 0, {"params": {"slip_lat": 0.0, "max_track_speed": 0.8}})
    env = MockEnv()
    drive(r, env, Command(twist=Twist(vx=1.0, wz=1.5)), 300)
    vl, vr = r.wheel_speeds
    assert max(abs(vl), abs(vr)) <= 0.8 + 1e-12
    assert abs(r.state.twist.vx / r.state.twist.wz - 1.0 / 1.5) < 1e-9


def test_skid_accel_limit():
    r = make_robot("small_4w_arm", "g", 0)
    env = MockEnv()
    vs = drive(r, env, Command(twist=Twist(vx=1.0)), 60, lambda r: r.state.twist.vx)
    a = np.diff(vs) / DT
    assert a.max() <= r.params["max_accel"] * (1 - r.params["slip_long"]) + 1e-6


@pytest.mark.parametrize("v,w", [(1.0, 0.2), (1.5, -0.3), (-0.8, 0.15)])
def test_ackermann_turning_radius(v, w):
    r = make_robot("large_4w_platform", "p", 0)
    env = MockEnv()
    L, lr = r.wb, r.lr
    rec = lambda r: np.array([r.state.pose.x - lr * math.cos(r.state.pose.yaw),  # noqa: E731
                              r.state.pose.y - lr * math.sin(r.state.pose.yaw),
                              r.state.pose.x, r.state.pose.y])
    drive(r, env, Command(twist=Twist(vx=v, wz=w)), 800)
    pts = drive(r, env, Command(twist=Twist(vx=v, wz=w)), 2000, rec)
    delta = math.atan(w * L / v)
    R_rear = L / math.tan(abs(delta))
    assert abs(r.delta - delta) < 1e-12
    assert abs(fit_circle(pts[:, :2])[2] - R_rear) / R_rear < 1e-6
    assert abs(fit_circle(pts[:, 2:])[2] - math.hypot(lr, R_rear)) / R_rear < 1e-6


def test_ackermann_min_turn_radius_and_steer_rate():
    r = make_robot("large_4w_platform", "p", 0)
    env = MockEnv()
    ds = drive(r, env, Command(twist=Twist(vx=1.0, wz=5.0)), 300, lambda r: r.delta)
    assert np.max(np.abs(np.diff(ds))) <= r.steer_rate * DT + 1e-12
    assert abs(r.delta - r.max_steer) < 1e-12
    rec = lambda r: np.array([r.state.pose.x - r.lr * math.cos(r.state.pose.yaw),  # noqa: E731
                              r.state.pose.y - r.lr * math.sin(r.state.pose.yaw)])
    pts = drive(r, env, Command(twist=Twist(vx=1.0, wz=5.0)), 2000, rec)
    assert abs(fit_circle(pts)[2] - r.spec.params["min_turn_radius"]) < 1e-6
    dl, dr = r.wheel_steer_angles()
    R = r.wb / math.tan(r.delta)
    assert abs(math.tan(dl) - r.wb / (R - r.track / 2)) < 1e-9 and dl > dr   # inner wheel steers more


def test_ackermann_accel_decel_limits():
    r = make_robot("large_4w_platform", "p", 0)
    env = MockEnv()
    vs = drive(r, env, Command(twist=Twist(vx=2.0)), 500, lambda r: r.v)
    assert np.max(np.diff(vs)) <= r.amax * DT + 1e-12 and abs(vs[-1] - 2.0) < 1e-9
    vs = drive(r, env, Command(twist=Twist(vx=0.0)), 200, lambda r: r.v)
    assert np.min(np.diff(vs)) >= -r.dmax * DT - 1e-12 and abs(vs[-1]) < 1e-9


@pytest.mark.parametrize("name", ["small_4w_arm", "tank_arm", "large_4w_platform"])
def test_imu_at_rest_flat_and_slope(name):
    r = make_robot(name, "g", 0)
    drive(r, MockEnv(), Command(), 5)
    np.testing.assert_allclose(r.state.accel_body, [0, 0, G], atol=1e-12)
    np.testing.assert_allclose(r.state.omega_body, 0, atol=1e-12)
    r = make_robot(name, "g", 0)
    env = MockEnv(slope=(0.1, 0.05))
    drive(r, env, Command(), 5)
    p = r.state.pose
    assert abs(p.z - 0.0) < 1e-12
    assert abs(p.pitch + math.atan(0.1)) < 1e-12          # nose up on an uphill +x slope
    assert abs(p.roll - math.atan(0.05)) < 1e-12          # left side higher -> positive roll
    assert abs(np.linalg.norm(r.state.accel_body) - G) < 1e-9
    np.testing.assert_allclose(r.state.accel_body, p.rotation_matrix().T @ [0, 0, G], atol=1e-12)


def test_imu_centripetal_on_circle():
    r = make_robot("small_4w_arm", "g", 0, {"params": {"slip_lat": 0.0}})
    env = MockEnv()
    drive(r, env, Command(twist=Twist(vx=0.8, wz=0.5)), 400)
    vx, wz = r.state.twist.vx, r.state.twist.wz
    np.testing.assert_allclose(r.state.accel_body, [0, vx * wz, G], atol=2e-3)


def test_terrain_following_z():
    r = make_robot("tank_arm", "g", 0)
    env = MockEnv(slope=(0.05, 0.0))
    drive(r, env, Command(twist=Twist(vx=1.0)), 500)
    assert abs(r.state.pose.z - 0.05 * r.state.pose.x) < 1e-12


def test_collision_with_trunk_and_robot():
    env = MockEnv(capsules=[((4.0, 0.0, 0.0), (4.0, 0.0, 3.0), 0.12)])
    r = make_robot("small_4w_arm", "g", 0)
    drive(r, env, Command(twist=Twist(vx=1.0)), 800)
    assert r.state.collided and r.state.twist.vx == 0.0
    front = r.col_offsets.max() + r.collision_radius        # nose of the collision shape
    assert 4.0 - 0.12 - front - 0.02 < r.state.pose.x < 4.0 - 0.12 - front + 1e-9
    assert [e for e in env.events if e["type"] == "collision"][0]["with"].startswith("capsule")
    # backing away is allowed and clears the flag
    drive(r, env, Command(twist=Twist(vx=-0.5)), 100)
    assert not r.state.collided
    env2 = MockEnv()
    a = make_robot("small_4w_arm", "a", 0)
    b = make_robot("transport_cart", "b", 1, {"pose": (3, 0, 0, 0, 0, 0)})
    for _ in range(500):
        a.apply_command(Command(twist=Twist(vx=1.0)))
        a.step(DT, env2)
        b.step(DT, env2)
    gap = (3.0 + b.col_offsets.min()) - (a.state.pose.x + a.col_offsets.max())
    rr = a.collision_radius + b.collision_radius
    assert a.state.collided and rr <= gap <= rr + 0.011      # stopped within one step (v dt) of contact


def test_power_model():
    r = make_robot("tank_arm", "g", 0, {"params": {"slip_lat": 0.0}})
    env = MockEnv()
    drive(r, env, Command(twist=Twist(vx=0.8, wz=0.3)), 300)
    P = r.params
    m = r.mass0
    expect = (P["rolling_resistance"] * m * G * r.vx + P["turn_resistance"] * m * G * P["track_length"] / 4 * r.wz) \
        / P["drive_efficiency"] + P["idle_power_w"]
    assert abs(r.power_w - expect) < 1e-6
    E0 = r.state.energy_used_j
    drive(r, env, Command(twist=Twist(vx=0.8, wz=0.3)), 100)
    assert abs(r.state.energy_used_j - E0 - expect * 1.0) < 1e-6


class _BumpyEnv(MockEnv):
    """Sinusoidal 4 cm terrain so roll/pitch change while the robot turns."""

    def terrain_height(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        return 0.04 * np.sin(2.1 * x) * np.cos(1.7 * y) + 0.02 * np.sin(3.3 * y + 0.5)


@pytest.mark.parametrize("name", ["small_4w_arm", "tank_arm"])
def test_omega_body_is_true_body_rate_on_rough_ground(name):
    """Regression (2026-12-06): omega_body was (droll, dpitch, dyaw) Euler-angle rates,
    which are not body rates once roll/pitch != 0; spinning on rough ground leaked
    -sin(pitch)*dyaw into wx and drove the EKF gyro bias / yaw off by > 30 deg.
    Oracle: integrating omega_body (R <- R Exp(w dt)) reproduces the attitude."""
    from scipy.spatial.transform import Rotation
    r = make_robot(name, "g", 0, {"pose": (0.3, 0.2, 0, 0, 0, 0)})
    env = _BumpyEnv()
    r.apply_command(Command(twist=Twist(vx=0.2, wz=1.0)))
    r.step(DT, env)
    R = r.state.pose.rotation_matrix()
    max_rate_err = 0.0
    for _ in range(300):
        r.step(DT, env)
        w = r.state.omega_body
        R = R @ Rotation.from_rotvec(np.asarray(w) * DT).as_matrix()
        max_rate_err = max(max_rate_err, float(np.linalg.norm(
            np.array([r.state.twist.wx, r.state.twist.wy, r.state.twist.wz]) - w)))
    err = Rotation.from_matrix(R.T @ r.state.pose.rotation_matrix()).magnitude()
    assert err < 1e-9, err
    assert max_rate_err < 1e-12            # twist angular == omega_body
