"""Multirotor oracle checks: hover thrust = m g, momentum-theory power, free fall
z = z0 - g t^2/2 (and accelerometer reads 0), torque-free spin conserves energy,
step response settles, wind tilt = atan(F_drag / m g), IMU at rest = +g z."""
import math

import numpy as np
import pytest

from agsim.core.types import Twist
from agsim.robots import make_robot
from agsim.robots.base import Command
from tests.unit.robots.mockenv import MockEnv

G = 9.81
DT = 0.01


def fly(name, z=10.0, params=None, env=None):
    env = env or MockEnv()
    r = make_robot(name, name, 0, {"pose": (0, 0, z, 0, 0, 0), "params": params or {}})
    return r, env


def run(r, env, n, cmd=None):
    if cmd is not None:
        r.apply_command(cmd)
    for _ in range(n):
        r.step(DT, env)


@pytest.mark.parametrize("name", ["drone_scout", "drone_picker"])
def test_hover_thrust_equals_weight_and_power(name):
    r, env = fly(name)
    run(r, env, 500, Command())
    T = float(r.mixer[0] @ r.f)
    assert abs(T / (r.mass0 * G) - 1.0) < 1e-3
    assert abs(r.state.pose.z - 10.0) < 0.02
    assert np.linalg.norm(r.v) < 1e-3
    # momentum theory: P = sum (mg/n)^1.5 / sqrt(2 rho A) / eta + avionics
    n = len(r.f)
    P = n * (r.mass0 * G / n) ** 1.5 / math.sqrt(2 * 1.225 * r.rotor_area[0]) / r.eff \
        + r.params["avionics_power_w"]
    assert abs(r.power_w - P) / P < 0.005
    # specific force while hovering = +g along body z
    np.testing.assert_allclose(r.state.accel_body, [0, 0, G], atol=0.01)


@pytest.mark.parametrize("name", ["drone_scout", "drone_picker"])
def test_free_fall_closed_form(name):
    r, env = fly(name, z=100.0, params={"drag_cda": 0.0, "drag_lin": 0.0})
    r.f[:] = 0.0
    cmd = Command(low_level=np.zeros(4))
    r.apply_command(cmd)
    r.step(DT, env)                 # first step decides airborne, rotors at 0 with low_level
    z0, v0 = r.p[2], r.v[2]
    for k in range(1, 201):
        r.step(DT, env)
        t = k * DT
        assert abs(r.p[2] - (z0 + v0 * t - 0.5 * G * t * t)) < 1e-9
        np.testing.assert_allclose(r.state.accel_body, 0.0, atol=1e-9)   # free fall: accelerometer reads 0


def test_torque_free_spin_conserves_energy():
    r, env = fly("drone_picker", z=1000.0, params={"drag_cda": 0.0, "drag_lin": 0.0})
    r.f[:] = 0.0
    r.apply_command(Command(low_level=np.zeros(4)))
    r.step(DT, env)
    # (a) principal-ish yaw spin: yaw advances w t, energy constant
    J = r.J
    r.w[:] = np.linalg.eigh(J)[1][:, 2] * 1.0          # principal axis closest to z
    E0 = 0.5 * r.w @ J @ r.w
    for _ in range(300):
        r.step(DT, env)
    E1 = 0.5 * r.w @ J @ r.w
    assert abs(E1 - E0) / E0 < 1e-9
    # (b) generic axis (precessing): energy and |L_world| within 0.5 % over 3 s
    r.w[:] = [0.6, -0.4, 1.0]
    E0 = 0.5 * r.w @ J @ r.w
    L0 = np.linalg.norm(r.R @ (J @ r.w))
    for _ in range(300):
        r.step(DT, env)
    assert abs(0.5 * r.w @ J @ r.w - E0) / E0 < 5e-3
    assert abs(np.linalg.norm(r.R @ (J @ r.w)) - L0) / L0 < 5e-3


@pytest.mark.parametrize("name", ["drone_scout", "drone_picker"])
def test_velocity_step_response(name):
    r, env = fly(name)
    run(r, env, 200, Command())
    vs = []
    r.apply_command(Command(twist=Twist(vx=2.0)))
    for _ in range(500):
        r.step(DT, env)
        vs.append(r.v[0])
    vs = np.array(vs)
    assert vs.max() < 2.0 * 1.10                  # overshoot < 10 %
    t90 = np.argmax(vs > 1.8) * DT
    assert 0.3 < t90 < 1.5                         # realistic lag, not instantaneous
    settle = (np.nonzero(np.abs(vs - 2.0) > 0.04)[0].max() + 1) * DT
    assert settle < 2.5
    assert abs(r.state.pose.z - 10.0) < 0.1        # altitude held


@pytest.mark.parametrize("name", ["drone_scout", "drone_picker"])
def test_yaw_rate_and_climb_tracking(name):
    r, env = fly(name)
    run(r, env, 400, Command(twist=Twist(wz=0.8)))
    assert abs(r.state.twist.wz - 0.8) < 0.02
    run(r, env, 300, Command(twist=Twist(vz=1.0)))
    assert abs(r.v[2] - 1.0) < 0.05


def test_wind_tilt_oracle():
    """Station keeping in constant wind: steady tilt = atan(F_drag(|w|) / m g)."""
    w = np.array([4.0, 0.0, 0.0])
    r, env = fly("drone_scout", env=MockEnv(wind=w))
    run(r, env, 1500, Command())
    assert np.linalg.norm(r.v) < 0.01
    Fd = (r.klin + 0.5 * r.rho * r.cda * 4.0) * 4.0
    tilt = math.acos(r.R[2, 2])
    assert abs(tilt - math.atan(Fd / (r.mass0 * G))) < 2e-3
    assert r.R[0, 2] < 0                            # thrust leans against the (+x) wind


def test_landed_imu_and_takeoff():
    r, env = fly("drone_scout", z=0.0)
    run(r, env, 10, Command())
    assert r.landed and abs(r.state.pose.z - r.gear) < 1e-9
    np.testing.assert_allclose(r.state.accel_body, [0, 0, G], atol=1e-9)
    run(r, env, 300, Command(twist=Twist(vz=1.0)))
    assert not r.landed and r.state.pose.z > 1.0
    run(r, env, 2000, Command(twist=Twist(vz=-1.0)))
    assert r.landed and abs(r.state.pose.z - r.gear) < 1e-9


def test_battery_energy_and_empty_battery_lands():
    r, env = fly("drone_scout", z=5.0)
    run(r, env, 100, Command())
    E = r.state.energy_used_j
    P = r.power_w
    run(r, env, 100)
    assert abs((r.state.energy_used_j - E) - P * 1.0) / (P * 1.0) < 0.01
    assert r.state.battery < 1.0
    r._stored_j = 0.0                                    # drain the battery
    run(r, env, 1500, Command(twist=Twist(vz=1.0)))      # commands ignored, forced descent
    assert r.state.battery == 0.0 and r.landed


def test_collision_with_trunk_stops_drone():
    env = MockEnv(capsules=[((5.0, 0.0, 0.0), (5.0, 0.0, 4.0), 0.1)])
    r, env = fly("drone_scout", z=2.0, env=env)
    run(r, env, 600, Command(twist=Twist(vx=2.0)))
    assert r.state.collided
    assert r.state.pose.x < 5.0 - 0.1 - r.collision_radius + 0.05
    assert any(e["type"] == "collision" for e in env.events)


def test_drone_drone_collision():
    env = MockEnv()
    a = make_robot("drone_scout", "a", 0, {"pose": (0, 0, 3, 0, 0, 0)})
    b = make_robot("drone_scout", "b", 1, {"pose": (3, 0, 3, 0, 0, 0)})
    a.apply_command(Command(twist=Twist(vx=1.5)))
    b.apply_command(Command())
    for _ in range(400):
        a.step(DT, env)
        b.step(DT, env)
    assert a.state.collided
    assert np.hypot(*(a.p[:2] - b.p[:2])) >= 2 * a.collision_radius - 0.05


def test_gimbal_keeps_camera_level():
    r, env = fly("drone_scout")
    run(r, env, 100, Command(twist=Twist(vx=4.0)))   # accelerating -> body pitched
    assert abs(r.state.pose.pitch) > 0.05
    T = r.link_transforms()["camera_link"]
    # camera x axis horizontal (default gimbal pitch 0) and camera y axis horizontal (no roll)
    assert abs(T[2, 0]) < 1e-6 and abs(T[2, 1]) < 1e-6


@pytest.mark.parametrize("name", ["drone_scout", "drone_picker"])
def test_twist_linear_is_body_frame(name):
    """REP-103: state.twist linear velocity is expressed in base_link (body) frame:
    twist_lin == R^T v_world. Fly north (world +y) with yaw pi/2 -> body vx ~ +speed."""
    r, env = fly(name)
    for k in range(600):
        if k % 5 == 0:   # 20 Hz yaw P-loop to pi/2 while flying world +y
            r.apply_command(Command(twist=Twist(vy=2.0, wz=float(np.clip(1.0 * (math.pi / 2 - r.state.pose.yaw),
                                                                           -1.0, 1.0)))))
        r.step(DT, env)
    R = r.state.pose.rotation_matrix()
    tw = r.state.twist
    np.testing.assert_allclose([tw.vx, tw.vy, tw.vz], R.T @ r.v, atol=1e-9)
    assert abs(r.state.pose.yaw - math.pi / 2) < 0.1
    assert tw.vx > 1.5 and abs(tw.vy) < 0.3


@pytest.mark.parametrize("name", ["drone_scout", "drone_picker"])
def test_outer_yaw_loop_stable(name):
    """Regression (2026-12-06): with a 0.5 rad yaw set-point anti-windup the picker's
    yaw (yaw-last allocation saturates) overshot ~80 % and a 20 Hz outer yaw P-loop
    (k = 1 .. 1.5, as used by goto/pick skills) limit-cycled +-0.6 rad, so drones never
    settled on scan/pick poses. Now: no limit cycle, overshoot < 0.05 rad."""
    for k in (1.0, 1.5):
        r, env = fly(name, z=3.0)
        run(r, env, 100, Command())
        ys = []
        for i in range(800):
            if i % 5 == 0:
                e = math.remainder(1.5 - r.state.pose.yaw, 2 * math.pi)
                r.apply_command(Command(twist=Twist(wz=float(np.clip(k * e, -r.spec.max_yaw_rate,
                                                                    r.spec.max_yaw_rate)))))
            r.step(DT, env)
            ys.append(r.state.pose.yaw)
        ys = np.array(ys)
        assert ys.max() - 1.5 < 0.05
        assert np.ptp(ys[-200:]) < 0.02


def test_imu_feels_collision_stop():
    """Regression (2026-12-06): the collision gate zeroed the velocity but reported a
    steady-hover specific force, so an INS integrating accel_body kept flying through
    the obstacle (EKF then rejected every GNSS fix). Oracle: strapdown integration of
    v += (R f - g e3) dt reproduces the true velocity across the impact."""
    env = MockEnv(capsules=[((3.0, 0.0, 0.0), (3.0, 0.0, 4.0), 0.1)])
    r, env = fly("drone_scout", z=2.0, env=env)
    run(r, env, 50, Command())
    v_ins = r.v.copy()
    hit = False
    r.apply_command(Command(twist=Twist(vx=2.0)))
    for _ in range(300):
        r.step(DT, env)
        R = r.state.pose.rotation_matrix()
        v_ins = v_ins + (R @ r.state.accel_body - np.array([0, 0, G])) * DT
        hit |= r.state.collided
    assert hit
    np.testing.assert_allclose(v_ins, r.v, atol=0.05)
