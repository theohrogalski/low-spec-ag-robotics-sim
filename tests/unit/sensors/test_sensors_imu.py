"""IMU verification: Allan deviation vs datasheet ARW / bias instability, gravity,
lever arm, AHRS behaviour, determinism."""
import math

import numpy as np
import pytest

from agsim.core.types import Pose
from agsim.sensors.common import GRAVITY, quat_to_matrix
from agsim.sensors.imu import IMU_PRESETS, ImuSensor, allan_deviation
from sensor_fakes import FakeRobot


def _static(preset, rate, n, seed=1, **kw):
    r = FakeRobot()
    s = ImuSensor(dict(preset=preset, rate_hz=rate, magnetometer=False, **kw), rng=np.random.default_rng(seed))
    dt = 1.0 / rate
    W = np.empty((n, 3)); A = np.empty((n, 3))
    for k in range(n):
        m = s.update(k * dt, r, None)
        W[k] = m.angular_velocity; A[k] = m.linear_acceleration
    return W, A, dt


def test_allan_arw_vrw_at_1s():
    """ADEV(tau=1 s) == noise density (ARW / VRW), BMI088 (white noise dominated)."""
    p = IMU_PRESETS["bmi088"]
    W, A, dt = _static("bmi088", 200.0, 40000)
    adg = np.mean([allan_deviation(W[:, i], dt, np.array([1.0]))[0] for i in range(3)])
    ada = np.mean([allan_deviation(A[:, i], dt, np.array([1.0]))[0] for i in range(3)])
    # 200 s of data: ~5 % relative std of the ADEV estimate at tau = 1 s (3-axis mean)
    assert adg == pytest.approx(p["gyro_noise_density"], rel=0.10)
    assert ada == pytest.approx(p["accel_noise_density"], rel=0.10)


def test_allan_bias_instability_floor():
    """ADIS16470: Allan deviation plateau over 30..300 s == in-run bias stability."""
    p = IMU_PRESETS["adis16470"]
    W, A, dt = _static("adis16470", 2.0, 80000, seed=3, bits=32)
    taus = np.array([30.0, 100.0, 300.0])
    g = np.mean([allan_deviation(W[:, i], dt, taus) for i in range(3)], axis=0)
    a = np.mean([allan_deviation(A[:, i], dt, taus) for i in range(3)], axis=0)
    ratio_g = g / p["gyro_bias_instability"]
    ratio_a = a / p["accel_bias_instability"]
    assert np.all((ratio_g > 0.8) & (ratio_g < 1.3)), ratio_g
    assert np.all((ratio_a > 0.8) & (ratio_a < 1.4)), ratio_a


def test_gravity_and_tilt_specific_force():
    r = FakeRobot(pose=Pose(0, 0, 0, 0.2, -0.1, 1.0))
    R = r.state.pose.rotation_matrix()
    r.state.accel_body = R.T @ np.array([0, 0, GRAVITY])
    s = ImuSensor({"preset": "adis16470"}, rng=np.random.default_rng(0))
    A = np.array([s.update(k * 0.005, r).linear_acceleration for k in range(400)])
    expect = R.T @ np.array([0, 0, GRAVITY])
    # turn-on bias 2 mg 1-sigma + scale 0.1 % -> 4-sigma bound
    assert np.allclose(A.mean(0), expect, atol=4 * 2e-3 * GRAVITY + 0.004 * GRAVITY)


def test_accel_without_gravity_flag():
    r = FakeRobot()
    r.state.accel_body = np.zeros(3)
    s = ImuSensor({"ideal": True, "accel_includes_gravity": False})
    m = s.update(0.0, r)
    assert np.allclose(m.linear_acceleration, [0, 0, GRAVITY])


def test_lever_arm_centripetal():
    r = FakeRobot()
    w = 2.0
    r.state.omega_body = np.array([0, 0, w])
    s = ImuSensor({"ideal": True}, mount_xyz=(0.5, 0, 0))
    s.update(0.0, r); m = s.update(0.005, r)
    assert m.linear_acceleration[0] == pytest.approx(-w * w * 0.5, abs=1e-9)
    assert m.linear_acceleration[2] == pytest.approx(GRAVITY)


def test_mount_rotation():
    r = FakeRobot()
    r.state.omega_body = np.array([0.1, 0.0, 0.0])
    s = ImuSensor({"ideal": True}, mount_rpy=(0, 0, math.pi / 2))   # imu x = body y
    m = s.update(0.0, r)
    assert np.allclose(m.angular_velocity, [0, -0.1, 0], atol=1e-12)


def _ang_err(q, R_true):
    D = quat_to_matrix(q).T @ R_true
    return math.degrees(math.acos(max(-1, min(1, (np.trace(D) - 1) / 2))))


def test_ahrs_static_errors_bounded():
    r = FakeRobot(pose=Pose(0, 0, 0, 0.05, 0.02, 0.7))
    R = r.state.pose.rotation_matrix()
    r.state.accel_body = R.T @ np.array([0, 0, GRAVITY])
    s = ImuSensor({"preset": "bmi088", "magnetometer": True}, rng=np.random.default_rng(5))
    errs = [_ang_err(s.update(k * 0.005, r).orientation, R) for k in range(6000)]
    assert max(errs[1000:]) < 8.0            # mag heading bias 2 deg 1-sigma (4-sigma bound)
    assert np.mean(errs[1000:]) < 4.0


def test_ahrs_yaw_drifts_without_mag_but_tilt_bounded():
    r = FakeRobot()
    s = ImuSensor({"preset": "bmi088", "magnetometer": False, "gyro_turn_on_bias": 0.5 * math.pi / 180},
                  rng=np.random.default_rng(6))
    for k in range(12000):                      # 60 s
        m = s.update(k * 0.005, r)
    Rm = quat_to_matrix(m.orientation)
    tilt = math.degrees(math.acos(min(1.0, Rm[2, 2])))
    yaw = math.degrees(math.atan2(Rm[1, 0], Rm[0, 0]))
    assert tilt < 1.0
    gz = s.b_on_g[2]
    assert abs(yaw) > 0.3 * abs(math.degrees(gz) * 60) - 1   # drift follows the gyro bias


def test_deterministic_under_seed():
    a = _static("bmi088", 200.0, 50, seed=9)[0]
    b = _static("bmi088", 200.0, 50, seed=9)[0]
    assert np.array_equal(a, b)
