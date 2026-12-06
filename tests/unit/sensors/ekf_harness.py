"""Monte-Carlo harness: closed-form truth trajectories driving the real sensor
models into the Estimator (used by test_sensors_estimation.py)."""
from __future__ import annotations

import math

import numpy as np

from agsim.core.types import Pose
from agsim.sensors.common import so3_log
from agsim.sensors.estimation import Estimator
from agsim.sensors.gnss import GnssSensor
from agsim.sensors.imu import ImuSensor
from agsim.sensors.misc import Barometer
from agsim.sensors.odometry import WheelOdometry
from sensor_fakes import FakeRobot


def circle_truth(t, Rc=5.0, V=1.0):
    """Ground robot on a circle: returns p, v_world, R, a_world, omega_body."""
    w = V / Rc
    th = w * t
    p = np.array([Rc * math.sin(th), Rc * (1 - math.cos(th)), 0.0])
    v = np.array([V * math.cos(th), V * math.sin(th), 0.0])
    a = np.array([-V * w * math.sin(th), V * w * math.cos(th), 0.0])
    c, s = math.cos(th), math.sin(th)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return p, v, R, a, np.array([0, 0, w])


def drone_truth(t, A=3.0, f=0.05):
    """Drone: horizontal figure-8 with vertical oscillation, constant yaw rate."""
    w = 2 * math.pi * f
    p = np.array([A * math.sin(w * t), A * math.sin(2 * w * t) / 2, 3 + 0.5 * math.sin(w * t)])
    v = np.array([A * w * math.cos(w * t), A * w * math.cos(2 * w * t), 0.5 * w * math.cos(w * t)])
    a = np.array([-A * w * w * math.sin(w * t), -2 * A * w * w * math.sin(2 * w * t),
                  -0.5 * w * w * math.sin(w * t)])
    yaw = 0.1 * t
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return p, v, R, a, np.array([0, 0, 0.1])


def run(seed, T=30.0, dt=0.01, kind="small_4w", est_cfg=None, gnss_cfg=None, sample_every=50,
        init_err=True):
    truth = circle_truth if kind != "drone" else drone_truth
    rng = np.random.default_rng(seed)
    robot = FakeRobot(kind=kind)
    preset = "bmi088" if kind == "drone" else "adis16470"
    imu = ImuSensor({"preset": preset, "rate_hz": 1 / dt}, rng=np.random.default_rng(seed + 1))
    g = GnssSensor(dict({"sky_view": 0.65, "time_correlated": False}, **(gnss_cfg or {})),
                   rng=np.random.default_rng(seed + 2))
    sensors = [imu, g]
    if kind == "drone":
        sensors.append(Barometer({"bias_sigma": 0.0}, rng=np.random.default_rng(seed + 3)))
    else:
        sensors.append(WheelOdometry({"preset": "skid_wheel"}, rng=np.random.default_rng(seed + 3)))
    gc = dict({"sky_view": 0.65, "time_correlated": False}, **(gnss_cfg or {}))
    # the estimator's noise model must match the sensor: white (uncorrelated) GNSS errors
    # need no correlation inflation of R
    base = {"imu_preset": preset}
    if not gc.get("time_correlated", True):
        base["gnss_corr_scale"] = 1.0
    if kind == "drone":
        base["baro_bias_sigma"] = 1e-3          # the harness barometer has bias_sigma 0
    est = Estimator(dict(base, **(est_cfg or {})), robot.spec)
    p, v, R, a, w = truth(0.0)
    robot.set_kinematics(p, v, R, a, w)
    # initial estimate drawn from the initial covariance
    est.reset(robot.state.pose, vel=v)
    if init_err:
        d = rng.standard_normal(15) * np.sqrt(np.diag(est.P))
        d[9:] = 0.0
        est._inject(d)
    out = []
    n = int(T / dt)
    for k in range(n + 1):
        t = k * dt
        p, v, R, a, w = truth(t)
        robot.set_kinematics(p, v, R, a, w)
        for s in sensors:
            if s.due(t):
                est.on_msg(s.name, s.update(t, robot, None))
        if k % sample_every == 0 and k > 0:
            e = np.r_[p - est.p, v - est.v, so3_log(est.R.T @ R)]
            P = est.P[:9, :9]
            out.append((t, e, P))
    return out, est


def nees(samples, idx):
    return np.array([e[idx] @ np.linalg.solve(P[np.ix_(idx, idx)], e[idx]) for _, e, P in samples])
