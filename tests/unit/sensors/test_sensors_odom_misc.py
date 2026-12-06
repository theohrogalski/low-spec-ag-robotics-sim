"""Wheel odometry, battery, F/T, barometer verification."""
import math

import numpy as np
import pytest

from agsim.core.types import Pose, Twist
from agsim.sensors.common import GRAVITY
from agsim.sensors.misc import Barometer, BatterySensor, ForceTorqueSensor, isa_pressure, li_ion_ocv
from agsim.sensors.odometry import WheelOdometry, preset_for_kind
from sensor_fakes import FakeEnv, FakeRobot, make_fruits


def _drive_circle(odom, T=60.0, v=1.0, w=0.2, dt=0.02, robot=None):
    r = robot or FakeRobot()
    x = y = yaw = 0.0
    for k in range(int(T / dt) + 1):
        t = k * dt
        r.state.pose = Pose(x, y, 0, 0, 0, yaw)
        r.state.twist = Twist(v, 0, 0, 0, 0, w)
        m = odom.update(t, r)
        x += v * math.cos(yaw + 0.5 * w * dt) * dt
        y += v * math.sin(yaw + 0.5 * w * dt) * dt
        yaw += w * dt
    return m, np.array([x - v * math.cos(yaw - w * dt) * dt * 0, y]), r


def test_ideal_odometry_integrates_exactly():
    o = WheelOdometry({"ideal": True, "rate_hz": 50})
    m, _, r = _drive_circle(o)
    p = r.state.pose
    assert m.pose[0] == pytest.approx(p.x, abs=1e-6) and m.pose[1] == pytest.approx(p.y, abs=1e-6)
    assert m.twist[0] == 1.0 and m.twist[5] == 0.2 and m.twist[1] == 0.0


def test_tracked_worse_than_wheeled_monte_carlo():
    def drift(preset):
        errs = []
        for s in range(30):
            o = WheelOdometry({"preset": preset}, rng=np.random.default_rng(s))
            m, _, r = _drive_circle(o, T=30.0)
            errs.append(math.hypot(m.pose[0] - r.state.pose.x, m.pose[1] - r.state.pose.y))
        return np.sqrt(np.mean(np.square(errs)))
    dw, dt_ = drift("skid_wheel"), drift("tracked")
    assert dt_ > 1.5 * dw
    assert dw < 0.1 * 30.0          # < 10 % of distance travelled


def test_twist_error_statistics_straight():
    o = WheelOdometry({"preset": "skid_wheel"}, rng=np.random.default_rng(1))
    r = FakeRobot(); r.state.twist = Twist(1.0, 0, 0, 0, 0, 0)
    v = np.array([o.update(k * 0.02, r).twist[0] for k in range(3000)])
    assert v.mean() == pytest.approx(1.0 + o.k_v, abs=4 * 0.0102 / math.sqrt(3000) + 1e-3)
    # slip proxy = 0 (no lateral, no turn) -> noise = n_v
    assert v.std() == pytest.approx(o.n_v, rel=0.1)


def test_slip_increases_noise():
    o = WheelOdometry({"preset": "tracked"}, rng=np.random.default_rng(2))
    r = FakeRobot(); r.state.twist = Twist(1.0, 0.3, 0, 0, 0, 0)
    v = np.array([o.update(k * 0.02, r).twist[0] for k in range(2000)])
    assert v.std() > 3 * o.n_v


def test_preset_for_kind():
    assert preset_for_kind("tank") == "tracked"
    assert preset_for_kind("large_4w") == "ackermann"
    assert preset_for_kind("small_4w") == "skid_wheel"


def test_battery_ocv_and_current():
    assert float(li_ion_ocv(1.0)) == pytest.approx(4.10, abs=0.01)
    assert float(li_ion_ocv(0.0)) == pytest.approx(2.65, abs=0.02)
    assert np.all(np.diff(li_ion_ocv(np.linspace(0, 1, 50))) > 0)
    b = BatterySensor({"n_cells": 6, "r_pack": 0.0}, rng=np.random.default_rng(0))
    r = FakeRobot(); r.state.battery = 0.5
    b.update(0.0, r)
    r.state.energy_used_j = 300.0                       # 300 W for 1 s
    m = b.update(1.0, r)
    V = 6 * float(li_ion_ocv(0.5))
    assert m.current == pytest.approx(300 / V, rel=0.05)
    assert m.voltage == pytest.approx(V, abs=0.05)
    assert abs(m.percentage - 0.5) < 0.05


def test_ft_held_fruit_and_pull():
    env = FakeEnv(fruits=make_fruits([[0, 0, 1.0]]))
    r = FakeRobot(); r.state.held_fruit = 0
    ft = ForceTorqueSensor({"force_noise": 0.0, "torque_noise": 0.0}, rng=np.random.default_rng(0))
    ft.gm_f.sigma[:] = 0; ft.gm_f.x[:] = 0; ft.gm_f.tau = ft.gm_f.tau
    f = ft.update(0.0, r, env).force
    assert f == pytest.approx([0, 0, -0.2 * GRAVITY], abs=1e-9)
    r.state.held_fruit = -1
    r.command.tool = "pull"; r.command.pull_dir = np.array([1.0, 0, 0]); r.command.pull_force = 15.0
    f = ft.update(0.01, r, env).force
    assert f == pytest.approx([-15, 0, 0], abs=1e-9)
    F = np.array([ForceTorqueSensor({}, rng=np.random.default_rng(1)).update(0, FakeRobot(), env).force
                  for _ in range(1)])
    assert np.all(np.abs(F) < 2.0)


def test_baro_statistics_and_isa():
    assert isa_pressure(0.0) == pytest.approx(101325.0)
    assert isa_pressure(1000.0) == pytest.approx(89874.6, rel=1e-4)       # ISA table
    alts = []
    for s in range(400):
        b = Barometer({}, rng=np.random.default_rng(s))
        alts.append(b.update(0.0, FakeRobot(pose=Pose(0, 0, 5.0))).altitude - 5.0)
    alts = np.array(alts)
    sd = math.hypot(0.10, 0.5)
    assert alts.mean() == pytest.approx(0, abs=4 * sd / 20)
    assert alts.std() == pytest.approx(sd, rel=0.15)
