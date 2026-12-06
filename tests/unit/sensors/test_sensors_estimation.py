"""ES-EKF verification: Monte-Carlo NEES consistency (chi-square bounds),
convergence from large initial errors, long static numerical stability,
degraded-GNSS robustness. Truth = closed-form trajectories; measurements
come from the real sensor models (IMU, GNSS, wheel odometry, baro)."""
import math

import numpy as np
import pytest
from scipy import stats

from agsim.core.types import Pose
from agsim.sensors.common import so3_log
from agsim.sensors.estimation import Estimator
from agsim.sensors.gnss import GnssSensor
from agsim.sensors.imu import ImuSensor
from agsim.sensors.msgs import Header, NavSatMsg
from ekf_harness import circle_truth, nees, run
from sensor_fakes import FakeRobot

M = 10


@pytest.mark.parametrize("kind", ["small_4w", "drone"])
def test_nees_monte_carlo_within_chi2_bounds(kind):
    runs = [run(1000 + 17 * s, T=30.0, kind=kind)[0] for s in range(M)]
    lo, hi = stats.chi2.ppf([0.025, 0.975], 3 * M) / M
    for idx in ([0, 1, 2], [3, 4, 5], [6, 7, 8]):
        A = np.mean([nees(r, idx) for r in runs], axis=0)      # MC-average NEES per time
        assert A.mean() < hi, (kind, idx, A.mean())            # never overconfident on average
        assert np.mean(A < hi) > 0.9, (kind, idx)
        if idx == [0, 1, 2]:
            # position: two-sided chi-square band (Bar-Shalom NEES test)
            assert np.mean((A > lo) & (A < hi)) > 0.75, (kind, A.mean())
        else:
            # velocity / attitude are conservative by design (non-holonomic sigma 0.05 m/s
            # vs. exactly-planar truth, AHRS-yaw covariance floor): bounded below loosely
            assert A.mean() > 1.0, (kind, idx, A.mean())


def test_convergence_from_large_initial_error():
    robot = FakeRobot()
    imu = ImuSensor({"preset": "adis16470", "rate_hz": 100}, rng=np.random.default_rng(1))
    g = GnssSensor({"sky_view": 1.0}, rng=np.random.default_rng(2))          # RTK fixed
    est = Estimator({}, robot.spec)
    P0 = np.diag([3.0] * 3 + [1.0] * 3 + [0.05, 0.05, 0.4]) ** 2
    est.reset(Pose(3.0, -2.0, 0.5, 0.03, -0.03, 0.35), cov=P0)
    assert np.linalg.norm(est.p - circle_truth(0.0)[0]) > 3.0
    errs = []
    for k in range(4001):
        t = k * 0.01
        p, v, R, a, w = circle_truth(t)
        robot.set_kinematics(p, v, R, a, w)
        for s in (imu, g):
            if s.due(t):
                est.on_msg(s.name, s.update(t, robot, None))
        if k % 100 == 0:
            errs.append((np.linalg.norm(p - est.p), np.degrees(np.linalg.norm(so3_log(est.R.T @ R)))))
    errs = np.array(errs)
    assert errs[-10:, 0].max() < 0.05            # position converged to RTK level
    assert errs[-10:, 1].max() < 2.0             # attitude incl. yaw (observable while turning)


def test_static_long_run_numerically_stable():
    robot = FakeRobot()
    imu = ImuSensor({"preset": "bmi088", "rate_hz": 100}, rng=np.random.default_rng(3))
    g = GnssSensor({"sky_view": 1.0}, rng=np.random.default_rng(4))
    est = Estimator({"imu_preset": "bmi088"}, robot.spec)
    est.reset(Pose())
    for k in range(15000):                       # 150 s at 100 Hz
        t = k * 0.01
        for s in (imu, g):
            if s.due(t):
                est.on_msg(s.name, s.update(t, robot, None))
    P = est.P
    assert np.all(np.isfinite(P)) and np.allclose(P, P.T)
    assert np.linalg.eigvalsh(P).min() > 0
    assert np.linalg.norm(est.p) < 0.05
    assert np.linalg.norm(est.v) < 0.05
    c = est.cov
    assert c.shape == (6, 6) and np.all(np.diag(c) > 0)
    tw = est.twist_est
    assert abs(tw.vx) < 0.05 and abs(tw.wz) < 0.01


def test_gnss_outlier_gated_and_dropout_survived():
    out, est = run(7, T=20.0, kind="small_4w", gnss_cfg={"sky_view": 1.0})
    n_rej = est.n_updates["gnss_rejected"]
    # inject a 50 m outlier: must be rejected, estimate unaffected
    p_before = est.p.copy()
    bad = NavSatMsg(Header(20.0, "gnss"), 0, 0, 0, est.p + 50.0, np.eye(3) * 1e-4, 4)
    est.on_msg("gnss", bad)
    assert est.n_updates["gnss_rejected"] == n_rej + 1
    assert np.allclose(est.p, p_before)
    # no-fix messages are ignored
    est.on_msg("gnss", NavSatMsg(Header(20.1, "gnss"), math.nan, math.nan, math.nan,
                                 np.full(3, np.nan), np.eye(3) * 1e6, 0))
    assert np.all(np.isfinite(est.p))


def test_correlated_canopy_gnss_errors_bounded():
    """Default (time-correlated) float-RTK errors: no divergence, error ~ GNSS level."""
    out, est = run(11, T=40.0, kind="small_4w", gnss_cfg={"time_correlated": True, "sky_view": 0.65})
    e = np.array([np.linalg.norm(x[1][:2]) for x in out])
    assert np.all(np.isfinite(e)) and e.max() < 1.5


def test_odometry_only_fallback_without_imu():
    from agsim.sensors.odometry import WheelOdometry
    robot = FakeRobot()
    odo = WheelOdometry({"ideal": True})
    est = Estimator({}, robot.spec)
    est.reset(Pose())
    for k in range(1001):
        t = k * 0.01
        p, v, R, a, w = circle_truth(t)
        robot.set_kinematics(p, v, R, a, w)
        if odo.due(t):
            est.on_msg("odom", odo.update(t, robot))
    assert np.linalg.norm(est.p - p) < 0.1


def test_baro_bias_does_not_pull_altitude_under_float_rtk():
    """Regression B19 (2026-12-06): the barometer (0.5 m Gauss-Markov bias) was fused
    as absolute altitude; once GNSS dropped from RTK fixed to float, z followed the
    baro bias (0.8 m error on a drone under the canopy). The bias is now estimated while
    RTK pins z, so after the drop z stays near truth."""
    from ekf_harness import Barometer
    rng_seed = 5
    robot = FakeRobot(kind="drone")
    imu = ImuSensor({"preset": "bmi088", "rate_hz": 100}, rng=np.random.default_rng(rng_seed))
    g = GnssSensor({"sky_view": 1.0}, rng=np.random.default_rng(rng_seed + 1))
    baro = Barometer({"bias_sigma": 0.0}, rng=np.random.default_rng(rng_seed + 2))
    baro.gm.step = lambda dt: np.array([0.7])                         # constant 0.7 m bias
    est = Estimator({"imu_preset": "bmi088"}, robot.spec)
    from ekf_harness import drone_truth
    p, v, R, a, w = drone_truth(0.0)
    robot.set_kinematics(p, v, R, a, w)
    est.reset(robot.state.pose, vel=v)
    errs = []
    for k in range(6001):
        t = k * 0.01
        if t > 30.0:
            g.sky_override = 0.6                                       # canopy: RTK float
        p, v, R, a, w = drone_truth(t)
        robot.set_kinematics(p, v, R, a, w)
        for s in (imu, g, baro):
            if s.due(t):
                est.on_msg(s.name, s.update(t, robot, None))
        if t > 40.0 and k % 50 == 0:
            errs.append(abs(est.p[2] - p[2]))
    assert np.max(errs) < 0.35, np.max(errs)
