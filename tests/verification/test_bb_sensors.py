"""Black-box statistical verification of sensor models (independent auditor).

Every expected value is computed here from the numbers stated in
docs/teams/sensors.md and the sensor module docstrings:

* GNSS: "Reported covariance = exact marginal covariance" -> over many
  independent receivers e^T C^-1 e ~ chi2(3); RTK fixed sigma_h = 0.010 m,
  vertical x1.5.
* RGB-D depth: sigma_z = z^2 * s / (f B), s = 0.08 px, f = 447 px, B = 0.05 m;
  depth is metres along optical z; 1 mm quantisation; ~1 % dropout.
* IMU (BMI088 preset): white noise density gyro 0.014 deg/s/sqrt(Hz), accel
  175 ug/sqrt(Hz); discrete sample std = N/sqrt(dt); 16-bit quantisation
  at the configured range; specific force +g on z at rest.
* Detector: p = p_max sig(k_v(v - v50)) sig(k_s log2(d_px/s50)) sig(k_i(L - L50))
  with p_max .97, v50 .35, k_v 10, s50 10 px @ 640 px input, k_s 2.5, L50 .15, k_i 15;
  occlusion bias toward the camera (1-v) U(0, 8 cm).
The scene is a minimal duck-typed environment written by the auditor, so
the detector's visibility input is controlled exactly.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from test_bb_physics import FlatEnv  # noqa: E402

from agsim.robots import make_robot  # noqa: E402
from agsim.sensors.camera import RgbdCamera, d435_depth_sigma  # noqa: E402
from agsim.sensors.detector import FruitDetectorSensor  # noqa: E402
from agsim.sensors.gnss import GnssSensor  # noqa: E402
from agsim.sensors.imu import ImuSensor  # noqa: E402
from agsim.world.base import FruitField  # noqa: E402

pytestmark = pytest.mark.verification


def _robot(pose=(0, 0, 0, 0, 0, 0)):
    r = make_robot("small_4w_arm", "s", 0, {"pose": pose})
    r.step(0.005, FlatEnv())  # populate accel_body (sensors.md: step before first update)
    return r


# ------------------------------------------------------------------ GNSS
def test_gnss_rtk_fixed_error_matches_reported_covariance():
    r = _robot((3.0, 4.0, 0, 0, 0, 0.3))
    env = FlatEnv()
    true = np.array([r.state.pose.x, r.state.pose.y, r.state.pose.z])
    rng_master = np.random.default_rng(12345)
    d2, errs, covs, fixes = [], [], [], []
    n_rx = 1500
    for k in range(n_rx):
        g = GnssSensor({"rate_hz": 10}, "gnss", (0, 0, 0), (0, 0, 0), np.random.default_rng(10_000 + k))
        n_up = int(rng_master.integers(5, 40))  # random sampling time per receiver
        for j in range(n_up):
            m = g.update(j * 0.1, r, env)
        e = np.asarray(m.enu) - true
        C = np.asarray(m.covariance)
        d2.append(float(e @ np.linalg.solve(C, e)))
        errs.append(e)
        covs.append(np.diag(C))
        fixes.append(m.fix_type)
    d2, errs, covs = np.array(d2), np.array(errs), np.array(covs)
    assert set(fixes) == {4}, "open sky must give RTK fixed (sensors.md)"
    # documented sigmas
    assert np.allclose(np.sqrt(covs[:, :2]), 0.010, rtol=1e-6)
    assert np.allclose(np.sqrt(covs[:, 2]), 0.015, rtol=1e-6)
    # chi-square(3) consistency
    assert stats.kstest(d2, "chi2", args=(3,)).pvalue > 1e-3
    se = np.sqrt(6.0 / n_rx)
    assert abs(d2.mean() - 3.0) < 4 * se * 1.0 + 0.05, d2.mean()
    # unbiased per axis, sample std matches 0.010 / 0.010 / 0.015
    assert np.all(np.abs(errs.mean(0)) < 4 * np.sqrt(covs.mean(0) / n_rx))
    sd = errs.std(0)
    assert sd == pytest.approx(np.array([0.010, 0.010, 0.015]), rel=0.08)
    # CEP: 50 % of horizontal errors within 1.1774 sigma
    frac = np.mean(np.linalg.norm(errs[:, :2], axis=1) < 1.1774 * 0.010)
    assert abs(frac - 0.5) < 4 * np.sqrt(0.25 / n_rx)


def test_gnss_message_geodesy_consistent():
    """lat/lon/alt is the geodetic position of the measured ENU point:
    small ENU offsets map to dlat = dN / M, dlon = dE / (N cos lat)."""
    r = _robot()
    env = FlatEnv()
    g = GnssSensor({"rate_hz": 10}, "gnss", (0, 0, 0), (0, 0, 0), np.random.default_rng(1))
    m0 = g.update(0.0, r, env)
    r2 = _robot((100.0, 50.0, 0, 0, 0, 0))
    g2 = GnssSensor({"rate_hz": 10}, "gnss", (0, 0, 0), (0, 0, 0), np.random.default_rng(1))
    m1 = g2.update(0.0, r2, env)
    a, e2 = 6378137.0, 6.69437999014e-3
    lat = np.radians(m0.latitude)
    M = a * (1 - e2) / (1 - e2 * np.sin(lat) ** 2) ** 1.5
    N = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    dE, dN = m1.enu[0] - m0.enu[0], m1.enu[1] - m0.enu[1]
    assert np.radians(m1.latitude - m0.latitude) * M == pytest.approx(dN, abs=0.01)
    assert np.radians(m1.longitude - m0.longitude) * N * np.cos(lat) == pytest.approx(dE, abs=0.01)


# ------------------------------------------------------------------ RGB-D depth
def _wall_env(d):
    env = FlatEnv()
    env.geometry.box_lo = np.array([[d, -20.0, -1.0]], np.float32)
    env.geometry.box_hi = np.array([[d + 0.3, 20.0, 8.0]], np.float32)
    return env


def test_depth_sigma_formula_helper():
    for z in (0.5, 1.0, 2.0, 4.0):
        assert d435_depth_sigma(z) == pytest.approx(z * z * 0.08 / (447.0 * 0.05), rel=1e-3)
    assert d435_depth_sigma(2.0) / 2.0 < 0.02  # datasheet < 2 % at 2 m


def test_depth_noise_scales_as_z_squared():
    r = _robot()
    depths = [1.0, 2.0, 3.0, 4.0]
    sig = []
    for d in depths:
        env = _wall_env(d)
        cam = RgbdCamera({"render_images": True, "rate_hz": 10}, "camera", (0, 0, 1.0), (0, 0, 0),
                         np.random.default_rng(int(d * 10)))
        frames = []
        for k in range(30):
            cam.update(k * 0.1, r, env)
            frames.append(np.array(cam.extra_msgs["camera/depth"].data, dtype=float))
        F = np.array(frames)  # (K, H, W)
        H, W = F.shape[1:]
        # central rows only (wall, not ground); per-pixel temporal std removes geometry
        C = F[:, H // 3: 2 * H // 3, W // 4: 3 * W // 4]
        assert np.nanmean(C) == pytest.approx(d, abs=max(0.003, 0.5 * d435_depth_sigma(d)))
        dropout = np.isnan(C).mean()
        assert 0.002 < dropout < 0.03, dropout
        s = np.nanstd(C, axis=0, ddof=1)
        sig.append(float(np.sqrt(np.nanmean(s ** 2))))
    sig = np.array(sig)
    exp = np.array([np.sqrt(d435_depth_sigma(z) ** 2 + 0.001 ** 2 / 12) for z in depths])
    # ~ 30 frames x ~1700 px per depth -> the sample std is precise to < 1 %
    assert sig == pytest.approx(exp, rel=0.06), (sig, exp)
    slope = np.polyfit(np.log(depths[1:]), np.log(sig[1:]), 1)[0]
    assert slope == pytest.approx(2.0, abs=0.1)


def test_depth_invalid_below_min_z():
    r = _robot()
    env = _wall_env(0.2)  # closer than D435 min-Z 0.28 m
    cam = RgbdCamera({"render_images": True, "rate_hz": 10}, "camera", (0, 0, 1.0), (0, 0, 0),
                     np.random.default_rng(0))
    cam.update(0.0, r, env)
    D = np.array(cam.extra_msgs["camera/depth"].data, dtype=float)
    assert np.all(np.isnan(D[D.shape[0] // 3: 2 * D.shape[0] // 3]))


# ------------------------------------------------------------------ IMU
@pytest.fixture(scope="module")
def imu_static():
    r = _robot()
    env = FlatEnv()
    dt = 0.005
    out = []
    for inst in range(40):
        imu = ImuSensor({"preset": "bmi088", "rate_hz": 200}, "imu", (0, 0, 0), (0, 0, 0),
                        np.random.default_rng(500 + inst))
        ms = [imu.update(k * dt, r, env) for k in range(1, 801)]
        g = np.array([m.angular_velocity for m in ms])
        a = np.array([m.linear_acceleration for m in ms])
        out.append((g, a))
    return out, dt


def test_imu_white_noise_matches_bmi088_density(imu_static):
    out, dt = imu_static
    Ng = np.radians(0.014)                 # rad/s/sqrt(Hz)
    Na = 175e-6 * 9.80665                  # m/s^2/sqrt(Hz)
    g_lsb = 2 * np.radians(2000) / 2 ** 16
    a_lsb = 2 * 24 * 9.80665 / 2 ** 16
    exp_g = np.sqrt((Ng / np.sqrt(dt)) ** 2 + g_lsb ** 2 / 12)
    exp_a = np.sqrt((Na / np.sqrt(dt)) ** 2 + a_lsb ** 2 / 12)
    # first differences remove the (slow) bias: var(diff) = 2 sigma^2
    sg = np.sqrt(np.mean([np.var(np.diff(g, axis=0), axis=0) / 2 for g, _ in out], axis=0))
    sa = np.sqrt(np.mean([np.var(np.diff(a, axis=0), axis=0) / 2 for _, a in out], axis=0))
    assert sg == pytest.approx(np.full(3, exp_g), rel=0.05), (sg, exp_g)
    assert sa == pytest.approx(np.full(3, exp_a), rel=0.05), (sa, exp_a)


def test_imu_static_mean_is_gravity_plus_small_bias(imu_static):
    out, _ = imu_static
    am = np.array([a.mean(0) for _, a in out])
    gm = np.array([g.mean(0) for g, _ in out])
    # specific force at rest = +g on z (sensors/imu.py docstring; robot contract)
    assert np.mean(am[:, 2]) == pytest.approx(9.81, abs=0.05)
    # residual turn-on accel bias 5 mg, scale error 1 %/3, misalignment 2e-3 -> << 0.2 m/s^2
    assert np.all(np.abs(am[:, :2]) < 0.2)
    # residual turn-on gyro bias 0.1 deg/s: per-instance static mean bounded by ~4 sigma,
    # and the bias varies between power-ups (random constant per instance)
    assert np.all(np.abs(gm) < 4 * np.radians(0.1) + 1e-3)
    assert np.std(gm[:, 2]) > 0.2 * np.radians(0.1)


# ------------------------------------------------------------------ detector
class VisEnv(FlatEnv):
    """12 apples on a 3x4 grid 1 m in front of the camera, 0.3/0.25 m apart (no NMS
    overlap), with an exactly controlled visibility v."""

    def __init__(self, v, depth=1.0):
        super().__init__()
        ys, zs = np.meshgrid([-0.45, -0.15, 0.15, 0.45], [0.75, 1.0, 1.25])
        n = ys.size
        pos = np.c_[np.full(n, depth), ys.ravel(), zs.ravel()]
        z = np.zeros(n)
        self.fruits = FruitField(
            pos=pos, vel=np.zeros((n, 3)), anchor=pos + [0, 0, 0.05], stem_len=np.full(n, 0.01),
            radius=np.full(n, 0.04), mass=np.full(n, 0.2), ripeness=np.full(n, 0.8),
            detach_force=np.full(n, 20.0), bend_factor=np.full(n, 0.5), state=np.zeros(n, np.int8),
            tree_id=np.zeros(n, np.int32), cluster_id=-np.ones(n, np.int32), bruise=z.copy(),
            holder=-np.ones(n, np.int32), branch_id=np.zeros(n, np.int32))
        self.v = v

    def fruits_near(self, p, r):
        d = np.linalg.norm(self.fruits.pos - p, axis=1)
        return np.nonzero((d < r) & (self.fruits.state == 0))[0]

    def fruit_visibility(self, eye, ids, n_samples=8):
        return np.full(len(ids), self.v)


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def p_model(v, depth=1.0, r=0.04, L=1.0):
    f_in = 320.0 / np.tan(np.radians(69.0) / 2)
    d_px = 2 * r * f_in / depth
    return 0.97 * _sig(10 * (v - 0.35)) * _sig(2.5 * np.log2(d_px / 10.0)) * _sig(15 * (L - 0.15))


def _run_detector(v, frames=300, seed=0):
    r = _robot()
    env = VisEnv(v)
    det = FruitDetectorSensor({"rate_hz": 5, "illumination": 1.0}, "detector", (0, 0, 1.0), (0, 0, 0),
                              np.random.default_rng(seed))
    hits, trials, dets = 0, 0, []
    for k in range(frames):
        m = det.update(k * 0.2, r, env)
        tp = [d for d in m.detections if d.fruit_id >= 0]
        hits += len({d.fruit_id for d in tp})
        trials += env.fruits.n
        dets += tp
    return hits / trials, trials, dets, env


VS = [0.1, 0.25, 0.35, 0.5, 0.7, 1.0]


@pytest.fixture(scope="module")
def det_curve():
    return {v: _run_detector(v, seed=int(v * 100)) for v in VS}


def test_detector_recall_matches_documented_curve(det_curve):
    for v in VS:
        rec, n, _, _ = det_curve[v]
        p = p_model(v)
        se = np.sqrt(max(p * (1 - p), 1e-4) / n)
        # frames are statistically independent except for the <=3-frame visibility cache,
        # which here returns the same v anyway
        assert abs(rec - p) < 4 * se + 0.01, (v, rec, p)


def test_detector_recall_monotone_in_visibility(det_curve):
    recs = [det_curve[v][0] for v in VS]
    assert all(b >= a - 0.02 for a, b in zip(recs, recs[1:])), recs
    assert recs[0] < 0.15 and recs[-1] > 0.9


def test_detector_position_consistency_and_occlusion_bias(det_curve):
    for v in (1.0, 0.5):
        _, _, dets, env = det_curve[v]
        P = env.fruits.pos
        err = np.array([d.position - P[d.fruit_id] for d in dets])
        nees = np.array([e @ np.linalg.solve(d.position_cov, e) for e, d in zip(err, dets)])
        assert 1.0 < nees.mean() < 4.5, (v, nees.mean())
        # depth axis = world +x here; bias toward camera = -(1-v) * E[U(0, 0.08)]
        assert err[:, 0].mean() == pytest.approx(-(1 - v) * 0.04, abs=0.004), (v, err[:, 0].mean())
        # ground-truth fruit_id must be a valid index; camera_pose filled
    assert all(0 <= d.fruit_id < env.fruits.n for d in dets)


def test_detector_never_detects_behind_camera():
    r = _robot()
    env = VisEnv(1.0, depth=-1.0)
    det = FruitDetectorSensor({"rate_hz": 5, "illumination": 1.0}, "detector", (0, 0, 1.0), (0, 0, 0),
                              np.random.default_rng(3))
    for k in range(50):
        m = det.update(k * 0.2, r, env)
        assert not [d for d in m.detections if d.fruit_id >= 0]
        assert np.allclose(np.asarray(m.camera_pose)[:3], [0, 0, 1.0], atol=1e-9)
