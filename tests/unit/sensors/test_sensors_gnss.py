"""GNSS verification: WGS84 geodesy vs independent formulas, error distribution vs
spec (KS / chi-square), time correlation, canopy degradation."""
import math

import numpy as np
import pytest
from scipy import stats

from agsim.core.types import Pose
from agsim.sensors.gnss import (FIX_NONE, FIX_RTK_FIXED, FIX_RTK_FLOAT, FIX_SINGLE, WGS84_A, WGS84_E2,
                                GnssSensor, LocalENU, ecef_to_geodetic, geodetic_to_ecef)
from agsim.world.base import SceneGeometry
from sensor_fakes import FakeEnv, FakeRobot


def test_geodesy_roundtrip_and_meridian_arc():
    enu = LocalENU(38.5382, -121.7617, 16.0)
    for p in ([0, 0, 0], [1234.5, -987.6, 12.3], [-8000, 9000, 150]):
        lat, lon, h = enu.enu_to_geodetic(p)
        assert np.allclose(enu.geodetic_to_enu(lat, lon, h), p, atol=1e-6)
    # 100 m north -> dlat = 100 / M (meridional radius of curvature), independent formula
    phi = math.radians(38.5382)
    M = WGS84_A * (1 - WGS84_E2) / (1 - WGS84_E2 * math.sin(phi) ** 2) ** 1.5
    N = WGS84_A / math.sqrt(1 - WGS84_E2 * math.sin(phi) ** 2)
    lat, lon, h = enu.enu_to_geodetic([0, 100, 0])
    assert math.radians(lat - 38.5382) * M == pytest.approx(100, abs=2e-3)
    lat, lon, h = enu.enu_to_geodetic([100, 0, 0])
    assert math.radians(lon + 121.7617) * N * math.cos(phi) == pytest.approx(100, abs=2e-3)
    # ECEF of equator/prime meridian
    assert np.allclose(geodetic_to_ecef(0, 0, 0), [WGS84_A, 0, 0])
    assert np.allclose(ecef_to_geodetic([0, 0, 6356752.314245]), [90, 0, 0], atol=1e-6)


def _errors(n, cfg, pose=Pose(10, 20, 1.0)):
    r = FakeRobot(pose=pose)
    out, covs, fixes = [], [], []
    for i in range(n):
        g = GnssSensor(dict(cfg), rng=np.random.default_rng(1000 + i))
        m = g.update(0.0, r, None)
        out.append(m.enu - pose.position); covs.append(m.covariance); fixes.append(m.fix_type)
    return np.array(out), np.array(covs), np.array(fixes)


@pytest.mark.parametrize("cfg,fix,sig_h", [
    ({"sky_view": 1.0}, FIX_RTK_FIXED, 0.010),
    ({"sky_view": 0.65}, FIX_RTK_FLOAT, None),
    ({"sky_view": 1.0, "correction": "none"}, FIX_SINGLE, 1.27),
])
def test_error_distribution_matches_reported_cov(cfg, fix, sig_h):
    e, C, f = _errors(1500, cfg)
    assert np.all(f == fix)
    if sig_h is not None:   # open sky: reported sigma equals datasheet-derived spec
        assert math.sqrt(C[0, 0, 0]) == pytest.approx(sig_h, rel=1e-9)
    z = e / np.sqrt(np.stack([C[:, i, i] for i in range(3)], 1))
    for i in range(3):
        assert stats.kstest(z[:, i], "norm").pvalue > 0.01
    d2 = np.einsum("ni,nij,nj->n", e, np.linalg.inv(C), e)
    assert stats.kstest(d2, "chi2", args=(3,)).pvalue > 0.01
    # horizontal CEP: 50 % of horizontal errors within 1.1774 sigma_h
    sh = np.sqrt(C[:, 0, 0])
    frac = np.mean(np.hypot(e[:, 0], e[:, 1]) < 1.1774 * sh)
    assert frac == pytest.approx(0.5, abs=0.04)


def test_time_correlation_matches_gm_model():
    r = FakeRobot()
    g = GnssSensor({"sky_view": 1.0, "correction": "none"}, rng=np.random.default_rng(3))
    E = np.array([g.update(k * 0.1, r, None).enu for k in range(20000)])
    x = E[:, 0] - E[:, 0].mean()
    # model: share w=0.2 white, 0.8 GM tau=120 s -> lag-10 (1 s) autocorr = 0.8 exp(-1/120)
    ac = np.dot(x[:-10], x[10:]) / np.dot(x, x)
    assert ac == pytest.approx(0.8 * math.exp(-1 / 120), abs=0.12)


def test_fix_degrades_under_canopy_and_recovers():
    # dense foliage cluster directly above the antenna
    geom = SceneGeometry(sphere_center=np.array([[0, 0, 4.0]], np.float32),
                         sphere_radius=np.array([3.5], np.float32),
                         sphere_density=np.array([0.97], np.float32),
                         sphere_owner=np.zeros(1, np.int32))
    env = FakeEnv(geometry=geom)
    r = FakeRobot(pose=Pose(0, 0, 0))
    g = GnssSensor({"raycaster": "numpy", "sky_rays": 4}, rng=np.random.default_rng(0),
                   mount_xyz=(0, 0, 1.0))
    msgs = [g.update(k * 0.1, r, env) for k in range(30)]
    assert g.sky < 0.5
    assert all(m.fix_type in (FIX_SINGLE, FIX_NONE) for m in msgs[5:])
    assert np.mean([m.num_sats for m in msgs]) < 15
    # drive out into the open: RTK fixed again within float convergence time
    r.state.pose = Pose(40, 0, 0)
    fixes = [g.update(3 + k * 0.1, r, env).fix_type for k in range(600)]
    assert FIX_RTK_FLOAT in fixes and fixes[-1] == FIX_RTK_FIXED
    assert g.sky > 0.95


def test_no_fix_message():
    g = GnssSensor({"sky_view": 0.05}, rng=np.random.default_rng(0))
    m = g.update(0.0, FakeRobot(), None)
    assert m.fix_type == FIX_NONE and np.all(np.isnan(m.enu)) and math.isnan(m.latitude)


def test_lever_arm_antenna_position():
    r = FakeRobot(pose=Pose(1, 2, 0, 0, 0, math.pi / 2))
    g = GnssSensor({"sky_view": 1.0, "fix_params": {4: (1e-9, 1, 30, 0.5, 0)}},
                   rng=np.random.default_rng(0), mount_xyz=(0.5, 0, 1.0))
    m = g.update(0.0, r, None)
    assert np.allclose(m.enu, [1, 2.5, 1.0], atol=1e-6)
