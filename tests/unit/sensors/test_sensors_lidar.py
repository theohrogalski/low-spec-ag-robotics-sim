"""LiDAR verification against analytic scenes: plane wall, cylinder, ground plane,
Beer-Lambert foliage transmission, range limits."""
import math

import numpy as np
import pytest
from scipy import stats

from agsim.core.types import Pose
from agsim.sensors.lidar import Lidar2D, Lidar3D
from agsim.world.base import SceneGeometry
from sensor_fakes import FakeEnv, FakeRobot, wall_geometry

RC = {"raycaster": "numpy"}


def test_wall_ranges_and_noise_statistics():
    env = FakeEnv(geometry=wall_geometry(5.0))
    r = FakeRobot()
    lid = Lidar2D(dict(RC, dropout=0.0), rng=np.random.default_rng(1), mount_xyz=(0, 0, 0.4))
    a = lid.angles
    sel = np.abs(a) < math.radians(70)
    expect = 5.0 / np.cos(a[sel])
    res = []
    for k in range(30):
        m = lid.update(k * 0.1, r, env)
        res.append(m.ranges[sel] - expect)
    res = np.concatenate(res)
    assert np.mean(np.isfinite(res)) > 0.999          # reflectivity-dropout tail only
    res = res[np.isfinite(res)]
    assert abs(res.mean() - lid.bias) < 4 * lid.sigma_r / math.sqrt(res.size)
    assert res.std() == pytest.approx(lid.sigma_r, rel=0.1)
    assert stats.kstest((res - lid.bias) / lid.sigma_r, "norm").pvalue > 0.01
    # looking away from the wall: no returns
    assert np.all(np.isinf(m.ranges[np.abs(a) > math.radians(100)]))


def test_cylinder_trunk_exact_ideal():
    x0, rad = 3.0, 0.2
    geom = SceneGeometry(capsule_p0=np.array([[x0, 0, -1]], np.float32),
                         capsule_p1=np.array([[x0, 0, 5]], np.float32),
                         capsule_radius=np.array([rad], np.float32),
                         capsule_rigid=np.ones(1, bool), capsule_owner=np.zeros(1, np.int32))
    lid = Lidar2D(dict(RC, ideal=True, angle_increment_deg=0.25), mount_xyz=(0, 0, 0.5))
    m = lid.update(0.0, FakeRobot(), FakeEnv(geometry=geom))
    a = lid.angles
    s = x0 * np.sin(a)
    hit = np.abs(s) < rad * 0.999
    expect = x0 * np.cos(a[hit]) - np.sqrt(rad ** 2 - s[hit] ** 2)
    assert hit.sum() >= 10
    assert np.allclose(m.ranges[hit], expect, atol=1e-4)
    assert np.all(np.isinf(m.ranges[np.abs(s) > rad * 1.01]))


def test_robot_pose_transform():
    """Robot yawed 90 deg at (0,-5): the wall at y=0 face... use x-wall seen at angle -90."""
    env = FakeEnv(geometry=wall_geometry(5.0))
    r = FakeRobot(pose=Pose(1.0, 0, 0, 0, 0, math.pi / 2))
    lid = Lidar2D(dict(RC, ideal=True), mount_xyz=(0, 0, 0.4))
    m = lid.update(0.0, r, env)
    i = int(np.argmin(np.abs(lid.angles + math.pi / 2)))     # sensor -y == world +x
    assert m.ranges[i] == pytest.approx(4.0, abs=1e-5)


def test_foliage_partial_returns_beer_lambert():
    """A ray through the centre of a foliage sphere of density d returns with prob d."""
    d = 0.6
    geom = SceneGeometry(sphere_center=np.array([[5, 0, 0.4]], np.float32),
                         sphere_radius=np.array([1.0], np.float32),
                         sphere_density=np.array([d], np.float32), sphere_owner=np.zeros(1, np.int32))
    env = FakeEnv(geometry=geom)
    lid = Lidar2D(dict(RC, dropout=0.0, fov_deg=2.0, angle_increment_deg=1.0), rng=np.random.default_rng(2),
                  mount_xyz=(0, 0, 0.4))
    i0 = int(np.argmin(np.abs(lid.angles)))
    hits, depths = [], []
    for k in range(1500):
        rr = lid.update(k * 0.1, FakeRobot(), env).ranges[i0]
        hits.append(np.isfinite(rr))
        if np.isfinite(rr):
            depths.append(rr)
    p = np.mean(hits)
    se = math.sqrt(d * (1 - d) / len(hits))
    assert abs(p - d) < 4 * se
    depths = np.array(depths)
    assert depths.min() > 4.0 - 0.06 and depths.max() < 6.0 + 0.06    # inside the sphere chord
    # truncated exponential: mean penetration for k = -ln(1-d)/2r
    kx = -math.log(1 - d) / 2.0
    L = 2.0
    mean_pen = 1 / kx - L * math.exp(-kx * L) / (1 - math.exp(-kx * L))
    assert (depths - 4.0).mean() == pytest.approx(mean_pen, abs=0.05)


def test_lidar3d_ground_ring_and_frame():
    h = 1.5
    lid = Lidar3D(dict(RC, ideal=True, horizontal_resolution_deg=10.0), mount_xyz=(0, 0, h))
    m = lid.update(0.0, FakeRobot(), FakeEnv())
    assert m.points.dtype == np.float32
    # only downward beams hit the ground; all at sensor-frame z = -h
    assert np.allclose(m.points[:, 2], -h, atol=1e-4)
    ring_m15 = np.hypot(m.points[:, 0], m.points[:, 1])
    rmin = h / math.tan(math.radians(15))
    assert ring_m15.min() == pytest.approx(rmin, rel=1e-4)
    el = lid.elevations
    down = el < -1e-9
    n_down = int(np.sum(down & (h / np.sin(-np.where(down, el, -1.0)) <= 40.0)))
    assert m.points.shape[0] == n_down * lid.azimuths.size


def test_range_limits_and_dropout_far():
    env = FakeEnv(geometry=wall_geometry(19.9))
    lid = Lidar2D(dict(RC, range_max=20.0), rng=np.random.default_rng(3), mount_xyz=(0, 0, 0.4))
    m = lid.update(0.0, FakeRobot(), env)
    i0 = np.abs(lid.angles) < 0.05
    near = Lidar2D(dict(RC), rng=np.random.default_rng(3), mount_xyz=(0, 0, 0.4))
    m2 = near.update(0.0, FakeRobot(), FakeEnv(geometry=wall_geometry(0.005)))
    assert np.all(np.isinf(m2.ranges[i0]))                 # below range_min 0.05
    # wall at 19.9 m with rho 0.5 > rho_ref: inside effective range -> mostly returns
    assert np.mean(np.isfinite(m.ranges[i0])) > 0.9
