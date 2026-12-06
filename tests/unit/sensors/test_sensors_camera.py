"""RGB-D camera verification: intrinsics / frustum, D435 depth-noise curve fit,
invalid-pixel rules, rendering sanity."""
import math

import numpy as np
import pytest

from agsim.core.types import Pose
from agsim.sensors.camera import CameraModel, RgbdCamera, d435_depth_sigma
from agsim.world.base import SceneGeometry
from sensor_fakes import FakeEnv, FakeRobot, make_fruits, wall_geometry

RC = {"raycaster": "numpy", "render_images": True}


def test_intrinsics_from_fov_and_projection():
    cam = CameraModel({"width": 640, "height": 480, "hfov_deg": 90.0})
    assert cam.fx == pytest.approx(320.0) and cam.fy == cam.fx
    assert (cam.cx, cam.cy) == (320.0, 240.0)
    uv = cam.project(np.array([[0.0, 0.0, 2.0], [2.0, 0.0, 2.0]]))
    assert np.allclose(uv, [[320, 240], [640, 240]])
    X = np.array([[0, 0, 1.0], [0, 0, -1.0], [0, 0, 1e-3], [5.0, 0, 1.0]])
    assert cam.in_frustum(X).tolist() == [True, False, False, False]


def test_disabled_without_render_flag():
    assert not RgbdCamera({}).enabled
    assert RgbdCamera({"render_images": True}).enabled


def _wall_depth(d, seed=0, **kw):
    cam = RgbdCamera(dict(RC, width=48, height=36, image_noise=False, depth_dropout=0.0, **kw),
                     rng=np.random.default_rng(seed), mount_xyz=(0, 0, 5.0))
    env = FakeEnv(geometry=wall_geometry(d))
    cam.update(0.0, FakeRobot(), env)
    return cam.last_depth.data


def test_depth_noise_curve_fit_d435():
    zs = np.array([1.0, 1.5, 2.0, 3.0, 4.0])
    sig = []
    for i, z in enumerate(zs):
        D = np.concatenate([_wall_depth(z, seed=10 * i + k).ravel() for k in range(4)])
        D = D[np.isfinite(D)]
        assert D.size > 6000
        assert abs(D.mean() - z) < 4 * d435_depth_sigma(z) / math.sqrt(D.size) + 5e-4
        sig.append(D.std())
    sig = np.array(sig)
    model = np.sqrt(d435_depth_sigma(zs) ** 2 + 1e-6 / 12)    # + 1 mm quantisation
    assert np.allclose(sig, model, rtol=0.06)
    # log-log fit of exponent and coefficient (independent of the model function)
    slope, icpt = np.polyfit(np.log(zs[1:]), np.log(sig[1:]), 1)
    assert slope == pytest.approx(2.0, abs=0.1)
    assert math.exp(icpt) == pytest.approx(0.08 / (447 * 0.05), rel=0.1)
    # datasheet sanity: < 2 % at 2 m
    assert d435_depth_sigma(2.0) / 2.0 < 0.02


def test_invalid_pixels_range_limits_and_sky():
    D = _wall_depth(0.2)
    assert np.all(np.isnan(D))                         # closer than min-Z
    D = _wall_depth(12.0)
    assert np.all(np.isnan(D[:18]))                    # wall beyond max depth 10 m (lower rows see ground)
    cam = RgbdCamera(dict(RC, width=32, height=24), rng=np.random.default_rng(0),
                     mount_rpy=(0, -0.6, 0))           # looking up at the sky
    cam.update(0.0, FakeRobot(pose=Pose(0, 0, 1.0)), FakeEnv())
    assert np.all(np.isnan(cam.last_depth.data))


def test_dropout_fraction():
    cam_kw = dict(width=48, height=36, image_noise=False)
    cam = RgbdCamera(dict(RC, **cam_kw), rng=np.random.default_rng(1), mount_xyz=(0, 0, 5.0))
    cam.update(0.0, FakeRobot(), FakeEnv(geometry=wall_geometry(2.0)))
    frac = np.mean(np.isnan(cam.last_depth.data))
    assert frac == pytest.approx(0.01, abs=0.01)


def test_render_fruit_colour_and_shape():
    f = make_fruits([[1.0, 0.0, 1.0]], radius=0.1, ripeness=1.0)
    env = FakeEnv(fruits=f)
    cam = RgbdCamera(dict(RC, width=64, height=48), rng=np.random.default_rng(0), mount_xyz=(0, 0, 1.0))
    img = cam.update(0.0, FakeRobot(), env)
    assert img.data.shape == (48, 64, 3) and img.data.dtype == np.uint8
    assert np.allclose(img.K, cam.cam.K)
    c = img.data[24, 32].astype(int)
    assert c[0] > c[1] + 40 and c[0] > c[2] + 40       # ripe apple = red
    z = cam.last_depth.data[24, 32]
    assert z == pytest.approx(0.9, abs=0.02)            # front surface along optical axis
    top = img.data[2, 32].astype(int)
    assert top[2] > top[0]                              # sky above is blue-ish


def test_render_foliage_dithering_and_ground():
    geom = SceneGeometry(sphere_center=np.array([[3, 0, 1.0]], np.float32),
                         sphere_radius=np.array([1.0], np.float32),
                         sphere_density=np.array([0.5], np.float32), sphere_owner=np.zeros(1, np.int32))
    cam = RgbdCamera(dict(RC, width=48, height=36), rng=np.random.default_rng(0), mount_xyz=(0, 0, 1.0))
    cam.render(0.0, FakeRobot(), FakeEnv(geometry=geom))
    _, _, kind = cam.render(0.0, FakeRobot(), FakeEnv(geometry=geom))
    centre = kind[14:22, 20:28]
    assert 0.2 < np.mean(centre == 2) < 0.95            # semi-transparent canopy
    assert np.all(kind[-3:, :] == 1)                    # bottom rows see ground
