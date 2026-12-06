"""Fruit-detector verification: recall-vs-visibility calibration (binned CIs),
frustum correctness, 3-D position consistency, false positives, NMS, pose provider."""
import math

import numpy as np
import pytest

from agsim.core.types import Pose
from agsim.sensors.detector import DEFAULTS, FruitDetectorSensor, detection_probability
from agsim.world.base import SceneGeometry
from sensor_fakes import FakeEnv, FakeRobot, make_fruits

CAM = {"width": 96, "height": 72, "hfov_deg": 69.0, "fp_rate": 0.0}


def _grid(n_side=8, depth=1.5, spacing=0.12, z0=1.0):
    ys = (np.arange(n_side) - (n_side - 1) / 2) * spacing
    zs = (np.arange(n_side) - (n_side - 1) / 2) * spacing + z0
    Y, Z = np.meshgrid(ys, zs)
    return np.stack([np.full(Y.size, depth), Y.ravel(), Z.ravel()], 1)


def test_calibration_anchor_points():
    """Model values vs published per-occlusion-class AP (Gao et al. 2020) and overall recall."""
    P = DEFAULTS
    p = lambda v: float(detection_probability(v, 40.0, 1.0, P))
    assert p(0.95) == pytest.approx(0.909, abs=0.07)    # non-occluded AP .909
    assert p(0.60) == pytest.approx(0.899, abs=0.05)    # leaf-occluded AP .899
    assert p(0.50) == pytest.approx(0.85, abs=0.07)     # branch/fruit-occluded AP .85
    assert p(0.10) < 0.1                                # mostly hidden: rarely detected


def test_recall_vs_visibility_binned_ci():
    pos = _grid()
    n = pos.shape[0]
    vis_levels = np.array([0.05, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.0])
    vis = np.tile(vis_levels, n // vis_levels.size + 1)[:n]
    env = FakeEnv(fruits=make_fruits(pos), vis=vis)
    det = FruitDetectorSensor(dict(CAM), rng=np.random.default_rng(0), mount_xyz=(0, 0, 1.0))
    r = FakeRobot()
    counts = np.zeros(n)
    T = 250
    for k in range(T):
        for d in det.update(k * 0.2, r, env).detections:
            counts[d.fruit_id] += 1
    f_in = 0.5 * 640 / math.tan(math.radians(34.5))
    for v in vis_levels:
        m = vis == v
        rec = counts[m].sum() / (m.sum() * T)
        pexp = float(detection_probability(v, 2 * 0.04 * f_in / 1.5, 1.0, DEFAULTS))
        se = math.sqrt(max(pexp * (1 - pexp), 1e-4) / (m.sum() * T))
        assert abs(rec - pexp) < 4 * se + 0.01, (v, rec, pexp)


def test_frustum_behind_camera_never_detected():
    rng = np.random.default_rng(1)
    behind = np.c_[rng.uniform(-3, -0.05, 200), rng.uniform(-1, 1, 200), rng.uniform(0, 2, 200)]
    side = np.c_[rng.uniform(0.2, 1.0, 100), rng.uniform(2.5, 3, 100), rng.uniform(0.5, 1.5, 100)]
    front = _grid(4)
    pos = np.vstack([behind, side, front])
    env = FakeEnv(fruits=make_fruits(pos), vis=np.ones(len(pos)))
    det = FruitDetectorSensor(dict(CAM), rng=np.random.default_rng(2), mount_xyz=(0, 0, 1.0))
    seen = set()
    for k in range(50):
        for d in det.update(k * 0.2, FakeRobot(), env).detections:
            seen.add(d.fruit_id)
    assert seen and min(seen) >= 300
    for ids in env.vis_calls:                         # never even queried for visibility
        assert np.all(ids >= 300)


def test_position_error_consistent_with_cov():
    pos = _grid(6, depth=1.2, spacing=0.15)
    env = FakeEnv(fruits=make_fruits(pos), vis=np.ones(len(pos)))
    det = FruitDetectorSensor(dict(CAM), rng=np.random.default_rng(3), mount_xyz=(0, 0, 1.0))
    nees = []
    for k in range(100):
        for d in det.update(k * 0.2, FakeRobot(), env).detections:
            e = d.position - pos[d.fruit_id]
            nees.append(e @ np.linalg.solve(d.position_cov, e))
            assert d.visibility == 1.0 and 0 <= d.ripeness_est <= 1
    nees = np.array(nees)
    # bbox shift/jitter is folded into sigma_px conservatively -> mean NEES <= 3
    assert 1.0 < nees.mean() < 4.0
    assert np.mean(nees < 11.34) > 0.95                # chi2(3) 99 %


def test_occlusion_biases_depth_toward_camera():
    pos = _grid(6, depth=1.2, spacing=0.15)
    errs = {}
    for v in (1.0, 0.45):
        env = FakeEnv(fruits=make_fruits(pos), vis=np.full(len(pos), v))
        det = FruitDetectorSensor(dict(CAM), rng=np.random.default_rng(4), mount_xyz=(0, 0, 1.0))
        e = [d.position[0] - pos[d.fruit_id, 0] for k in range(60)
             for d in det.update(k * 0.2, FakeRobot(), env).detections]
        errs[v] = np.mean(e)
    assert abs(errs[1.0]) < 0.005
    assert errs[0.45] == pytest.approx(-0.55 * 0.08 / 2, abs=0.01)


def test_false_positive_rate_poisson_on_foliage():
    c = np.c_[np.full(30, 2.0), np.linspace(-0.6, 0.6, 30), np.linspace(0.6, 1.4, 30)]
    geom = SceneGeometry(sphere_center=c.astype(np.float32), sphere_radius=np.full(30, 0.2, np.float32),
                         sphere_density=np.full(30, 0.8, np.float32), sphere_owner=np.zeros(30, np.int32))
    env = FakeEnv(geometry=geom, fruits=make_fruits(np.array([[50.0, 0, 0]])))
    det = FruitDetectorSensor(dict(CAM, fp_rate=0.5, nms_iou=1.0), rng=np.random.default_rng(5),
                              mount_xyz=(0, 0, 1.0))
    n = np.array([len(det.update(k * 0.2, FakeRobot(), env).detections) for k in range(800)])
    assert n.mean() == pytest.approx(0.5, abs=4 * math.sqrt(0.5 / 800))
    assert n.var() == pytest.approx(n.mean(), rel=0.2)          # Poisson dispersion
    d = [x for k in range(50) for x in det.update(k, FakeRobot(), env).detections]
    assert all(x.fruit_id == -1 and x.visibility == 0.0 for x in d)
    assert all(1.6 < x.position[0] < 2.3 for x in d)             # on the foliage


def test_nms_merges_overlapping_cluster():
    pos = np.array([[1.5, 0.0, 1.0], [1.5, 0.01, 1.0]])
    env = FakeEnv(fruits=make_fruits(pos), vis=np.ones(2))
    det = FruitDetectorSensor(dict(CAM, bbox_center_jitter=0.0, bbox_size_jitter=0.0),
                              rng=np.random.default_rng(6), mount_xyz=(0, 0, 1.0))
    for k in range(20):
        assert len(det.update(k * 0.2, FakeRobot(), env).detections) <= 1


def test_pose_provider_shifts_world_positions():
    pos = _grid(4)
    env = FakeEnv(fruits=make_fruits(pos), vis=np.ones(len(pos)))
    a = FruitDetectorSensor(dict(CAM), rng=np.random.default_rng(7), mount_xyz=(0, 0, 1.0))
    b = FruitDetectorSensor(dict(CAM), rng=np.random.default_rng(7), mount_xyz=(0, 0, 1.0))
    b.set_pose_provider(lambda: Pose(0.0, 1.0, 0.0))
    ma, mb = a.update(0, FakeRobot(), env), b.update(0, FakeRobot(), env)
    assert len(ma.detections) == len(mb.detections) > 0
    for da, db in zip(ma.detections, mb.detections):
        assert np.allclose(db.position - da.position, [0, 1, 0], atol=1e-9)
    assert mb.camera_pose[1] == pytest.approx(1.0)


def test_oracle_detector():
    pos = _grid(3)
    env = FakeEnv(fruits=make_fruits(pos), vis=np.array([1, 0, 1, 1, 0.5, 1, 1, 1, 0.01]))
    det = FruitDetectorSensor(dict(CAM, model="oracle"), mount_xyz=(0, 0, 1.0))
    ids = sorted(d.fruit_id for d in det.update(0, FakeRobot(), env).detections)
    assert ids == [0, 2, 3, 4, 5, 6, 7]


def test_camera_pose_always_filled_even_without_detections():
    """Contract (control-classical): camera_pose = camera_link pose (x,y,z,r,p,y, map) on every frame."""
    env = FakeEnv(fruits=make_fruits(np.array([[-5.0, 0, 1.0]])), vis=np.ones(1))   # behind -> none
    r = FakeRobot(pose=Pose(2.0, 3.0, 0.0, 0, 0, math.pi / 2))
    det = FruitDetectorSensor(dict(CAM), mount_xyz=(0.5, 0, 1.0), mount_rpy=(0, 0.2, 0))
    m = det.update(0.0, r, env)
    assert m.detections == []
    assert m.camera_pose.shape == (6,)
    assert np.allclose(m.camera_pose, [2.0, 3.5, 1.0, 0.0, 0.2, math.pi / 2], atol=1e-9)
