"""Regression: RosBus must publish the ESTIMATED pose (Estimator.pose_est), not ground truth.

The sensors team's ES-EKF exposes ``pose_est`` / ``cov`` / ``twist_est`` (no ``pose``); the bus
used to read ``est.pose`` and silently fell back to the true pose."""
import numpy as np
import pytest

from agsim.core.types import Pose, Twist

pytestmark = pytest.mark.ros


class _EkfLike:
    """Exactly the sensors-team Estimator read-out surface (properties, no ``pose``)."""

    def __init__(self, pose, cov, tw):
        self._p, self._c, self._t = pose, cov, tw

    @property
    def pose_est(self):
        return self._p

    @property
    def cov(self):
        return self._c

    @property
    def twist_est(self):
        return self._t


def _fake_sim(est):
    from agsim.ros.fake_sim import FakeSimulation
    sim = FakeSimulation({})
    r = sim.robots[0]
    sim.estimators = {r.id: est}
    sim._est = {}                     # no runtime adapter -> bus reads the estimator directly
    return sim, r


def test_estimator_readout_uses_pose_est():
    from agsim.ros.bus import estimator_readout
    P = Pose(1.0, 2.0, 3.0, 0.0, 0.0, 0.5)
    C = np.diag(np.arange(1, 7) * 0.01)
    T = Twist(0.3, 0, 0, 0, 0, 0.1)
    p, c, t = estimator_readout(_EkfLike(P, C, T))
    assert p is P and c is C and t is T


def test_robot_dicts_publishes_estimate_not_truth():
    from agsim.ros.bus import robot_dicts
    from agsim.ros.convert import status_to_ros
    est_pose = Pose(10.0, -4.0, 0.0, 0.0, 0.0, 1.0)
    cov = np.diag([0.04, 0.04, 0.09, 1e-3, 1e-3, 4e-3])
    sim, r = _fake_sim(_EkfLike(est_pose, cov, Twist(0.5, 0, 0, 0, 0, 0)))
    d = next(x for x in robot_dicts(sim) if x["id"] == r.id)
    true = r.state.pose
    assert d["pose"] is true
    assert d["pose_est"] is est_pose, "bridge published ground truth as the estimate"
    np.testing.assert_allclose(d["pose_cov"], cov)
    m = status_to_ros(d)
    assert list(m.pose_est)[:2] == [10.0, -4.0] and abs(m.pose[0] - true.x) < 1e-9
    assert abs(m.pose_cov[0] - 0.04) < 1e-12 and abs(m.twist_est[0] - 0.5) < 1e-12


def test_real_simulation_estimate_differs_from_truth():
    """Real Simulation (ES-EKF on noisy sensors): after a few seconds the published estimate is
    close to, but not identical to, ground truth; covariance is the EKF's (not the 1e-6 default)."""
    from agsim.core.sim import Simulation
    from agsim.ros.bus import robot_dicts
    sim = Simulation("configs/scenarios/small_test.yaml")
    try:
        for _ in range(300):
            sim.step()
        ds = robot_dicts(sim)
        for d in ds:
            p, e = d["pose"].position, d["pose_est"].position
            err = np.linalg.norm(p - e)
            assert 0 < err < 3.0, (d["id"], err)
            assert d["pose_cov"] is not None and np.trace(np.asarray(d["pose_cov"])[:3, :3]) > 1e-5
        # bypass the runtime adapter: the raw sensors-team Estimator must give the same answer
        sim._est = {}
        ds2 = robot_dicts(sim)
        for a, b in zip(ds, ds2):
            np.testing.assert_allclose(a["pose_est"].position, b["pose_est"].position)
    finally:
        sim.close()

