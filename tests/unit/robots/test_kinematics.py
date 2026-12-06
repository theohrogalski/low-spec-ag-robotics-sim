"""Manipulator verification: FK vs independent DH product, kernel vs numpy
reference, Jacobian vs finite differences, IK round trip, joint-limit property."""
import math

import numpy as np
import pytest

from agsim.core.types import Pose
from agsim.robots import make_robot
from agsim.robots.urdf_gen import COMPACT_DH, UR5E_DH


def dh_fk(dh, q):
    """Independent textbook standard-DH product  prod Rz(th) Tz(d) Tx(a) Rx(alpha)."""
    T = np.eye(4)
    for th, d, a, al in zip(q, dh["d"], dh["a"], dh["alpha"]):
        ct, st, ca, sa = math.cos(th), math.sin(th), math.cos(al), math.sin(al)
        A = np.array([[ct, -st * ca, st * sa, a * ct],
                      [st, ct * ca, -ct * sa, a * st],
                      [0, sa, ca, d],
                      [0, 0, 0, 1.0]])
        T = T @ A
    return T


@pytest.mark.parametrize("name,dh,mount_z", [("small_4w_arm", UR5E_DH, 0.39 + 0.55),
                                             ("tank_arm", COMPACT_DH, 0.54 + 0.45)])
def test_fk_matches_dh(name, dh, mount_z):
    r = make_robot(name, "a", 0)
    arm = r.arms[0]
    mount_x = {"small_4w_arm": 0.18, "tank_arm": 0.25}[name]
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(200):
        q = rng.uniform(arm.joint_lower, arm.joint_upper)
        T_dh = dh_fk(dh, q)
        tcp = T_dh @ np.array([0, 0, 0.12, 1.0])          # gripper: tcp 0.12 m along tool0 z
        tcp[:3] += (mount_x, 0.0, mount_z)                # fixed mast mount (hand computed)
        worst = max(worst, float(np.abs(arm.fk_local(q)[:3, 3] - tcp[:3]).max()))
    assert worst < 1e-9, worst


def test_ur5e_zero_pose_hand_computed():
    """UR5e at q=0: arm stretched along -x: x = a2+a3, y = -(d4+d6... ) by hand."""
    arm = make_robot("small_4w_arm", "a", 0).arms[0]
    T = arm.fk_local(np.zeros(6))
    # standard UR5e zero pose flange (DH): (a2+a3, -(d4+d6), d1-d5) ; tool z axis = -y_base
    x, y, z = -0.425 - 0.3922, -(0.1333 + 0.0996), 0.1625 - 0.0997
    np.testing.assert_allclose(T[:3, 3], [0.18 + x, y - 0.12, 0.94 + z], atol=1e-9)


@pytest.mark.parametrize("name", ["small_4w_arm", "tank_arm", "drone_picker", "large_4w_platform"])
def test_kernel_matches_reference_and_fd_jacobian(name):
    r = make_robot(name, "a", 0)
    rng = np.random.default_rng(2)
    for arm in r.arms:
        for _ in range(20):
            q = rng.uniform(arm.joint_lower, arm.joint_upper)
            np.testing.assert_allclose(arm.fk_local(q), arm.fk_local_ref(q), atol=1e-12)
            p, J = arm.jacobian_local(q)
            _, Jr = arm.jacobian_local_ref(q)
            np.testing.assert_allclose(J, Jr, atol=1e-12)
            Jfd = np.empty_like(J)
            for i in range(arm.n_joints):
                h = np.zeros(arm.n_joints)
                h[i] = 1e-6
                Jfd[:, i] = (arm.fk_local(q + h)[:3, 3] - arm.fk_local(q - h)[:3, 3]) / 2e-6
            np.testing.assert_allclose(J, Jfd, atol=1e-6)
            tl = arm.fk_local(arm.home)[:3, 3] + rng.normal(0, 0.1, 3)
            a, b = arm.track(q, tl, 0.01), arm.track_ref(q, tl, 0.01)
            np.testing.assert_allclose(a[0], b[0], atol=1e-10)


IK_RESULTS = {}


@pytest.mark.parametrize("name,n", [("small_4w_arm", 150), ("tank_arm", 150), ("drone_picker", 150),
                                    ("large_4w_platform", 150)])
def test_ik_round_trip(name, n):
    """FK(IK(x)) ~= x for targets x = FK(q_rand) (reachable by construction)."""
    r = make_robot(name, "a", 0)
    arm = r.arms[0]
    base = Pose(3.0, -2.0, 0.1, 0.0, 0.0, 0.7)
    rng = np.random.default_rng(3)
    ok, errs = 0, []
    for _ in range(n):
        q_true = rng.uniform(np.maximum(arm.joint_lower, -math.pi), np.minimum(arm.joint_upper, math.pi))
        x = arm.fk(q_true, base)
        q, success = arm.ik(x, base, arm.home)
        assert np.all(q >= arm.joint_lower - 1e-12) and np.all(q <= arm.joint_upper + 1e-12)
        e = float(np.linalg.norm(arm.fk(q, base) - x))
        errs.append(e)
        if success:
            ok += 1
            assert e < arm.ik_tol
    rate = ok / n
    IK_RESULTS[name] = (rate, float(np.median(errs)))
    print(f"\nIK {name}: success {rate:.3f}, median err {np.median(errs) * 1e3:.3f} mm")
    assert rate >= 0.95, rate


@pytest.mark.parametrize("name", ["small_4w_arm", "tank_arm", "drone_picker", "large_4w_platform"])
def test_joint_limits_never_violated_property(name):
    """Random ee/joint targets (many unreachable) tracked for many ticks: q stays within
    limits and |qdot| <= vmax at every tick."""
    r = make_robot(name, "a", 0)
    rng = np.random.default_rng(4)
    for arm in r.arms:
        q = arm.home.copy()
        for k in range(1500):
            if k % 50 == 0:
                tgt = arm.shoulder_local + rng.normal(0, 1.5, 3)
                jt = rng.uniform(arm.joint_lower - 1, arm.joint_upper + 1)
            if (k // 50) % 3 == 2:
                q, qd = arm.track_joints(q, jt, 0.01)
            else:
                q, qd = arm.track(q, tgt, 0.01)
            assert np.all(q >= arm.joint_lower - 1e-12) and np.all(q <= arm.joint_upper + 1e-12)
            assert np.all(np.abs(qd) <= arm.joint_vmax * (1 + 1e-9))


def test_tracking_converges_and_ee_speed_limited():
    r = make_robot("small_4w_arm", "a", 0)
    arm = r.arms[0]
    q = arm.home.copy()
    p0 = arm.fk_local(q)[:3, 3]
    tgt = arm.shoulder_local + np.array([0.3, 0.5, 0.3])
    prev = p0
    for _ in range(400):
        q, _ = arm.track(q, tgt, 0.01)
        p = arm.fk_local(q)[:3, 3]
        assert np.linalg.norm(p - prev) / 0.01 <= arm.ee_max_speed * 1.05 + 1e-9
        prev = p
    assert np.linalg.norm(prev - tgt) < 0.002


def test_reachable_rejects_far_points():
    r = make_robot("small_4w_arm", "a", 0)
    arm = r.arms[0]
    assert not arm.reachable(np.array([10.0, 0, 1.0]), r.state.pose)
    assert arm.reachable(r.state.pose.transform_point(arm.shoulder_local + [0.4, 0.3, 0.3]), r.state.pose)
