"""Black-box robot properties (independent auditor), from docs/teams/robots.md:

* Collisions: "a move that increases penetration is rejected: position reverted,
  velocity zeroed, state.collided = True" -> driving into a trunk never makes
  the body circles overlap the rigid capsule more than at the start (0).
* Arms: joint positions stay within [joint_lower, joint_upper] and
  |q_dot| <= joint_vmax at every tick, for arbitrary (often unreachable)
  Cartesian targets; reachable targets converge (tracking error < 2 cm).
* Twist convention: state.twist linear is in the body frame for every kind.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_bb_physics import FlatEnv  # noqa: E402

from agsim.core.registry import build  # noqa: E402
from agsim.core.rng import RNGHub  # noqa: E402
from agsim.core.types import Twist  # noqa: E402
from agsim.robots import make_robot  # noqa: E402
from agsim.robots.base import Command  # noqa: E402

pytestmark = pytest.mark.verification


def _pt_seg(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
    return np.linalg.norm(p - (a + t * ab))


def test_ground_robot_never_penetrates_trunk():
    env = build("environment", {"type": "orchard", "rows": 1, "trees_per_row": 2, "architecture": "standard",
                                "terrain": {"roughness": 0.0}, "raycaster": "numba"}, rng_hub=RNGHub(0))
    env.reset(0)
    g = env.geometry
    tree = env.trees()[0]
    tx, ty = tree["pos"][0], tree["pos"][1]
    # trunk = thickest rigid capsule of that tree
    own = np.nonzero((g.capsule_owner == tree["id"]) & g.capsule_rigid)[0]
    c = own[np.argmax(g.capsule_radius[own])]
    a0, a1, rc = g.capsule_p0[c].astype(float), g.capsule_p1[c].astype(float), float(g.capsule_radius[c])
    r = make_robot("small_4w_arm", "s", 0, {"pose": (tx - 2.5, ty, 0, 0, 0, 0)})
    r.apply_command(Command(twist=Twist(vx=0.8, wz=0.0)))
    worst = np.inf
    collided = False
    for k in range(800):
        r.step(0.01, env)
        collided |= bool(r.state.collided)
        for (x, y, zlo, zhi, rr) in r.collision_circles():
            # sample the cylinder axis at a few heights against the trunk capsule
            for z in np.linspace(zlo, zhi, 5):
                worst = min(worst, _pt_seg(np.array([x, y, z]), a0, a1) - (rr + rc))
    assert collided, "robot driven straight at a trunk must report a collision"
    assert worst > -1e-6, worst
    assert abs(r.state.twist.vx) < 1e-9 or r.state.collided


@pytest.mark.parametrize("kind", ["small_4w_arm", "tank_arm", "drone_picker", "large_4w_platform"])
def test_arm_respects_joint_limits_and_speeds(kind):
    r = make_robot(kind, "a", 0, {"pose": (0, 0, 1.5 if kind.startswith("drone") else 0, 0, 0, 0)})
    env = FlatEnv()
    arm = r.arms[0]
    lo, hi, vmax = np.asarray(arm.joint_lower), np.asarray(arm.joint_upper), np.asarray(arm.joint_vmax)
    sl = r.arm_slices[0]
    rng = np.random.default_rng(1)
    dt = 0.01
    q_prev = np.asarray(r.state.joint_pos, float)[sl].copy()
    for seg in range(6):
        tgt = np.array([r.state.pose.x, r.state.pose.y, r.state.pose.z]) + rng.uniform([-2, -2, -1], [2, 2, 3])
        r.apply_command(Command(ee_target=tgt, arm=0))
        for _ in range(60):
            if kind.startswith("drone"):
                r.command.twist = Twist()
            r.step(dt, env)
            q = np.asarray(r.state.joint_pos, float)[sl]
            assert np.all(q >= lo - 1e-9) and np.all(q <= hi + 1e-9), (kind, q, lo, hi)
            assert np.all(np.abs(q - q_prev) <= vmax * dt * (1 + 1e-6) + 1e-12), (kind, (q - q_prev) / dt, vmax)
            q_prev = q.copy()


def test_arm_reaches_reachable_target():
    r = make_robot("small_4w_arm", "a", 0, {"pose": (0, 0, 0, 0, 0, 0)})
    env = FlatEnv()
    for _ in range(5):
        r.step(0.01, env)
    ee0 = np.asarray(r.ee_world(0), float)
    tgt = ee0 + np.array([0.10, 0.08, 0.10])
    r.apply_command(Command(ee_target=tgt, arm=0))
    for _ in range(400):
        r.step(0.01, env)
    assert np.linalg.norm(np.asarray(r.ee_world(0)) - tgt) < 0.02


@pytest.mark.parametrize("kind", ["drone_scout", "small_4w_arm"])
def test_twist_is_body_frame(kind):
    """robots.md §3b: state.twist linear velocity is in base_link for every kind."""
    yaw = np.pi / 2
    drone = kind.startswith("drone")
    r = make_robot(kind, "t", 0, {"pose": (0, 0, 2.0 if drone else 0.0, 0, 0, yaw)})
    env = FlatEnv()
    # drone Command.twist is a WORLD-frame set-point: fly world +y (= body +x at yaw pi/2)
    cmd = Command(twist=Twist(vx=0.0, vy=1.0)) if drone else Command(twist=Twist(vx=0.5))
    r.apply_command(cmd)
    for _ in range(500):
        r.step(0.01, env)
    tw = r.state.twist
    assert tw.vx > 0.4, (tw.vx, tw.vy)
    assert abs(tw.vy) < 0.1 * abs(tw.vx)
