"""Minimal robot / environment fakes matching the robot & world contracts."""
from __future__ import annotations

import numpy as np

from agsim.core.types import Pose, Twist
from agsim.robots.base import Command, RobotSpec, RobotState
from agsim.sensors.common import GRAVITY
from agsim.world.base import FruitField, SceneGeometry


class FakeRobot:
    def __init__(self, kind="small_4w", pose=None, robot_id="r0", frames=None, n_arms=0):
        self.id = robot_id
        self.index = 0
        self.spec = RobotSpec(name=kind, kind=kind, urdf_path="", mass=50.0, footprint=(1.0, 0.6),
                              max_speed=2.0, max_yaw_rate=1.0, capabilities=frozenset(),
                              n_arms=n_arms, sensor_frames=frames or {})
        self.state = RobotState(pose=pose or Pose())
        self.state.accel_body = np.array([0.0, 0.0, GRAVITY])
        self.command = Command()

    @property
    def kind(self):
        return self.spec.kind

    def link_transforms(self):
        return {}

    def set_kinematics(self, p, v_world, R, a_world, omega_body):
        """Set true state from world-frame kinematics (specific force computed)."""
        from agsim.sensors.common import matrix_to_rpy
        r, pc, y = matrix_to_rpy(R)
        self.state.pose = Pose(*p, r, pc, y)
        vb = R.T @ v_world
        self.state.twist = Twist(*vb, *omega_body)
        self.state.accel_body = R.T @ (np.asarray(a_world) + np.array([0, 0, GRAVITY]))
        self.state.omega_body = np.asarray(omega_body, float)


def make_fruits(pos, radius=0.04, ripeness=0.8):
    pos = np.atleast_2d(np.asarray(pos, float))
    n = pos.shape[0]
    z = np.zeros(n)
    return FruitField(pos=pos, vel=np.zeros((n, 3)), anchor=pos.copy(), stem_len=z + 0.03,
                      radius=np.full(n, radius), mass=np.full(n, 0.2), ripeness=np.full(n, ripeness),
                      detach_force=z + 20, bend_factor=z + 0.5, state=np.zeros(n, np.int8),
                      tree_id=np.zeros(n, np.int32), cluster_id=-np.ones(n, np.int32), bruise=z.copy(),
                      holder=-np.ones(n, np.int32), branch_id=-np.ones(n, np.int32))


class FakeEnv:
    """Geometry + fruit; visibility either a fixed array (``vis``) or a
    reference ray-sampled estimate against geometry."""

    def __init__(self, geometry=None, fruits=None, vis=None):
        self.geometry = geometry or SceneGeometry()
        self.fruits = fruits
        self.vis = vis
        self.vis_calls = []

    def terrain_height(self, x, y):
        return np.zeros_like(np.asarray(x, float))

    def fruits_near(self, p, radius):
        f = self.fruits
        d2 = np.sum((f.pos - p) ** 2, axis=1)
        return np.nonzero((d2 < radius * radius) & (f.state == 0))[0]

    def fruit_visibility(self, eye, ids, n_samples=8):
        self.vis_calls.append(np.asarray(ids).copy())
        if self.vis is not None:
            return np.asarray(self.vis, float)[ids]
        return np.ones(len(ids))


def wall_geometry(x=5.0):
    """Big axis-aligned box whose -x face is at ``x``."""
    return SceneGeometry(box_lo=np.array([[x, -50, -1]], np.float32),
                         box_hi=np.array([[x + 1, 50, 20]], np.float32))
