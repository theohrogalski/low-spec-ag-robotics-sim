"""Sensor contract. OWNER: sensors team.

A Sensor is attached to a robot at a mount frame (from URDF), has a rate,
and produces one message per update from the *true* world + robot state
plus a calibrated error model. Error models must cite the datasheet /
literature numbers they use (see docstrings) and be verifiable
statistically (tests/verification).

Rates are realised exactly: the sim calls ``due(t)``; a 30 Hz camera in a
200 Hz sim fires every 1/30 s with jitter = 0 unless configured.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from agsim.core.types import Pose


class Sensor(ABC):
    msg_type: type
    topic_suffix: str           # e.g. "imu" -> /<robot_id>/imu

    def __init__(self, cfg: dict, name: str, mount_xyz=(0, 0, 0), mount_rpy=(0, 0, 0),
                 rng: np.random.Generator | None = None):
        self.cfg = cfg
        self.name = name
        self.rate_hz = float(cfg.get("rate_hz", 10.0))
        self.mount = Pose(*mount_xyz, *mount_rpy)
        self.rng = rng or np.random.default_rng(0)
        self.enabled = bool(cfg.get("enabled", True))
        self._next_t = 0.0
        self.frame_id = cfg.get("frame_id", name + "_link")

    def due(self, t: float) -> bool:
        if not self.enabled:
            return False
        if t + 1e-9 >= self._next_t:
            self._next_t += 1.0 / self.rate_hz
            if self._next_t < t:               # fell behind (large dt): resync
                self._next_t = t + 1.0 / self.rate_hz
            return True
        return False

    def world_pose(self, robot) -> Pose:
        """Pose of the sensor in world frame = robot pose ∘ mount."""
        R = robot.state.pose.rotation_matrix() @ self.mount.rotation_matrix()
        p = robot.state.pose.transform_point(self.mount.position)
        from scipy.spatial.transform import Rotation
        r, pch, y = Rotation.from_matrix(R).as_euler("xyz")  # extrinsic xyz == intrinsic ZYX rpy
        return Pose(*p, r, pch, y)

    @abstractmethod
    def update(self, t: float, robot, env) -> object:
        """Produce a message (see agsim.sensors.msgs)."""

    def reset(self) -> None:
        self._next_t = 0.0
