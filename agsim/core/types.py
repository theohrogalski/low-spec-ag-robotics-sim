"""Core value types shared across every subsystem.

Conventions (match ROS REP-103):
  * world frame "map": x east, y north, z up, metres, SI units everywhere
  * body frame "base_link": x forward, y left, z up
  * angles in radians, yaw about +z, quaternions as (x, y, z, w)
  * time in seconds of *simulation* time (float64)

Hot-path data is stored as numpy arrays (structure-of-arrays). These small
dataclasses are for per-robot / per-message values only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np


@dataclass
class Pose:
    """6-DoF pose. Orientation as roll/pitch/yaw (ZYX intrinsic)."""
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    def rotation_matrix(self) -> np.ndarray:
        return rpy_to_matrix(self.roll, self.pitch, self.yaw)

    def quaternion(self) -> np.ndarray:
        return rpy_to_quat(self.roll, self.pitch, self.yaw)

    def transform_point(self, p_body: np.ndarray) -> np.ndarray:
        """Body-frame point(s) (...,3) -> world frame."""
        return np.asarray(p_body) @ self.rotation_matrix().T + self.position

    def inverse_transform_point(self, p_world: np.ndarray) -> np.ndarray:
        return (np.asarray(p_world) - self.position) @ self.rotation_matrix()

    def copy(self) -> "Pose":
        return Pose(self.x, self.y, self.z, self.roll, self.pitch, self.yaw)


@dataclass
class Twist:
    """Velocity. Linear in body frame for ground robots, world frame for
    drones (documented per robot); angular = body rates (p, q, r)."""
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    wx: float = 0.0
    wy: float = 0.0
    wz: float = 0.0

    def as_array(self) -> np.ndarray:
        return np.array([self.vx, self.vy, self.vz, self.wx, self.wy, self.wz])


class FruitState(IntEnum):
    """Lifecycle of a single fruit (stored as int8 in FruitField.state)."""
    ON_TREE = 0
    GRASPED = 1          # held by an end effector, still attached
    DETACHED_HELD = 2    # detached, in gripper
    IN_BIN = 3           # successfully harvested
    DROPPED = 4          # fell to ground (lost; possibly knocked off)
    DAMAGED = 5          # harvested but bruised beyond market grade


class RobotKind(str):
    DRONE = "drone"
    TANK = "tank"
    SMALL_4W = "small_4w"
    LARGE_4W = "large_4w"


@dataclass
class Task:
    """Unit of work handed out by a Coordinator.

    kind: 'scout_tree' | 'harvest_fruit' | 'harvest_tree_side' | 'transport'
          | 'goto' | 'recharge' | 'unload'
    """
    id: int
    kind: str
    target: np.ndarray = field(default_factory=lambda: np.zeros(3))
    tree_id: int = -1
    fruit_ids: list[int] = field(default_factory=list)
    side: int = 0                 # +1 / -1 side of row for tree tasks
    priority: float = 1.0
    deadline: float = float("inf")
    assigned_to: str | None = None
    status: str = "open"          # open | assigned | active | done | failed
    meta: dict = field(default_factory=dict)


# ---------------------------------------------------------------- math utils
def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def rpy_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.array([
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ])


def quat_to_rpy(q: np.ndarray) -> tuple[float, float, float]:
    x, y, z, w = q
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return float(roll), float(pitch), float(yaw)


def wrap_angle(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi
