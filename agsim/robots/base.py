"""Robot contract. OWNER: robots team.

Every robot is described by a URDF file in ``agsim/robots/urdf/`` (links,
joints, inertials, collision boxes, sensor mount frames, plus an
``<agsim>`` extension block for dynamics parameters). The same URDF is
published on /robot_description so rviz2 shows the real model.

Kinds and base dynamics:
  drone     quadrotor rigid body: thrust + body torques -> 6-DoF, rotor lag,
            drag, wind, battery drain ~ hover power. Carries a light
            arm/gripper or suction tube (Tevel-style flying picker) and/or
            camera for scouting.
  tank      tracked skid-steer: track slip, turning resistance, low ground
            pressure. Small, narrow rows.
  small_4w  small 4-wheel skid-steer (e.g. Husky-class) carrying a 6-DoF arm.
  large_4w  large Ackermann-steered harvest platform (multiple arms, bin,
            bin capacity, slow, wide turning radius).

Command semantics (``Command``):
  base twist: ground -> (vx forward, wz yaw rate) in body frame; Ackermann
              robots convert wz to steering angle (clamped by max_steer).
              drone -> (vx, vy, vz) world-frame velocity setpoint + wz yaw rate,
              tracked by an internal cascaded attitude controller (realistic
              lag/overshoot), OR raw (thrust, tau_x, tau_y, tau_z) if
              ``low_level`` is set.
  ee_target: world-frame end-effector position target for manipulator
             (arm index ``arm``); robot runs IK + joint-velocity limits.
  tool:      'open' | 'close' | 'pull' | 'release' with pull parameters.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from agsim.core.types import Pose, Twist


@dataclass
class Command:
    twist: Twist = field(default_factory=Twist)
    low_level: np.ndarray | None = None       # drone: [thrust N, tx, ty, tz]
    arm: int = 0
    ee_target: np.ndarray | None = None       # (3,) world
    joint_target: np.ndarray | None = None    # alternative to ee_target
    tool: str | None = None                   # open|close|pull|release
    pull_dir: np.ndarray | None = None
    pull_force: float = 0.0
    twist_torque: float = 0.0
    target_fruit: int = -1                    # fruit the tool should act on
    stop: bool = False                        # e-stop / hold


@dataclass
class RobotState:
    pose: Pose = field(default_factory=Pose)
    twist: Twist = field(default_factory=Twist)        # true velocity (body frame, ROS conv.)
    accel_body: np.ndarray = field(default_factory=lambda: np.zeros(3))  # specific force for IMU
    omega_body: np.ndarray = field(default_factory=lambda: np.zeros(3))
    battery: float = 1.0          # state of charge 0..1
    energy_used_j: float = 0.0
    payload: int = 0              # fruits carried
    payload_capacity: int = 0
    joint_pos: np.ndarray = field(default_factory=lambda: np.zeros(0))
    joint_vel: np.ndarray = field(default_factory=lambda: np.zeros(0))
    ee_pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    tool_state: str = "open"      # open | closed | holding
    held_fruit: int = -1
    collided: bool = False
    distance_travelled: float = 0.0
    status: str = "idle"          # free text from brain (shown in GUI)
    last_tool_status: str = ""    # PickOutcome.status of the last env.interact call ('' if none)
    last_pick: dict | None = None # last pick outcome: {'t','phase','fruit_id','ok','status',
                                  #  'applied_force','bruise_added','blocked_by','knocked_off','detail'}
    charging: bool = False        # True while docked at a charging station and charging


@dataclass
class RobotSpec:
    """Static facts parsed from URDF + config."""
    name: str
    kind: str
    urdf_path: str
    mass: float
    footprint: tuple[float, float]           # length, width (m); drone: diameter
    max_speed: float
    max_yaw_rate: float
    capabilities: frozenset                  # {'fly','harvest','scout','transport'}
    n_arms: int = 0
    arm_reach: float = 0.0                   # m, from shoulder
    payload_capacity: int = 0
    battery_wh: float = 100.0
    sensor_frames: dict = field(default_factory=dict)  # frame -> (xyz, rpy) relative to base_link
    params: dict = field(default_factory=dict)          # dynamics params from <agsim> URDF block


class Manipulator(ABC):
    """Serial arm built from URDF joint chain (base_link -> tool0)."""

    n_joints: int
    joint_lower: np.ndarray
    joint_upper: np.ndarray
    joint_vmax: np.ndarray

    @abstractmethod
    def fk(self, q: np.ndarray, base_pose: Pose) -> np.ndarray:
        """Tool tip position, world frame."""

    @abstractmethod
    def fk_all(self, q: np.ndarray, base_pose: Pose) -> np.ndarray:
        """(n_joints+1, 3) joint origins + tip, world frame (for rendering & collision)."""

    @abstractmethod
    def ik(self, target_world: np.ndarray, base_pose: Pose, q0: np.ndarray) -> tuple[np.ndarray, bool]:
        """Numerical IK (damped least squares). Returns (q, success)."""

    def reachable(self, target_world: np.ndarray, base_pose: Pose) -> bool:
        q, ok = self.ik(target_world, base_pose, np.zeros(self.n_joints))
        return ok


class Robot(ABC):
    """A simulated robot. Holds true state; sensors read it, brains command it."""

    def __init__(self, cfg: dict, robot_id: str, index: int):
        self.cfg = cfg
        self.id = robot_id
        self.index = index              # dense index used in FruitField.holder etc.
        self.spec: RobotSpec
        self.state = RobotState()
        self.arms: list[Manipulator] = []
        self.sensors: dict = {}         # name -> Sensor (filled by sim from cfg)
        self.command = Command()

    @property
    def kind(self) -> str:
        return self.spec.kind

    def reset(self, pose: Pose) -> None:
        self.state = RobotState(pose=pose.copy(), payload_capacity=self.spec.payload_capacity)
        if self.arms:
            self.state.joint_pos = np.zeros(self.arms[0].n_joints)
            self.state.joint_vel = np.zeros(self.arms[0].n_joints)

    def apply_command(self, cmd: Command) -> None:
        self.command = cmd

    @abstractmethod
    def step(self, dt: float, env) -> None:
        """Integrate dynamics by dt (base + arm + tool), consume battery, and
        call env.interact(...) for tool actions on fruit."""

    # --- rendering / TF (used by GUI and ROS bridge; data comes from URDF)
    def visuals(self) -> list[dict]:
        """Static list of URDF visual elements:
        [{'link': str, 'type': 'box'|'cylinder'|'sphere', 'size': (3,) | (r,len) | (r,),
          'origin': (4,4) link->visual transform, 'color': (r,g,b,a)}]"""
        return []

    def link_transforms(self) -> dict[str, np.ndarray]:
        """Current world transform (4,4) of every URDF link (base + arm joints + rotors)."""
        return {}

    def footprint_radius(self) -> float:
        l, w = self.spec.footprint
        return 0.5 * float(np.hypot(l, w))
