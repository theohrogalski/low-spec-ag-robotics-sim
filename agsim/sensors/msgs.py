"""Sensor message dataclasses. 1:1 mapping to ROS 2 messages (see agsim.ros.convert).

All carry ``stamp`` (sim seconds) and ``frame_id``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Header:
    stamp: float
    frame_id: str


@dataclass
class ImageMsg:                       # sensor_msgs/Image (rgb8)
    header: Header
    data: np.ndarray                  # (H,W,3) uint8
    K: np.ndarray                     # (3,3) intrinsics


@dataclass
class DepthMsg:                       # sensor_msgs/Image (32FC1, metres, NaN invalid)
    header: Header
    data: np.ndarray                  # (H,W) float32
    K: np.ndarray


@dataclass
class Detection:
    fruit_id: int                     # ground-truth id (-1 for false positive); brains must NOT
                                      # use it for decisions except via data association tools
    bbox: tuple[float, float, float, float]   # u_min, v_min, u_max, v_max (pixels)
    score: float
    position: np.ndarray              # estimated 3D centre (world) from depth, noisy
    position_cov: np.ndarray          # (3,3)
    visibility: float                 # true visible fraction (for analysis only)
    ripeness_est: float
    label: str = "fruit"


@dataclass
class DetectionsMsg:                  # agsim_interfaces/FruitDetections (vision_msgs-like)
    header: Header
    detections: list[Detection] = field(default_factory=list)
    camera_pose: np.ndarray = field(default_factory=lambda: np.zeros(6))  # x,y,z,r,p,y world


@dataclass
class LaserScanMsg:                   # sensor_msgs/LaserScan
    header: Header
    angle_min: float
    angle_max: float
    angle_increment: float
    range_min: float
    range_max: float
    ranges: np.ndarray                # (N,) float32, inf = no return
    intensities: np.ndarray | None = None


@dataclass
class PointCloudMsg:                  # sensor_msgs/PointCloud2 (xyz + intensity)
    header: Header
    points: np.ndarray                # (N,3) float32 in sensor frame
    intensity: np.ndarray | None = None


@dataclass
class ImuMsg:                         # sensor_msgs/Imu
    header: Header
    orientation: np.ndarray           # quaternion x,y,z,w (from AHRS, noisy)
    angular_velocity: np.ndarray      # rad/s body
    linear_acceleration: np.ndarray   # m/s^2 specific force body
    orientation_cov: np.ndarray = field(default_factory=lambda: np.eye(3) * 1e-3)
    angular_velocity_cov: np.ndarray = field(default_factory=lambda: np.eye(3) * 1e-4)
    linear_acceleration_cov: np.ndarray = field(default_factory=lambda: np.eye(3) * 1e-2)


@dataclass
class NavSatMsg:                      # sensor_msgs/NavSatFix (+ local ENU for convenience)
    header: Header
    latitude: float
    longitude: float
    altitude: float
    enu: np.ndarray                   # (3,) local metres
    covariance: np.ndarray            # (3,3)
    fix_type: int                     # 0 none, 1 single, 2 DGPS, 4 RTK fixed, 5 RTK float
    num_sats: int = 0


@dataclass
class OdometryMsg:                    # nav_msgs/Odometry
    header: Header
    child_frame_id: str
    pose: np.ndarray                  # x,y,z,roll,pitch,yaw (dead-reckoned)
    twist: np.ndarray                 # vx,vy,vz,wx,wy,wz body
    pose_cov: np.ndarray = field(default_factory=lambda: np.eye(6) * 1e-2)
    twist_cov: np.ndarray = field(default_factory=lambda: np.eye(6) * 1e-2)


@dataclass
class BatteryMsg:                     # sensor_msgs/BatteryState
    header: Header
    percentage: float
    voltage: float
    current: float


@dataclass
class ForceTorqueMsg:                 # geometry_msgs/WrenchStamped (wrist F/T)
    header: Header
    force: np.ndarray
    torque: np.ndarray


@dataclass
class AltitudeMsg:                    # sensor_msgs/FluidPressure + derived altitude (barometer)
    header: Header
    altitude: float                   # m, barometric altitude in map frame (z, up)
    pressure: float                   # Pa (ISA standard atmosphere from altitude)
    variance: float                   # m^2 reported altitude variance
