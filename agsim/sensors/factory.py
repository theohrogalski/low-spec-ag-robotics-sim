"""Build a robot's sensor suite + estimator. OWNER: sensors team.

``build_sensors_for(robot, sensor_cfgs=None, rng_hub=None, raycaster=None)``
returns ``{name: Sensor}``.

* Defaults per robot kind (``default_sensor_cfgs(kind)``):
    drone   : imu (bmi088), gnss, baro, battery (6S), camera (rgbd_camera,
              render off) + detector (fruit_detector)
    ground  : imu (adis16470), gnss, wheel_odom (tracked/skid/ackermann preset by
              kind), lidar2d (+ lidar3d on large_4w), battery, camera + detector,
              ft_sensor + side pick detectors detector_left/right (topics
              camera_{left,right}/detections) if the robot has arms
* ``sensor_cfgs`` (dict name -> cfg dict, or list of cfgs with ``name``)
  is deep-merged over the defaults; a cfg ``None`` / ``{"enabled": False}``
  removes/disables a default. Each cfg has ``type`` (registry "sensor" name).
* Mount: cfg ``frame`` (URDF sensor frame name) or the first entry of
  ``robot.spec.sensor_frames`` whose name contains one of the type's
  keywords (camera: camera/cam/rgbd; lidar: lidar/laser/velodyne/scan;
  imu: imu; gnss: gnss/gps/antenna; baro: baro/imu); explicit
  ``mount_xyz`` / ``mount_rpy`` in cfg override. Fallback mounts are
  sensible kind-specific defaults (camera forward on a mast / under drone).
  The detector reuses the camera's mount, intrinsics and parent_link.
* RNG stream per sensor: ``rng_hub.get(f"sensor/{robot.id}/{name}")``.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from agsim.core.config import deep_merge
from agsim.core.registry import build
from agsim.core.rng import RNGHub
from agsim.sensors.estimation import Estimator
from agsim.sensors.odometry import preset_for_kind

# preferred exact URDF frame names first (robots team: camera_link, imu_link,
# gnss_link, lidar_link, <arm>_tcp), then substring keywords. Optical frames are
# never used as mounts (the mount convention is REP-103 camera_link).
FRAME_KEYWORDS = {
    "rgbd_camera": ("camera_link", "camera", "rgbd"),
    "fruit_detector": ("camera_link", "camera", "rgbd"),
    "lidar2d": ("lidar_link", "laser", "scan", "lidar"),
    "lidar3d": ("lidar_link", "velodyne", "lidar"),
    "imu": ("imu_link", "imu"),
    "gnss": ("gnss_link", "gnss", "gps", "antenna"),
    "baro": ("imu_link", "baro", "imu"),
    "ft_sensor": ("arm0_tcp", "tcp", "wrist_ft", "tool0"),
}

CAMERA_COMMON = {"width": 96, "height": 72, "hfov_deg": 69.0}


def default_sensor_cfgs(kind: str, n_arms: int = 0) -> dict:
    k = (kind or "").lower()
    if "drone" in k:
        cam = dict(CAMERA_COMMON, type="rgbd_camera", rate_hz=10.0, render_images=False,
                   mount_xyz=(0.12, 0.0, -0.05), mount_rpy=(0.0, 0.0, 0.0))
        out = {
            "imu": {"type": "imu", "preset": "bmi088", "rate_hz": 200.0},
            "gnss": {"type": "gnss", "rate_hz": 10.0, "mount_xyz": (0.0, 0.0, 0.08)},
            "baro": {"type": "baro", "rate_hz": 50.0, "extra_noise": 0.1},
            "battery": {"type": "battery", "n_cells": 6, "r_pack": 0.03},
            "camera": cam,
            "detector": dict(cam, type="fruit_detector", rate_hz=5.0, camera="camera"),
        }
        if n_arms > 0:
            # eye-in-hand camera on the picking arm (moves with it): close-range, low
            # depth noise view for the final visual servo (flying pickers' suction cups
            # need ~1-2 cm accuracy; the body camera sees the fruit from ~0.7 m).
            out["detector_wrist"] = dict(
                CAMERA_COMMON, type="fruit_detector", rate_hz=10.0, max_range=1.2, hfov_deg=87.0,
                topic="wrist_camera/detections", mount_override=True,
                parent_link="arm0_wrist_camera_link", mount_xyz=(0.0, 0.0, 0.0), mount_rpy=(0.0, 0.0, 0.0))
        return out
    cam = dict(CAMERA_COMMON, type="rgbd_camera", rate_hz=10.0, render_images=False,
               mount_xyz=(0.2, 0.0, 1.2), mount_rpy=(0.0, 0.1, 0.0))
    out = {
        "imu": {"type": "imu", "preset": "adis16470", "rate_hz": 200.0},
        "gnss": {"type": "gnss", "rate_hz": 10.0, "mount_xyz": (0.0, 0.0, 1.5)},
        "odom": {"type": "wheel_odom", "rate_hz": 50.0, "preset": preset_for_kind(k)},
        "lidar": {"type": "lidar2d", "rate_hz": 10.0, "mount_xyz": (0.3, 0.0, 0.4)},
        "battery": {"type": "battery", "n_cells": 14, "r_pack": 0.08},
        "camera": cam,
        "detector": dict(cam, type="fruit_detector", rate_hz=5.0, camera="camera"),
    }
    if "large" in k:
        out["lidar3d"] = {"type": "lidar3d", "rate_hz": 10.0, "mount_xyz": (0.0, 0.0, 2.2)}
    if n_arms > 0:
        out["wrist_ft"] = {"type": "ft_sensor", "rate_hz": 100.0}
        # Side-looking pick cameras (eye-to-hand) covering the arm workspace on both
        # sides: the forward camera cannot see the canopy beside the robot, and fruit
        # must be re-detected at pick time (belief positions carry the localisation
        # drift between scan and pick). Mast-mounted (D435-like 87 deg HFOV), pitched
        # up ~11 deg: at 0.8 m from the canopy they cover ~0.6-1.9 m fruit height.
        large = "large" in k
        for side, sgn in (("left", 1.0), ("right", -1.0)):
            out[f"detector_{side}"] = dict(
                CAMERA_COMMON, type="fruit_detector", rate_hz=5.0, max_range=2.5, hfov_deg=87.0,
                topic=f"camera_{side}/detections", mount_override=True,
                mount_xyz=(0.0, sgn * (0.8 if large else 0.3), 1.6 if large else 1.0),
                mount_rpy=(0.0, -0.1 if large else -0.2, sgn * math.pi / 2))
    return out


def _find_frame(frames: dict, keywords) -> str | None:
    if keywords and keywords[0] in frames:
        return keywords[0]
    cands = [n for n in frames if "optical" not in n.lower() and "wrist" not in n.lower()]
    for kw in keywords[1:]:
        for name in cands:
            if kw in name.lower():
                return name
    return None


def _normalise(sensor_cfgs) -> dict:
    if sensor_cfgs is None:
        return {}
    if isinstance(sensor_cfgs, list):
        return {c.get("name", c["type"]): c for c in sensor_cfgs}
    return dict(sensor_cfgs)


def resolve_sensor_cfgs(robot, sensor_cfgs=None, raycaster: str | None = None) -> dict:
    """Merged per-sensor configs (with resolved mount_xyz / mount_rpy)."""
    spec = getattr(robot, "spec", None)
    kind = getattr(spec, "kind", "")
    cfgs = default_sensor_cfgs(kind, int(getattr(spec, "n_arms", 0) or 0))
    user_cfgs = _normalise(sensor_cfgs)
    for name, c in user_cfgs.items():
        if c is None:
            cfgs.pop(name, None)
        elif name in cfgs:
            cfgs[name] = deep_merge(cfgs[name], c)
        else:
            cfgs[name] = copy.deepcopy(c)
    frames = dict(getattr(spec, "sensor_frames", {}) or {})
    for name, c in cfgs.items():
        if raycaster and "raycaster" not in c:
            c["raycaster"] = raycaster
        if c.get("type") == "fruit_detector" and c.get("camera") in cfgs:
            cam = cfgs[c["camera"]]
            user = user_cfgs.get(name) or {}
            for key in ("mount_xyz", "mount_rpy", "frame", "parent_link", "width", "height", "hfov_deg"):
                if key in cam and key not in user:
                    c[key] = cam[key]
        fr = c.get("frame") or _find_frame(frames, FRAME_KEYWORDS.get(c.get("type"), (name,)))
        if fr and fr in frames and "mount_override" not in c:
            xyz, rpy = frames[fr]
            c["mount_xyz"], c["mount_rpy"] = tuple(xyz), tuple(rpy)
            c.setdefault("frame_id", fr)
    return cfgs


def build_sensors_for(robot, sensor_cfgs=None, rng_hub: RNGHub | None = None,
                      raycaster: str | None = None) -> dict:
    rng_hub = rng_hub or RNGHub(0)
    rid = getattr(robot, "id", "robot")
    out = {}
    for name, c in resolve_sensor_cfgs(robot, sensor_cfgs, raycaster).items():
        c = dict(c)
        xyz = c.pop("mount_xyz", (0.0, 0.0, 0.0))
        rpy = c.pop("mount_rpy", (0.0, 0.0, 0.0))
        s = build("sensor", c, name=name, mount_xyz=xyz, mount_rpy=rpy,
                  rng=rng_hub.get(f"sensor/{rid}/{name}"))
        out[name] = s
    return out


def build_estimator_for(robot, sensors: dict | None = None, cfg: dict | None = None) -> Estimator:
    """Estimator matched to the robot's IMU preset, IMU mount rotation and GNSS lever arm."""
    cfg = dict(cfg or {})
    for s in (sensors or {}).values():
        t = getattr(s, "_registry_name", "")
        if t == "imu":
            cfg.setdefault("imu_preset", s.cfg.get("preset", "bmi088"))
            cfg.setdefault("imu_mount_R", s._R_mount)
        elif t == "gnss":
            cfg.setdefault("gnss_lever_arm", np.asarray(s.mount.position))
    est = Estimator(cfg, getattr(robot, "spec", None))
    if getattr(robot, "state", None) is not None:
        est.reset(robot.state.pose)
    return est
