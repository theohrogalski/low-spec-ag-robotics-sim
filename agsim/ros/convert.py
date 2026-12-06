"""Dataclass <-> ROS 2 message converters (OWNER: ros team).

Every AgSim message dataclass (``agsim.sensors.msgs``, ``Command``, ``Task``,
``FruitBelief``, ``BrainEvent``, snapshot robot dicts, metrics dicts) has a
``to_ros`` / ``from_ros`` pair here. Generic entry points:

    ros_msg = to_ros(obj)                 # dispatch on type(obj)
    obj     = from_ros(ros_msg)           # dispatch on type(ros_msg)

Wire types (see ``PY_TO_ROS``):

=====================  =======================================  ==========
dataclass              ROS type                                 lossless?
=====================  =======================================  ==========
ImageMsg (rgb8)        sensor_msgs/Image (+ CameraInfo for K)   yes (K via CameraInfo)
DepthMsg (32FC1)       sensor_msgs/Image (+ CameraInfo for K)   yes (K via CameraInfo)
DetectionsMsg          agsim_interfaces/FruitDetections         yes (float32 fields)
LaserScanMsg           sensor_msgs/LaserScan                    yes (None<->empty intensities)
PointCloudMsg          sensor_msgs/PointCloud2 (x,y,z[,intensity] float32) yes
ImuMsg                 sensor_msgs/Imu                          yes
NavSatMsg              sensor_msgs/NavSatFix                    enu/fix_type/num_sats via
                                                                ``navsat_extra`` (see below)
OdometryMsg            nav_msgs/Odometry                        yes (rpy via quaternion)
BatteryMsg             sensor_msgs/BatteryState                 yes (percentage 0..1)
ForceTorqueMsg         geometry_msgs/WrenchStamped              yes
AltitudeMsg (baro)     agsim_interfaces/Altitude                yes
Command                agsim_interfaces/RobotCommand            yes
Task / list[Task]      agsim_interfaces/HarvestTask / TaskArray yes (meta as JSON)
FruitBelief            agsim_interfaces/FruitBelief             yes (dtype per field)
BrainEvent / dict      agsim_interfaces/HarvestEvent            yes (data as JSON)
metrics dict           agsim_interfaces/FleetMetrics            numeric keys + JSON
robot snapshot dict    agsim_interfaces/RobotStatus             fields listed in msg
float (sim time)       rosgraph_msgs/Clock                      ns resolution
bool                   std_msgs/Bool                            yes
str                    std_msgs/String                          yes
=====================  =======================================  ==========

NavSatFix cannot carry ENU/fix_type/num_sats. fix_type and num_sats are encoded
in standard fields:
``status.service`` low byte = fix_type, high byte = num_sats; the local ENU is
NOT transmitted but recomputed from lat/lon/alt with the same model
as the sensor (WGS84 ECEF tangent plane at ``GEO_ORIGIN``; sub-mm), unless the
receiving side calls ``from_ros(msg, enu=...)``. NavSatStatus.status follows
ROS semantics (-1 no fix, 0 fix, 1 SBAS(=DGPS), 2 GBAS(=RTK)).

Time: ``Header.stamp`` (float seconds) <-> builtin_interfaces/Time (sec, nanosec),
rounded to the nearest ns.

Performance: images / depth / point clouds / scans go through ``array.array``
``frombytes`` (a single memcpy) and back via ``np.frombuffer`` (zero copy);
there are no per-element Python loops on any hot path.
"""
from __future__ import annotations

import array
import json
import math
from typing import Any

import numpy as np

from agsim.ros import ensure_interfaces

ensure_interfaces()

from builtin_interfaces.msg import Time  # noqa: E402
from geometry_msgs.msg import (Point, Quaternion, TransformStamped, Twist as RosTwist,
                               Vector3, WrenchStamped)
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import (BatteryState, CameraInfo, Image, Imu, LaserScan, NavSatFix,
                             NavSatStatus, PointCloud2, PointField)
from std_msgs.msg import Bool, Header as RosHeader, String
from tf2_msgs.msg import TFMessage

from agsim_interfaces.msg import (Altitude, FleetMetrics, FleetStatus, FruitBelief as RosFruitBelief,
                                  FruitDetection, FruitDetections, HarvestEvent, HarvestTask,
                                  RobotCommand, RobotStatus, TaskArray)

from agsim.core.types import Pose, Task, Twist, quat_to_rpy, rpy_to_quat
from agsim.robots.base import Command
from agsim.sensors.msgs import (AltitudeMsg, BatteryMsg, DepthMsg, Detection, DetectionsMsg, ForceTorqueMsg,
                                Header, ImageMsg, ImuMsg, LaserScanMsg, NavSatMsg, OdometryMsg,
                                PointCloudMsg)

# Geodetic origin of the local ENU frame (lat deg, lon deg, h m, WGS84). Default matches
# agsim.sensors.gnss.LocalENU; override with ``set_geo_origin`` (or GnssSensor cfg origin).
GEO_ORIGIN = [38.5382, -121.7617, 16.0]
_WGS_A = 6378137.0
_WGS_F = 1 / 298.257223563
_WGS_E2 = _WGS_F * (2 - _WGS_F)


def set_geo_origin(lat: float, lon: float, alt: float = 0.0) -> None:
    GEO_ORIGIN[:] = [float(lat), float(lon), float(alt)]


def _geo_to_ecef(lat, lon, h) -> np.ndarray:
    la, lo = math.radians(lat), math.radians(lon)
    n = _WGS_A / math.sqrt(1 - _WGS_E2 * math.sin(la) ** 2)
    return np.array([(n + h) * math.cos(la) * math.cos(lo), (n + h) * math.cos(la) * math.sin(lo),
                     (n * (1 - _WGS_E2) + h) * math.sin(la)])


def _ecef_to_geo(p) -> tuple[float, float, float]:
    x, y, z = p
    lon = math.atan2(y, x)
    r = math.hypot(x, y)
    lat = math.atan2(z, r * (1 - _WGS_E2))
    h = 0.0
    for _ in range(8):
        n = _WGS_A / math.sqrt(1 - _WGS_E2 * math.sin(lat) ** 2)
        h = r / math.cos(lat) - n
        lat = math.atan2(z, r * (1 - _WGS_E2 * n / (n + h)))
    return math.degrees(lat), math.degrees(lon), h


def _enu_R(lat, lon) -> np.ndarray:
    la, lo = math.radians(lat), math.radians(lon)
    sl, cl, so, co = math.sin(la), math.cos(la), math.sin(lo), math.cos(lo)
    return np.array([[-so, co, 0.0], [-sl * co, -sl * so, cl], [cl * co, cl * so, sl]])


def geodetic_to_enu(lat: float, lon: float, alt: float) -> np.ndarray:
    """WGS84 geodetic -> local ENU (m) at ``GEO_ORIGIN`` (exact ECEF tangent plane)."""
    lat0, lon0, h0 = GEO_ORIGIN
    return _enu_R(lat0, lon0) @ (_geo_to_ecef(lat, lon, alt) - _geo_to_ecef(lat0, lon0, h0))


def enu_to_geodetic(enu) -> tuple[float, float, float]:
    lat0, lon0, h0 = GEO_ORIGIN
    return _ecef_to_geo(_geo_to_ecef(lat0, lon0, h0) + _enu_R(lat0, lon0).T @ np.asarray(enu, float))


# ---------------------------------------------------------------- primitives
def _farr(a, typecode: str = "d") -> array.array:
    """numpy-like -> array.array via one memcpy (rclpy accepts it without checks)."""
    dt = {"d": np.float64, "f": np.float32, "i": np.int32, "b": np.int8, "B": np.uint8,
          "q": np.int64}[typecode]
    out = array.array(typecode)
    if a is not None:
        out.frombytes(np.ascontiguousarray(a, dtype=dt).tobytes())
    return out


def _np(seq, dtype=np.float64) -> np.ndarray:
    """ROS sequence (array.array / list / numpy) -> numpy array (copy-free if possible)."""
    if isinstance(seq, array.array):
        return np.frombuffer(seq, dtype=dtype) if len(seq) else np.zeros(0, dtype)
    return np.asarray(seq, dtype=dtype)


def stamp_to_time(t: float) -> Time:
    ns = int(round(float(t) * 1e9))
    if ns < 0:
        ns = 0
    return Time(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)


def time_to_stamp(t: Time) -> float:
    return t.sec + t.nanosec * 1e-9


def header_to_ros(h: Header) -> RosHeader:
    return RosHeader(stamp=stamp_to_time(h.stamp), frame_id=str(h.frame_id))


def header_from_ros(h: RosHeader) -> Header:
    return Header(time_to_stamp(h.stamp), h.frame_id)


def _hdr(stamp: float, frame: str = "map") -> RosHeader:
    return RosHeader(stamp=stamp_to_time(stamp), frame_id=frame)


def _quat(roll, pitch, yaw) -> Quaternion:
    q = rpy_to_quat(roll, pitch, yaw)
    return Quaternion(x=float(q[0]), y=float(q[1]), z=float(q[2]), w=float(q[3]))


def _q2np(q: Quaternion) -> np.ndarray:
    return np.array([q.x, q.y, q.z, q.w])


def _pt(v) -> Point:
    return Point(x=float(v[0]), y=float(v[1]), z=float(v[2]))


def _v3(v) -> Vector3:
    return Vector3(x=float(v[0]), y=float(v[1]), z=float(v[2]))


def _xyz(p) -> np.ndarray:
    return np.array([p.x, p.y, p.z])


def _cov3_to9(c) -> list:
    """3x3 covariance -> row-major 9 floats."""
    return [float(x) for x in np.asarray(c, dtype=np.float64).reshape(9)]


# ---------------------------------------------------------------- images
_ENC = {np.dtype(np.uint8): ("rgb8", 3), np.dtype(np.float32): ("32FC1", 1)}


def image_to_ros(m: ImageMsg | DepthMsg) -> Image:
    d = np.ascontiguousarray(m.data)
    if isinstance(m, DepthMsg) or d.dtype == np.float32:
        d = np.ascontiguousarray(d, dtype=np.float32)
        enc, ch, bpp = "32FC1", 1, 4
    else:
        d = np.ascontiguousarray(d, dtype=np.uint8)
        ch = 1 if d.ndim == 2 else d.shape[2]
        enc, bpp = {1: "mono8", 3: "rgb8", 4: "rgba8"}[ch], 1
    h, w = d.shape[:2]
    img = Image(header=header_to_ros(m.header), height=h, width=w, encoding=enc,
                is_bigendian=0, step=w * ch * bpp)
    buf = array.array("B")
    buf.frombytes(d.tobytes())
    img.data = buf
    return img


def camera_info_to_ros(m: ImageMsg | DepthMsg) -> CameraInfo:
    h, w = m.data.shape[:2]
    K = np.asarray(m.K, dtype=np.float64).reshape(3, 3)
    P = np.zeros((3, 4))
    P[:, :3] = K
    return CameraInfo(header=header_to_ros(m.header), height=h, width=w,
                      distortion_model="plumb_bob", d=[0.0] * 5,
                      k=K.reshape(9).tolist(), r=np.eye(3).reshape(9).tolist(),
                      p=P.reshape(12).tolist())


def image_from_ros(img: Image, info: CameraInfo | None = None, K=None):
    """Image (+ optional CameraInfo or K) -> ImageMsg (uint8) or DepthMsg (32FC1)."""
    if K is None:
        K = np.asarray(info.k, dtype=np.float64).reshape(3, 3) if info is not None else np.eye(3)
    hdr = header_from_ros(img.header)
    if img.encoding == "32FC1":
        d = np.frombuffer(img.data, dtype=np.float32)
        d = d.reshape(img.height, img.step // 4)[:, :img.width]
        return DepthMsg(hdr, d, np.asarray(K, dtype=np.float64))
    ch = {"mono8": 1, "rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4}[img.encoding]
    d = np.frombuffer(img.data, dtype=np.uint8).reshape(img.height, img.step)
    d = d[:, :img.width * ch].reshape(img.height, img.width, ch)
    if ch == 1:
        d = d[:, :, 0]
    if img.encoding.startswith("bgr"):
        d = d[:, :, [2, 1, 0] + ([3] if ch == 4 else [])]
    return ImageMsg(hdr, d, np.asarray(K, dtype=np.float64))


# ---------------------------------------------------------------- point clouds
_PC_XYZ = [PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
           PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
           PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1)]
_PC_I = PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1)


def pointcloud_to_ros(m: PointCloudMsg) -> PointCloud2:
    pts = np.asarray(m.points, dtype=np.float32).reshape(-1, 3)
    n = pts.shape[0]
    if m.intensity is not None:
        buf = np.empty((n, 4), np.float32)
        buf[:, :3] = pts
        buf[:, 3] = np.asarray(m.intensity, dtype=np.float32).reshape(n)
        fields = _PC_XYZ + [_PC_I]
    else:
        buf = np.ascontiguousarray(pts)
        fields = list(_PC_XYZ)
    ps = buf.shape[1] * 4
    pc = PointCloud2(header=header_to_ros(m.header), height=1, width=n, fields=fields,
                     is_bigendian=False, point_step=ps, row_step=ps * n, is_dense=True)
    data = array.array("B")
    data.frombytes(buf.tobytes())
    pc.data = data
    return pc


def pointcloud_from_ros(pc: PointCloud2) -> PointCloudMsg:
    n = pc.width * pc.height
    off = {f.name: f.offset for f in pc.fields}
    if not all(f.datatype == PointField.FLOAT32 for f in pc.fields):
        raise ValueError("only float32 point fields are supported")
    raw = np.frombuffer(pc.data, dtype=np.uint8)
    if n == 0:
        pts = np.zeros((0, 3), np.float32)
        inten = np.zeros(0, np.float32) if "intensity" in off else None
        return PointCloudMsg(header_from_ros(pc.header), pts, inten)
    rows = raw.reshape(n, pc.point_step)
    if pc.point_step % 4 == 0 and all(o % 4 == 0 for o in off.values()):
        f = rows.view(np.float32)            # (n, point_step/4) zero copy
        pts = f[:, [off["x"] // 4, off["y"] // 4, off["z"] // 4]]
        inten = f[:, off["intensity"] // 4].copy() if "intensity" in off else None
    else:  # unaligned layout: structured dtype
        dt = np.dtype({"names": list(off), "formats": [np.float32] * len(off),
                       "offsets": list(off.values()), "itemsize": pc.point_step})
        s = raw.view(dt)
        pts = np.stack([s["x"], s["y"], s["z"]], axis=1)
        inten = s["intensity"].copy() if "intensity" in off else None
    return PointCloudMsg(header_from_ros(pc.header), np.ascontiguousarray(pts), inten)


# ---------------------------------------------------------------- scans, imu, gnss...
def laserscan_to_ros(m: LaserScanMsg) -> LaserScan:
    s = LaserScan(header=header_to_ros(m.header), angle_min=float(m.angle_min),
                  angle_max=float(m.angle_max), angle_increment=float(m.angle_increment),
                  time_increment=0.0, scan_time=0.0, range_min=float(m.range_min),
                  range_max=float(m.range_max))
    s.ranges = _farr(m.ranges, "f")
    s.intensities = _farr(m.intensities, "f")
    return s


def laserscan_from_ros(s: LaserScan) -> LaserScanMsg:
    inten = _np(s.intensities, np.float32) if len(s.intensities) else None
    return LaserScanMsg(header_from_ros(s.header), s.angle_min, s.angle_max, s.angle_increment,
                        s.range_min, s.range_max, _np(s.ranges, np.float32), inten)


def imu_to_ros(m: ImuMsg) -> Imu:
    q = np.asarray(m.orientation, dtype=np.float64)
    return Imu(header=header_to_ros(m.header),
               orientation=Quaternion(x=float(q[0]), y=float(q[1]), z=float(q[2]), w=float(q[3])),
               orientation_covariance=_cov3_to9(m.orientation_cov),
               angular_velocity=_v3(m.angular_velocity),
               angular_velocity_covariance=_cov3_to9(m.angular_velocity_cov),
               linear_acceleration=_v3(m.linear_acceleration),
               linear_acceleration_covariance=_cov3_to9(m.linear_acceleration_cov))


def imu_from_ros(m: Imu) -> ImuMsg:
    return ImuMsg(header_from_ros(m.header), _q2np(m.orientation), _xyz(m.angular_velocity),
                  _xyz(m.linear_acceleration),
                  np.array(m.orientation_covariance, dtype=np.float64).reshape(3, 3),
                  np.array(m.angular_velocity_covariance, dtype=np.float64).reshape(3, 3),
                  np.array(m.linear_acceleration_covariance, dtype=np.float64).reshape(3, 3))


_FIX_TO_STATUS = {0: NavSatStatus.STATUS_NO_FIX, 1: NavSatStatus.STATUS_FIX,
                  2: NavSatStatus.STATUS_SBAS_FIX, 4: NavSatStatus.STATUS_GBAS_FIX,
                  5: NavSatStatus.STATUS_GBAS_FIX}


def navsat_to_ros(m: NavSatMsg) -> NavSatFix:
    ft = int(m.fix_type)
    st = NavSatStatus(status=_FIX_TO_STATUS.get(ft, NavSatStatus.STATUS_FIX),
                      service=(ft & 0xFF) | ((int(m.num_sats) & 0xFF) << 8))
    return NavSatFix(header=header_to_ros(m.header), status=st, latitude=float(m.latitude),
                     longitude=float(m.longitude), altitude=float(m.altitude),
                     position_covariance=_cov3_to9(m.covariance),
                     position_covariance_type=NavSatFix.COVARIANCE_TYPE_KNOWN)


def navsat_from_ros(m: NavSatFix, enu=None) -> NavSatMsg:
    if enu is None:
        enu = geodetic_to_enu(m.latitude, m.longitude, m.altitude)
    return NavSatMsg(header_from_ros(m.header), m.latitude, m.longitude, m.altitude,
                     np.asarray(enu, dtype=np.float64),
                     np.array(m.position_covariance, dtype=np.float64).reshape(3, 3),
                     int(m.status.service & 0xFF), int((m.status.service >> 8) & 0xFF))


def odometry_to_ros(m: OdometryMsg) -> Odometry:
    p = np.asarray(m.pose, dtype=np.float64)
    tw = np.asarray(m.twist, dtype=np.float64)
    o = Odometry(header=header_to_ros(m.header), child_frame_id=m.child_frame_id)
    o.pose.pose.position = _pt(p[:3])
    o.pose.pose.orientation = _quat(*p[3:6])
    o.pose.covariance = _farr(np.asarray(m.pose_cov).reshape(36), "d")
    o.twist.twist.linear = _v3(tw[:3])
    o.twist.twist.angular = _v3(tw[3:6])
    o.twist.covariance = _farr(np.asarray(m.twist_cov).reshape(36), "d")
    return o


def odometry_from_ros(o: Odometry) -> OdometryMsg:
    r, p, y = quat_to_rpy(_q2np(o.pose.pose.orientation))
    pose = np.array([o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z,
                     r, p, y])
    tw = np.concatenate([_xyz(o.twist.twist.linear), _xyz(o.twist.twist.angular)])
    return OdometryMsg(header_from_ros(o.header), o.child_frame_id, pose, tw,
                       np.array(o.pose.covariance, dtype=np.float64).reshape(6, 6),
                       np.array(o.twist.covariance, dtype=np.float64).reshape(6, 6))


def battery_to_ros(m: BatteryMsg) -> BatteryState:
    return BatteryState(header=header_to_ros(m.header), percentage=float(m.percentage),
                        voltage=float(m.voltage), current=float(m.current), present=True,
                        power_supply_technology=BatteryState.POWER_SUPPLY_TECHNOLOGY_LIPO)


def battery_from_ros(m: BatteryState) -> BatteryMsg:
    return BatteryMsg(header_from_ros(m.header), m.percentage, m.voltage, m.current)


def wrench_to_ros(m: ForceTorqueMsg) -> WrenchStamped:
    w = WrenchStamped(header=header_to_ros(m.header))
    w.wrench.force = _v3(m.force)
    w.wrench.torque = _v3(m.torque)
    return w


def wrench_from_ros(w: WrenchStamped) -> ForceTorqueMsg:
    return ForceTorqueMsg(header_from_ros(w.header), _xyz(w.wrench.force), _xyz(w.wrench.torque))


def altitude_to_ros(m: AltitudeMsg) -> Altitude:
    return Altitude(header=header_to_ros(m.header), altitude=float(m.altitude),
                    pressure=float(m.pressure), variance=float(m.variance))


def altitude_from_ros(m: Altitude) -> AltitudeMsg:
    return AltitudeMsg(header_from_ros(m.header), m.altitude, m.pressure, m.variance)


# ---------------------------------------------------------------- detections
def detection_to_ros(d: Detection) -> FruitDetection:
    return FruitDetection(fruit_id=int(d.fruit_id), bbox=[float(x) for x in d.bbox],
                          score=float(d.score), position=_pt(d.position),
                          position_covariance=_cov3_to9(d.position_cov),
                          visibility=float(d.visibility), ripeness_est=float(d.ripeness_est),
                          label=str(d.label))


def detection_from_ros(d: FruitDetection) -> Detection:
    return Detection(int(d.fruit_id), tuple(float(x) for x in d.bbox), float(d.score),
                     _xyz(d.position), np.array(d.position_covariance, dtype=np.float64).reshape(3, 3),
                     float(d.visibility), float(d.ripeness_est), d.label)


def detections_to_ros(m: DetectionsMsg) -> FruitDetections:
    return FruitDetections(header=header_to_ros(m.header),
                           detections=[detection_to_ros(d) for d in m.detections],
                           camera_pose=[float(x) for x in np.asarray(m.camera_pose).reshape(6)])


def detections_from_ros(m: FruitDetections) -> DetectionsMsg:
    return DetectionsMsg(header_from_ros(m.header), [detection_from_ros(d) for d in m.detections],
                         np.array(m.camera_pose, dtype=np.float64))


# ---------------------------------------------------------------- command
def command_to_ros(c: Command, stamp: float = 0.0, frame: str = "") -> RobotCommand:
    t = c.twist
    m = RobotCommand(header=_hdr(stamp, frame), arm=int(c.arm), tool=c.tool or "",
                     pull_force=float(c.pull_force), twist_torque=float(c.twist_torque),
                     target_fruit=int(c.target_fruit), stop=bool(c.stop))
    m.twist = RosTwist(linear=Vector3(x=float(t.vx), y=float(t.vy), z=float(t.vz)),
                       angular=Vector3(x=float(t.wx), y=float(t.wy), z=float(t.wz)))
    if c.low_level is not None:
        m.has_low_level = True
        m.low_level = [float(x) for x in np.asarray(c.low_level).reshape(4)]
    if c.ee_target is not None:
        m.has_ee_target = True
        m.ee_target = _pt(c.ee_target)
    if c.joint_target is not None:
        m.joint_target = _farr(c.joint_target, "d")
    if c.pull_dir is not None:
        m.has_pull_dir = True
        m.pull_dir = _v3(c.pull_dir)
    return m


def command_from_ros(m: RobotCommand) -> Command:
    tw = m.twist
    return Command(
        twist=Twist(tw.linear.x, tw.linear.y, tw.linear.z, tw.angular.x, tw.angular.y, tw.angular.z),
        low_level=np.array(m.low_level, dtype=np.float64) if m.has_low_level else None,
        arm=int(m.arm),
        ee_target=_xyz(m.ee_target) if m.has_ee_target else None,
        joint_target=np.array(m.joint_target, dtype=np.float64) if len(m.joint_target) else None,
        tool=m.tool or None,
        pull_dir=_xyz(m.pull_dir) if m.has_pull_dir else None,
        pull_force=float(m.pull_force), twist_torque=float(m.twist_torque),
        target_fruit=int(m.target_fruit), stop=bool(m.stop))


def twist_to_ros(t: Twist) -> RosTwist:
    return RosTwist(linear=Vector3(x=float(t.vx), y=float(t.vy), z=float(t.vz)),
                    angular=Vector3(x=float(t.wx), y=float(t.wy), z=float(t.wz)))


def twist_from_ros(m: RosTwist) -> Twist:
    return Twist(m.linear.x, m.linear.y, m.linear.z, m.angular.x, m.angular.y, m.angular.z)


# ---------------------------------------------------------------- tasks
def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    if hasattr(o, "__dict__"):
        return {k: v for k, v in vars(o).items() if not k.startswith("_")}
    return repr(o)


def dumps(o) -> str:
    return json.dumps(o, default=_json_default)


def task_to_ros(t: Task) -> HarvestTask:
    m = HarvestTask(id=int(t.id), kind=str(t.kind), target=_pt(np.asarray(t.target).reshape(-1)[:3]),
                    tree_id=int(t.tree_id), side=int(t.side), priority=float(t.priority),
                    deadline=float(t.deadline), assigned_to=t.assigned_to or "",
                    status=str(t.status), meta_json=dumps(t.meta or {}))
    m.fruit_ids = _farr(list(t.fruit_ids), "i")
    return m


def task_from_ros(m: HarvestTask) -> Task:
    return Task(id=int(m.id), kind=m.kind, target=_xyz(m.target), tree_id=int(m.tree_id),
                fruit_ids=[int(x) for x in m.fruit_ids], side=int(m.side),
                priority=float(m.priority), deadline=float(m.deadline),
                assigned_to=m.assigned_to or None, status=m.status,
                meta=json.loads(m.meta_json) if m.meta_json else {})


def tasks_to_ros(tasks, stamp: float = 0.0) -> TaskArray:
    """list[Task] or dict[robot_id, list[Task]] (assigned_to filled from key if None)."""
    out = []
    if isinstance(tasks, dict):
        for rid, lst in tasks.items():
            for t in lst:
                m = task_to_ros(t)
                if not m.assigned_to:
                    m.assigned_to = str(rid)
                out.append(m)
    else:
        out = [task_to_ros(t) for t in tasks]
    return TaskArray(header=_hdr(stamp), tasks=out)


def tasks_from_ros(m: TaskArray) -> list[Task]:
    return [task_from_ros(t) for t in m.tasks]


def tasks_by_robot(tasks: list[Task]) -> dict[str, list[Task]]:
    d: dict[str, list[Task]] = {}
    for t in tasks:
        d.setdefault(t.assigned_to or "", []).append(t)
    return d


# ---------------------------------------------------------------- belief
_BELIEF_FIELDS = [  # name, typecode, numpy dtype, per-row width
    ("est_pos", "d", np.float64, 3), ("cov", "d", np.float64, 9), ("n_obs", "i", np.int32, 1),
    ("last_seen", "d", np.float64, 1), ("status", "b", np.int8, 1),
    ("ripeness", "f", np.float32, 1), ("score", "f", np.float32, 1),
    ("tree_id", "i", np.int32, 1), ("gt_id", "i", np.int32, 1), ("attempts", "i", np.int32, 1),
    ("best_visibility", "f", np.float32, 1)]


def belief_to_ros(b, stamp: float = 0.0) -> RosFruitBelief:
    """FruitBelief (or any object with the same array attributes; may be over-allocated:
    only the first ``b.m`` rows are sent)."""
    m = int(b.m) if hasattr(b, "m") else int(np.asarray(b.est_pos).shape[0])
    msg = RosFruitBelief(header=_hdr(stamp), m=m)
    for name, tc, dt, w in _BELIEF_FIELDS:
        a = getattr(b, name, None)
        if a is None:
            a = np.zeros((m, w), dt)
        setattr(msg, name, _farr(np.asarray(a)[:m].reshape(m * w), tc))
    return msg


def belief_from_ros(msg: RosFruitBelief):
    from agsim.coordination.base import FruitBelief
    m = int(msg.m)
    kw = {}
    for name, tc, dt, w in _BELIEF_FIELDS:
        a = _np(getattr(msg, name), dt).copy()
        if name == "est_pos":
            a = a.reshape(m, 3)
        elif name == "cov":
            a = a.reshape(m, 3, 3)
        kw[name] = a
    return FruitBelief(**kw)


# ---------------------------------------------------------------- events, metrics, status
def event_to_ros(e, stamp: float | None = None) -> HarvestEvent:
    """BrainEvent dataclass or world event dict ({'t','kind','robot'|'robot_id','fruit',...})."""
    from agsim.control.base import BrainEvent
    if isinstance(e, BrainEvent):
        data = dict(e.data)
        fid = data.get("fruit_id", data.get("fruit", -1))
        return HarvestEvent(header=_hdr(e.t), source="brain", robot_id=e.robot_id, kind=e.kind,
                            task_id=int(e.task_id), fruit_id=int(fid) if _isint(fid) else -1,
                            data_json=dumps(data))
    d = dict(e)
    t = float(d.pop("t", stamp or 0.0))
    rid = d.pop("robot_id", d.pop("robot", ""))
    kind = d.pop("kind", None) or d.pop("type", "event")
    src = d.pop("source", None) or d.pop("src", "world")
    tid = d.pop("task_id", -1)
    fid = d.get("fruit_id", d.get("fruit", -1))
    return HarvestEvent(header=_hdr(t), source=str(src), robot_id=str(rid or ""),
                        kind=str(kind), task_id=int(tid) if _isint(tid) else -1,
                        fruit_id=int(fid) if _isint(fid) else -1, data_json=dumps(d))


def _isint(x) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def event_from_ros(m: HarvestEvent):
    """-> BrainEvent if source=='brain' else event dict."""
    data = json.loads(m.data_json) if m.data_json else {}
    t = time_to_stamp(m.header.stamp)
    if m.source == "brain":
        from agsim.control.base import BrainEvent
        return BrainEvent(t, m.robot_id, m.kind, int(m.task_id), data)
    d = {"t": t, "kind": m.kind, "robot_id": m.robot_id, "task_id": int(m.task_id), "source": m.source}
    d.update(data)
    return d


def metrics_to_ros(metrics: dict, stamp: float = 0.0) -> FleetMetrics:
    keys, vals = [], []
    for k, v in metrics.items():
        if isinstance(v, (bool, int, float, np.integer, np.floating)):
            keys.append(str(k))
            vals.append(float(v))
    return FleetMetrics(header=_hdr(stamp), keys=keys, values=vals, json=dumps(metrics))


def metrics_from_ros(m: FleetMetrics) -> dict:
    return json.loads(m.json) if m.json else dict(zip(m.keys, m.values))


def _pose6(p) -> list:
    if isinstance(p, Pose):
        return [float(p.x), float(p.y), float(p.z), float(p.roll), float(p.pitch), float(p.yaw)]
    a = np.asarray(p if p is not None else np.zeros(6), dtype=np.float64).reshape(-1)
    return [float(x) for x in a[:6]] + [0.0] * (6 - min(6, a.size))


def _f(x, default=0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def status_to_ros(r: dict, stamp: float = 0.0) -> RobotStatus:
    """Snapshot robot dict (ARCHITECTURE 'Snapshot schema') -> RobotStatus. Extra optional
    keys: 'twist', 'twist_est', 'pose_cov', 'robot_type', 'estopped', 'footprint_radius',
    'height', 'max_speed', 'instruction'."""
    m = RobotStatus(header=_hdr(stamp), robot_id=str(r.get("id", "")), kind=str(r.get("kind", "")),
                    robot_type=str(r.get("robot_type", "")), index=int(r.get("index", 0)))
    m.pose = _pose6(r.get("pose"))
    m.pose_est = _pose6(r.get("pose_est", r.get("pose")))
    tw = r.get("twist")
    m.twist = _pose6(tw.as_array() if isinstance(tw, Twist) else tw)
    tw = r.get("twist_est")
    m.twist_est = _pose6(tw.as_array() if isinstance(tw, Twist) else tw)
    pc = r.get("pose_cov")
    m.pose_cov = _farr(np.asarray(pc).reshape(36) if pc is not None else np.zeros(36), "d")
    jp = r.get("joint_pos")
    m.joint_pos = _farr(np.asarray(jp).reshape(-1) if jp is not None else None, "d")
    ee = r.get("ee_pos")
    m.ee_pos = [float(x) for x in (np.asarray(ee).reshape(3) if ee is not None else np.zeros(3))]
    m.tool_state = str(r.get("tool_state", "") or "")
    hf = r.get("held_fruit", -1)
    m.held_fruit = int(hf) if hf is not None else -1
    m.battery = _f(r.get("battery", 0.0))
    m.payload = int(r.get("payload", 0) or 0)
    m.payload_capacity = int(r.get("payload_capacity", 0) or 0)
    m.status = str(r.get("status", "") or "")
    m.brain = str(r.get("brain", "") or "")
    m.task = str(r.get("task", "") or "")
    m.collided = bool(r.get("collided", False))
    m.estopped = bool(r.get("estopped", False))
    m.footprint_radius = _f(r.get("footprint_radius", 0.5))
    m.height = _f(r.get("height", 0.5))
    m.max_speed = _f(r.get("max_speed", 0.0))
    m.instruction = str(r.get("instruction", "") or "")
    return m


def status_from_ros(m: RobotStatus) -> dict:
    return {"t": time_to_stamp(m.header.stamp), "id": m.robot_id, "kind": m.kind, "robot_type": m.robot_type, "index": m.index,
            "pose": np.array(m.pose), "twist": np.array(m.twist), "pose_est": np.array(m.pose_est),
            "pose_cov": np.array(m.pose_cov).reshape(6, 6), "twist_est": np.array(m.twist_est),
            "joint_pos": np.array(m.joint_pos, dtype=np.float64), "ee_pos": np.array(m.ee_pos),
            "tool_state": m.tool_state, "held_fruit": m.held_fruit, "battery": float(m.battery),
            "payload": m.payload, "payload_capacity": m.payload_capacity, "status": m.status,
            "brain": m.brain, "task": m.task, "collided": m.collided, "estopped": m.estopped,
            "footprint_radius": float(m.footprint_radius), "height": float(m.height),
            "max_speed": float(m.max_speed), "instruction": m.instruction}


def fleet_status_to_ros(robots: list[dict], stamp: float = 0.0) -> FleetStatus:
    return FleetStatus(header=_hdr(stamp), robots=[status_to_ros(r, stamp) for r in robots])


def fleet_status_from_ros(m: FleetStatus) -> list[dict]:
    return [status_from_ros(r) for r in m.robots]


# ---------------------------------------------------------------- clock & tf
def clock_to_ros(t: float) -> Clock:
    return Clock(clock=stamp_to_time(t))


def clock_from_ros(m: Clock) -> float:
    return time_to_stamp(m.clock)


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> quaternion (x,y,z,w), numerically robust (Shepperd)."""
    m = np.asarray(R, dtype=np.float64)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def quat_to_matrix(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose_to_matrix(p) -> np.ndarray:
    """Pose or (6,) x,y,z,r,p,y -> (4,4)."""
    a = _pose6(p)
    from agsim.core.types import rpy_to_matrix
    T = np.eye(4)
    T[:3, :3] = rpy_to_matrix(a[3], a[4], a[5])
    T[:3, 3] = a[:3]
    return T


def transform_to_ros(T: np.ndarray, parent: str, child: str, stamp: float) -> TransformStamped:
    T = np.asarray(T, dtype=np.float64)
    q = matrix_to_quat(T[:3, :3])
    ts = TransformStamped()
    ts.header = _hdr(stamp, parent)
    ts.child_frame_id = child
    tr = ts.transform.translation
    tr.x, tr.y, tr.z = float(T[0, 3]), float(T[1, 3]), float(T[2, 3])
    ro = ts.transform.rotation
    ro.x, ro.y, ro.z, ro.w = (float(v) for v in q)
    return ts


def transform_from_ros(ts: TransformStamped) -> tuple[np.ndarray, str, str, float]:
    t = ts.transform
    T = np.eye(4)
    T[:3, :3] = quat_to_matrix(_q2np(t.rotation))
    T[:3, 3] = _xyz(t.translation)
    return T, ts.header.frame_id, ts.child_frame_id, time_to_stamp(ts.header.stamp)


# ---------------------------------------------------------------- dispatch tables
PY_TO_ROS: dict[type, tuple[type, Any]] = {
    ImageMsg: (Image, image_to_ros),
    DepthMsg: (Image, image_to_ros),
    DetectionsMsg: (FruitDetections, detections_to_ros),
    LaserScanMsg: (LaserScan, laserscan_to_ros),
    PointCloudMsg: (PointCloud2, pointcloud_to_ros),
    ImuMsg: (Imu, imu_to_ros),
    NavSatMsg: (NavSatFix, navsat_to_ros),
    OdometryMsg: (Odometry, odometry_to_ros),
    BatteryMsg: (BatteryState, battery_to_ros),
    ForceTorqueMsg: (WrenchStamped, wrench_to_ros),
    AltitudeMsg: (Altitude, altitude_to_ros),
    Command: (RobotCommand, command_to_ros),
    Task: (HarvestTask, task_to_ros),
    Twist: (RosTwist, twist_to_ros),
    bool: (Bool, lambda b: Bool(data=bool(b))),
    str: (String, lambda s: String(data=s)),
}

ROS_TO_PY: dict[type, Any] = {
    Image: image_from_ros,
    FruitDetections: detections_from_ros,
    LaserScan: laserscan_from_ros,
    PointCloud2: pointcloud_from_ros,
    Imu: imu_from_ros,
    NavSatFix: navsat_from_ros,
    Odometry: odometry_from_ros,
    BatteryState: battery_from_ros,
    WrenchStamped: wrench_from_ros,
    Altitude: altitude_from_ros,
    RobotCommand: command_from_ros,
    HarvestTask: task_from_ros,
    TaskArray: tasks_from_ros,
    RosFruitBelief: belief_from_ros,
    HarvestEvent: event_from_ros,
    FleetMetrics: metrics_from_ros,
    RobotStatus: status_from_ros,
    FleetStatus: fleet_status_from_ros,
    Clock: clock_from_ros,
    RosTwist: twist_from_ros,
    Bool: lambda m: bool(m.data),
    String: lambda m: m.data,
    CameraInfo: lambda m: np.asarray(m.k, dtype=np.float64).reshape(3, 3),
    TFMessage: lambda m: [transform_from_ros(t) for t in m.transforms],
}


def _is_belief(obj) -> bool:
    return all(hasattr(obj, a) for a in ("est_pos", "status", "n_obs", "gt_id"))


def ros_type_for(obj) -> type | None:
    """ROS message class used to carry python object ``obj`` (None if unsupported)."""
    if type(obj) in PY_TO_ROS:
        return PY_TO_ROS[type(obj)][0]
    from agsim.control.base import BrainEvent
    if isinstance(obj, BrainEvent):
        return HarvestEvent
    if _is_belief(obj):
        return RosFruitBelief
    if isinstance(obj, (list, tuple)) and (not obj or isinstance(obj[0], Task)):
        return TaskArray
    if isinstance(obj, dict):
        if obj and all(isinstance(v, list) and all(isinstance(t, Task) for t in v) for v in obj.values()):
            return TaskArray
        if "kind" in obj and ("t" in obj or "robot" in obj or "robot_id" in obj) and "pose" not in obj:
            return HarvestEvent
        if "pose" in obj and "id" in obj:
            return RobotStatus
        return FleetMetrics
    if isinstance(obj, (float, int, np.floating)) and not isinstance(obj, bool):
        return Clock
    for base, (rt, _) in PY_TO_ROS.items():
        if isinstance(obj, base):
            return rt
    return None


def to_ros(obj, stamp: float = 0.0):
    """Convert any supported AgSim python object to its ROS message.
    ``stamp`` is used for header-less objects (Command, tasks, belief, metrics, status)."""
    ft = PY_TO_ROS.get(type(obj))
    if ft is not None:
        if ft[0] is RobotCommand:
            return command_to_ros(obj, stamp)
        return ft[1](obj)
    rt = ros_type_for(obj)
    if rt is HarvestEvent:
        return event_to_ros(obj, stamp)
    if rt is RosFruitBelief:
        return belief_to_ros(obj, stamp)
    if rt is TaskArray:
        return tasks_to_ros(obj, stamp)
    if rt is RobotStatus:
        return status_to_ros(obj, stamp)
    if rt is FleetMetrics:
        return metrics_to_ros(obj, stamp)
    if rt is Clock:
        return clock_to_ros(float(obj))
    if rt is not None:
        for base, (r, fn) in PY_TO_ROS.items():
            if isinstance(obj, base):
                return fn(obj)
    raise TypeError(f"no ROS conversion for {type(obj).__name__}")


def from_ros(msg, **kw):
    fn = ROS_TO_PY.get(type(msg))
    if fn is None:
        raise TypeError(f"no python conversion for {type(msg).__name__}")
    return fn(msg, **kw) if kw else fn(msg)
