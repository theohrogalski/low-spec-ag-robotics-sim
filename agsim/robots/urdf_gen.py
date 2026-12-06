"""Generator for the AgSim robot URDFs. OWNER: robots team.

The committed ``agsim/robots/urdf/*.urdf`` files are produced by this module
(``python -m agsim.robots.urdf_gen``) so that dimensions, inertias (computed
from primitive geometry, see ``_inertia``) and the ``<agsim>`` dynamics block
stay consistent. A unit test checks the committed files are up to date.

Conventions
-----------
* ``base_link`` is a massless root (KDL-friendly). Ground robots: origin on the
  ground plane at the centre of the wheelbase, x forward, z up. Drones: origin
  at the geometric centre of the airframe.
* Only box / cylinder / sphere geometry (the GUI renders those). Cylinders are
  along their local z axis (URDF convention).
* Arms: ``armN_base_link`` ... ``armN_tcp`` (tool centre point). The UR-type
  arms use standard DH: joint k+1's origin is xyz=(a_k, 0, d_k), rpy=(alpha_k,0,0)
  and every arm joint rotates about its local z. This makes the URDF chain
  equal to the textbook DH product Π Rz(θk) Tz(dk) Tx(ak) Rx(αk).

Sources for dimensions / limits are listed in each robot's ``<source>`` tags
and in docs/teams/robots.md.
"""
from __future__ import annotations

import math
import os

import numpy as np
from xml.sax.saxutils import escape

PI = math.pi
URDF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "urdf")


def _f(v) -> str:
    if isinstance(v, (tuple, list, np.ndarray)):
        return " ".join(_f(x) for x in v)
    v = float(v)
    if abs(v) < 1e-12:
        v = 0.0
    s = f"{v:.10g}"
    return s


def _inertia(geom, mass):
    t, s = geom
    if t == "box":
        x, y, z = s
        return (mass * (y * y + z * z) / 12, mass * (x * x + z * z) / 12, mass * (x * x + y * y) / 12)
    if t == "cylinder":
        r, h = s
        a = mass * (3 * r * r + h * h) / 12
        return (a, a, mass * r * r / 2)
    if t == "sphere":
        a = 0.4 * mass * s[0] ** 2
        return (a, a, a)
    raise ValueError(t)


def _geom_xml(geom):
    t, s = geom
    if t == "box":
        return f'<box size="{_f(s)}"/>'
    if t == "cylinder":
        return f'<cylinder radius="{_f(s[0])}" length="{_f(s[1])}"/>'
    return f'<sphere radius="{_f(s[0])}"/>'


def _rpy_z_to(v):
    """rpy rotating local +z onto direction v (for cylinders along a segment)."""
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        return (0.0, 0.0, 0.0)
    x, y, z = v / n
    pitch = math.atan2(math.hypot(x, y), z)        # rotate about y by pitch, then yaw
    yaw = math.atan2(y, x)
    return (0.0, pitch, yaw)


def box(x, y, z):
    return ("box", (x, y, z))


def cyl(r, length):
    return ("cylinder", (r, length))


def sph(r):
    return ("sphere", (r,))


class URDFBuilder:
    def __init__(self, name: str):
        self.name = name
        self.materials: dict[str, tuple] = {}
        self.links: list[str] = []
        self.joints: list[str] = []
        self.agsim: list[str] = []
        self.mass = 0.0

    def material(self, name, rgba):
        self.materials[name] = rgba

    def link(self, name, mass=0.0, visuals=(), collision=True, inertial_geom=None):
        """visuals: list of (geom, xyz, rpy, material). Mass is attributed to
        ``inertial_geom`` (default: first visual) for the inertia tensor."""
        out = [f'  <link name="{name}">']
        visuals = list(visuals)
        if mass > 0:
            g, xyz, rpy = (inertial_geom or visuals[0][:3])
            ixx, iyy, izz = _inertia(g, mass)
            out.append(f'    <inertial>\n      <origin xyz="{_f(xyz)}" rpy="{_f(rpy)}"/>\n'
                       f'      <mass value="{_f(mass)}"/>\n'
                       f'      <inertia ixx="{_f(ixx)}" ixy="0" ixz="0" iyy="{_f(iyy)}" iyz="0" izz="{_f(izz)}"/>\n'
                       f'    </inertial>')
            self.mass += mass
        for g, xyz, rpy, mat in visuals:
            out.append(f'    <visual>\n      <origin xyz="{_f(xyz)}" rpy="{_f(rpy)}"/>\n'
                       f'      <geometry>{_geom_xml(g)}</geometry>\n'
                       f'      <material name="{mat}"/>\n    </visual>')
        if collision is True:
            coll = [v[:3] for v in visuals]
        elif collision:
            coll = collision
        else:
            coll = []
        for g, xyz, rpy in coll:
            out.append(f'    <collision>\n      <origin xyz="{_f(xyz)}" rpy="{_f(rpy)}"/>\n'
                       f'      <geometry>{_geom_xml(g)}</geometry>\n    </collision>')
        out.append("  </link>")
        self.links.append("\n".join(out))

    def joint(self, name, jtype, parent, child, xyz=(0, 0, 0), rpy=(0, 0, 0), axis=(0, 0, 1),
              lower=None, upper=None, velocity=None, effort=None):
        out = [f'  <joint name="{name}" type="{jtype}">',
               f'    <parent link="{parent}"/>', f'    <child link="{child}"/>',
               f'    <origin xyz="{_f(xyz)}" rpy="{_f(rpy)}"/>']
        if jtype != "fixed":
            out.append(f'    <axis xyz="{_f(axis)}"/>')
        if jtype in ("revolute", "prismatic"):
            out.append(f'    <limit lower="{_f(lower)}" upper="{_f(upper)}" velocity="{_f(velocity)}" effort="{_f(effort)}"/>')
        elif jtype == "continuous" and velocity is not None:
            out.append(f'    <limit velocity="{_f(velocity)}" effort="{_f(effort or 100)}"/>')
        out.append("  </joint>")
        self.joints.append("\n".join(out))

    def frame(self, name, parent, xyz=(0, 0, 0), rpy=(0, 0, 0)):
        """Massless fixed frame (sensor mounts, optical frames, tcp)."""
        self.link(name)
        self.joint(f"{name}_joint", "fixed", parent, name, xyz, rpy)

    def param(self, name, value, unit="", source=""):
        extra = (f' unit="{escape(unit)}"' if unit else "") + (f' source="{escape(source, {chr(34): "&quot;"})}"' if source else "")
        self.agsim.append(f'    <param name="{name}" value="{_f(value) if not isinstance(value, str) else value}"{extra}/>')

    def ag(self, line):
        self.agsim.append("    " + line)

    def xml(self, kind, type_name, capabilities, sources):
        mats = "\n".join(f'  <material name="{n}"><color rgba="{_f(c)}"/></material>'
                         for n, c in self.materials.items())
        src = "\n".join(f"    <source>{escape(s)}</source>" for s in sources)
        return (f'<?xml version="1.0"?>\n'
                f'<!-- GENERATED by agsim/robots/urdf_gen.py — edit the generator, not this file. -->\n'
                f'<!-- Total mass {self.mass:.2f} kg. Valid for check_urdf / robot_state_publisher; '
                f'the <agsim> block is ignored by ROS tools. -->\n'
                f'<robot name="{self.name}">\n{mats}\n'
                + "\n".join(self.links) + "\n" + "\n".join(self.joints) + "\n"
                f'  <agsim kind="{kind}" type="{type_name}">\n'
                f'    <capabilities>{" ".join(sorted(capabilities))}</capabilities>\n'
                + "\n".join(self.agsim) + "\n" + src + "\n  </agsim>\n</robot>\n")


def _std_materials(b):
    b.material("frame", (0.15, 0.15, 0.17, 1.0))
    b.material("body_orange", (0.95, 0.55, 0.1, 1.0))
    b.material("body_yellow", (0.95, 0.8, 0.15, 1.0))
    b.material("body_green", (0.2, 0.55, 0.3, 1.0))
    b.material("body_blue", (0.15, 0.35, 0.75, 1.0))
    b.material("rubber", (0.06, 0.06, 0.06, 1.0))
    b.material("metal", (0.65, 0.67, 0.7, 1.0))
    b.material("arm_white", (0.9, 0.92, 0.95, 1.0))
    b.material("arm_blue", (0.3, 0.6, 0.85, 1.0))
    b.material("rotor", (0.2, 0.2, 0.22, 0.45))
    b.material("sensor", (0.05, 0.05, 0.08, 1.0))
    b.material("bin_wood", (0.6, 0.45, 0.25, 1.0))
    b.material("suction", (0.85, 0.2, 0.2, 1.0))


# ====================================================================== sensors
def _camera(b, name, parent, xyz, rpy, mat="sensor", mass=0.0):
    """camera body link + color/depth optical frames (REP-103 optical: z fwd, x right, y down)."""
    b.link(f"{name}_link", mass, [(box(0.03, 0.09, 0.03), (0, 0, 0), (0, 0, 0), mat)], collision=False)
    b.joint(f"{name}_joint", "fixed", parent, f"{name}_link", xyz, rpy)
    b.frame(f"{name}_color_optical_frame", f"{name}_link", (0, 0.0, 0), (-PI / 2, 0, -PI / 2))
    b.frame(f"{name}_depth_optical_frame", f"{name}_link", (0, -0.015, 0), (-PI / 2, 0, -PI / 2))


def _std_sensors(b, parent, imu_xyz, gnss_xyz, lidar_xyz):
    b.link("imu_link", 0.0, [(box(0.02, 0.02, 0.01), (0, 0, 0), (0, 0, 0), "sensor")], collision=False)
    b.joint("imu_joint", "fixed", parent, "imu_link", imu_xyz)
    b.link("gnss_link", 0.0, [(cyl(0.035, 0.015), (0, 0, 0), (0, 0, 0), "metal")], collision=False)
    b.joint("gnss_joint", "fixed", parent, "gnss_link", gnss_xyz)
    b.link("lidar_link", 0.0, [(cyl(0.04, 0.05), (0, 0, 0), (0, 0, 0), "sensor")], collision=False)
    b.joint("lidar_joint", "fixed", parent, "lidar_link", lidar_xyz)


# ====================================================================== arms
UR5E_DH = dict(  # Universal Robots UR5e published DH parameters
    d=(0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996),
    a=(0.0, -0.425, -0.3922, 0.0, 0.0, 0.0),
    alpha=(PI / 2, 0.0, 0.0, PI / 2, -PI / 2, 0.0),
    mass=(3.761, 8.058, 2.846, 1.37, 1.3, 0.365),
    base_mass=4.0,
    radius=(0.06, 0.054, 0.045, 0.038, 0.038, 0.035),
    lower=(-PI, -PI, -2.8, -2 * PI, -2 * PI, -2 * PI),
    upper=(PI, 0.0, 2.8, 2 * PI, 2 * PI, 2 * PI),
    velocity=(PI,) * 6,
    effort=(150, 150, 150, 28, 28, 28),
)
# Compact UR-type arm for the narrow tracked robot (~0.68 m reach), scaled
# between UR3e and UR5e; limits as UR.
COMPACT_DH = dict(
    d=(0.15, 0.0, 0.0, 0.11, 0.09, 0.09),
    a=(0.0, -0.34, -0.30, 0.0, 0.0, 0.0),
    alpha=(PI / 2, 0.0, 0.0, PI / 2, -PI / 2, 0.0),
    mass=(2.0, 3.4, 1.4, 0.8, 0.8, 0.35),
    base_mass=2.0,
    radius=(0.05, 0.045, 0.038, 0.032, 0.032, 0.03),
    lower=(-PI, -PI, -2.8, -2 * PI, -2 * PI, -2 * PI),
    upper=(PI, 0.0, 2.8, 2 * PI, 2 * PI, 2 * PI),
    velocity=(PI,) * 6,
    effort=(56, 56, 28, 12, 12, 12),
)


def _gripper(b, p, tool_parent, length=0.12, mat="metal"):
    """Two-finger gripper body + fingers on tool0; tcp at fingertip centre."""
    b.link(f"{p}_gripper_link", 0.6,
           [(cyl(0.035, 0.06), (0, 0, 0.03), (0, 0, 0), mat),
            (box(0.012, 0.02, length - 0.06), (0.025, 0, 0.06 + (length - 0.06) / 2), (0, 0, 0), "rubber"),
            (box(0.012, 0.02, length - 0.06), (-0.025, 0, 0.06 + (length - 0.06) / 2), (0, 0, 0), "rubber")])
    b.joint(f"{p}_gripper_joint", "fixed", tool_parent, f"{p}_gripper_link")
    b.frame(f"{p}_tcp", f"{p}_gripper_link", (0, 0, length))


def add_dh_arm(b, p, parent, mount_xyz, mount_rpy, dh, mat="arm_white", gripper_len=0.12):
    """Revolute 6-DoF arm from standard DH parameters; links named {p}_link1..6."""
    b.link(f"{p}_base_link", dh["base_mass"], [(cyl(dh["radius"][0] * 1.1, 0.06), (0, 0, 0.03), (0, 0, 0), mat)])
    b.joint(f"{p}_mount_joint", "fixed", parent, f"{p}_base_link", mount_xyz, mount_rpy)
    prev = f"{p}_base_link"
    for k in range(6):
        name = f"{p}_link{k + 1}"
        a, d, r = dh["a"][k], dh["d"][k], dh["radius"][k]
        seg = np.array([a, 0.0, d])
        L = float(np.linalg.norm(seg))
        vis = [(cyl(r, 2.2 * r), (0, 0, 0), (0, 0, 0), "arm_blue" if k % 2 else mat)]
        if L > 1e-9:
            vis.insert(0, (cyl(r * 0.85, L), tuple(seg / 2), _rpy_z_to(seg), mat))
        b.link(name, dh["mass"][k], vis)
        if k == 0:
            xyz, rpy = (0, 0, 0), (0, 0, 0)
        else:
            xyz = (dh["a"][k - 1], 0.0, dh["d"][k - 1])
            rpy = (dh["alpha"][k - 1], 0.0, 0.0)
        b.joint(f"{p}_joint{k + 1}", "revolute", prev, name, xyz, rpy, (0, 0, 1),
                dh["lower"][k], dh["upper"][k], dh["velocity"][k], dh["effort"][k])
        prev = name
    b.frame(f"{p}_tool0", prev, (dh["a"][5], 0, dh["d"][5]), (dh["alpha"][5], 0, 0))
    _gripper(b, p, f"{p}_tool0", gripper_len)
    _camera(b, f"{p}_wrist_camera", f"{p}_tool0", (0.0, -0.06, 0.03), (0, -PI / 2, PI / 2))


# ====================================================================== drones
def _rotor_set(b, n, arm_len, z, prop_r, max_thrust, start_deg, dirs, motor_mass, rotor_mass, arm_mass, km):
    for i in range(n):
        ang = math.radians(start_deg + i * 360.0 / n)
        c, s = math.cos(ang), math.sin(ang)
        b.link(f"arm_{i}_link", arm_mass, [(box(arm_len, 0.028, 0.018), (arm_len / 2, 0, 0), (0, 0, 0), "frame")])
        b.joint(f"arm_{i}_joint", "fixed", "body_link", f"arm_{i}_link", (0, 0, 0), (0, 0, ang))
        b.link(f"motor_{i}_link", motor_mass, [(cyl(0.022 * (1 + arm_len), 0.035), (0, 0, 0), (0, 0, 0), "metal")])
        b.joint(f"motor_{i}_joint", "fixed", f"arm_{i}_link", f"motor_{i}_link", (arm_len, 0, z))
        b.link(f"rotor_{i}", rotor_mass,
               [(cyl(prop_r, 0.006), (0, 0, 0), (0, 0, 0), "rotor"),
                (box(2 * prop_r * 0.98, 0.025, 0.006), (0, 0, 0.004), (0, 0, 0), "frame")],
               collision=[(cyl(prop_r, 0.02), (0, 0, 0), (0, 0, 0))])
        b.joint(f"rotor_{i}_joint", "continuous", f"motor_{i}_link", f"rotor_{i}", (0, 0, 0.025), (0, 0, 0),
                (0, 0, 1), velocity=1000.0, effort=5.0)
        b.ag(f'<rotor joint="rotor_{i}_joint" link="rotor_{i}" dir="{dirs[i]}" max_thrust="{_f(max_thrust)}" '
             f'radius="{_f(prop_r)}" km="{_f(km)}" xy="{_f((arm_len * c, arm_len * s))}"/>')


def _skids(b, half_w, height, length, mass):
    b.link("landing_gear_link", mass,
           [(box(length, 0.012, 0.012), (0, half_w, -height + 0.006), (0, 0, 0), "frame"),
            (box(length, 0.012, 0.012), (0, -half_w, -height + 0.006), (0, 0, 0), "frame"),
            (box(0.012, 0.012, height), (0.25 * length, half_w, -height / 2), (0, 0, 0), "frame"),
            (box(0.012, 0.012, height), (-0.25 * length, half_w, -height / 2), (0, 0, 0), "frame"),
            (box(0.012, 0.012, height), (0.25 * length, -half_w, -height / 2), (0, 0, 0), "frame"),
            (box(0.012, 0.012, height), (-0.25 * length, -half_w, -height / 2), (0, 0, 0), "frame")],
           inertial_geom=(box(length, 2 * half_w, 0.012), (0, 0, -height + 0.006), (0, 0, 0)))
    b.joint("landing_gear_joint", "fixed", "body_link", "landing_gear_link")


def drone_scout():
    b = URDFBuilder("drone_scout")
    _std_materials(b)
    b.link("base_link")
    b.link("body_link", 0.50, [(box(0.20, 0.12, 0.07), (0, 0, 0), (0, 0, 0), "body_orange"),
                               (box(0.14, 0.07, 0.04), (-0.01, 0, 0.055), (0, 0, 0), "frame")],
           inertial_geom=(box(0.20, 0.12, 0.07), (0, 0, 0), (0, 0, 0)))
    b.joint("body_joint", "fixed", "base_link", "body_link")
    b.link("battery_link", 0.42, [(box(0.15, 0.07, 0.045), (0, 0, 0), (0, 0, 0), "frame")])
    b.joint("battery_joint", "fixed", "body_link", "battery_link", (-0.01, 0, -0.06))
    # PX4 quad-X numbering: 0 front-left CW, 1 rear-left CCW, 2 rear-right CW, 3 front-right CCW
    _rotor_set(b, 4, 0.225, 0.03, 0.127, 8.0, 45.0, (-1, 1, -1, 1), 0.055, 0.012, 0.035, 0.016)
    _skids(b, 0.09, 0.12, 0.22, 0.04)
    # 3-axis stabilised camera gimbal (yaw -> roll -> pitch)
    b.link("gimbal_mount_link", 0.02, [(box(0.03, 0.03, 0.02), (0, 0, 0), (0, 0, 0), "frame")])
    b.joint("gimbal_mount_joint", "fixed", "body_link", "gimbal_mount_link", (0.11, 0, -0.045))
    b.link("gimbal_yaw_link", 0.03, [(cyl(0.018, 0.03), (0, 0, -0.015), (0, 0, 0), "frame")])
    b.joint("gimbal_yaw_joint", "revolute", "gimbal_mount_link", "gimbal_yaw_link", (0, 0, -0.01), (0, 0, 0),
            (0, 0, 1), -PI, PI, 6.0, 1.0)
    b.link("gimbal_roll_link", 0.03, [(cyl(0.016, 0.03), (0, 0, 0), (0, PI / 2, 0), "frame")])
    b.joint("gimbal_roll_joint", "revolute", "gimbal_yaw_link", "gimbal_roll_link", (0, 0, -0.04), (0, 0, 0),
            (1, 0, 0), -0.8, 0.8, 6.0, 1.0)
    b.link("gimbal_pitch_link", 0.03, [(cyl(0.016, 0.06), (0, 0, 0), (PI / 2, 0, 0), "frame")])
    b.joint("gimbal_pitch_joint", "revolute", "gimbal_roll_link", "gimbal_pitch_link", (0.0, 0, 0), (0, 0, 0),
            (0, 1, 0), -0.6, PI / 2, 6.0, 1.0)
    _camera(b, "camera", "gimbal_pitch_link", (0.02, 0, 0), (0, 0, 0), mass=0.07)
    _std_sensors(b, "body_link", (0, 0, 0), (-0.04, 0, 0.09), (0.04, 0, 0.09))
    b.ag('<gimbal yaw_joint="gimbal_yaw_joint" roll_joint="gimbal_roll_joint" pitch_joint="gimbal_pitch_joint" '
         'default_pitch="0.0" default_yaw="0.0"/>')
    for name, typ, frame, rate in (("camera", "rgbd_camera", "camera_link", 15), ("imu", "imu", "imu_link", 100),
                                   ("gnss", "gnss", "gnss_link", 10), ("lidar", "lidar", "lidar_link", 10),
                                   ("battery", "battery", "base_link", 1)):
        b.ag(f'<sensor name="{name}" type="{typ}" frame="{frame}" rate_hz="{rate}"/>')
    _drone_params(b, max_speed=8.0, max_yaw_rate=2.0, max_tilt=0.6, motor_tau=0.035, drag_cda=0.025,
                  drag_lin=0.12, gear_height=0.12, battery_wh=74.0, eff=0.5, avionics=12.0,
                  footprint=0.5, body_height=0.24, capacity=0, max_vz=3.0, collision_radius=0.33)
    caps = {"fly", "scout"}
    srcs = ["Airframe: generic 450 mm quad-X (e.g. Holybro X500 class, 10in props), 1.5 kg AUW; "
            "4S 5000 mAh (74 Wh) battery; ~25 min hover",
            "Rotor model: momentum theory P = T^1.5/sqrt(2 rho A)/eta, eta = FoM 0.6 x motor/ESC 0.8 ~ 0.5 "
            "(Leishman, Principles of Helicopter Aerodynamics, 2006)",
            "Motor time constant 30-50 ms typical for 2212-2216 brushless + 10in props (PX4 docs)"]
    return b.xml("drone", "drone_scout", caps, srcs)


def _drone_params(b, *, max_speed, max_yaw_rate, max_tilt, motor_tau, drag_cda, drag_lin, gear_height,
                  battery_wh, eff, avionics, footprint, body_height, capacity, max_vz, collision_radius,
                  tethered=0, tether_length=25.0):
    b.param("max_speed", max_speed, "m/s")
    b.param("max_vz", max_vz, "m/s")
    b.param("max_yaw_rate", max_yaw_rate, "rad/s")
    b.param("max_tilt", max_tilt, "rad")
    b.param("motor_tau", motor_tau, "s")
    b.param("drag_cda", drag_cda, "m^2", "quadratic airframe drag 0.5*rho*CdA*|v|v")
    b.param("drag_lin", drag_lin, "N s/m", "rotor induced (linear) drag")
    b.param("gear_height", gear_height, "m", "base_link height above ground when landed")
    b.param("battery_wh", battery_wh, "Wh")
    b.param("power_efficiency", eff, "", "figure of merit x motor/ESC efficiency")
    b.param("avionics_power_w", avionics, "W")
    b.param("air_density", 1.225, "kg/m^3")
    b.param("footprint_length", footprint, "m")
    b.param("footprint_width", footprint, "m")
    b.param("body_height", body_height, "m", "collision cylinder height (centred on base_link)")
    b.param("collision_radius", collision_radius, "m")
    b.param("payload_capacity", capacity, "fruit")
    b.param("kv", 2.2, "1/s", "velocity loop P gain")
    b.param("kv_i", 0.6, "1/s^2", "velocity loop I gain")
    b.param("katt", 7.0, "1/s", "attitude loop gain")
    b.param("krate", 18.0, "1/s", "body-rate loop gain")
    b.param("tethered", tethered, "", "1 = powered via tether (SOC constant), range limited")
    b.param("tether_length", tether_length, "m")


def drone_picker():
    b = URDFBuilder("drone_picker")
    _std_materials(b)
    b.link("base_link")
    b.link("body_link", 1.55, [(box(0.36, 0.30, 0.14), (0, 0, 0), (0, 0, 0), "body_yellow"),
                               (box(0.26, 0.22, 0.05), (0, 0, 0.095), (0, 0, 0), "frame")],
           inertial_geom=(box(0.36, 0.30, 0.14), (0, 0, 0), (0, 0, 0)))
    b.joint("body_joint", "fixed", "base_link", "body_link")
    b.link("battery_link", 2.0, [(box(0.26, 0.16, 0.09), (0, 0, 0), (0, 0, 0), "frame")])
    b.joint("battery_joint", "fixed", "body_link", "battery_link", (-0.03, 0, -0.115))
    # Hex, rotors at 30+60k deg so the arm passes between the two front rotors.
    _rotor_set(b, 6, 0.50, 0.05, 0.19, 25.0, 30.0, (1, -1, 1, -1, 1, -1), 0.15, 0.03, 0.08, 0.018)
    _skids(b, 0.2, 0.25, 0.5, 0.25)
    # Tevel-style 3-DoF light arm with suction cup: pan (z) -> pitch (y) -> telescopic (x)
    p = "arm0"
    b.link(f"{p}_base_link", 0.12, [(box(0.08, 0.08, 0.04), (0, 0, 0), (0, 0, 0), "metal")])
    b.joint(f"{p}_mount_joint", "fixed", "body_link", f"{p}_base_link", (0.20, 0, -0.10))
    b.link(f"{p}_link1", 0.10, [(cyl(0.03, 0.05), (0, 0, -0.025), (0, 0, 0), "arm_white")])
    b.joint(f"{p}_joint1", "revolute", f"{p}_base_link", f"{p}_link1", (0, 0, -0.02), (0, 0, 0), (0, 0, 1),
            -1.2, 1.2, 2.5, 8.0)
    b.link(f"{p}_link2", 0.18, [(box(0.40, 0.04, 0.04), (0.20, 0, 0), (0, 0, 0), "arm_white"),
                                (cyl(0.03, 0.06), (0, 0, 0), (PI / 2, 0, 0), "arm_blue")])
    b.joint(f"{p}_joint2", "revolute", f"{p}_link1", f"{p}_link2", (0, 0, -0.05), (0, 0, 0), (0, 1, 0),
            -0.9, 1.3, 2.0, 12.0)
    b.link(f"{p}_link3", 0.12, [(cyl(0.015, 0.45), (-0.225 + 0.04, 0, 0), (0, PI / 2, 0), "metal")],
           inertial_geom=(cyl(0.015, 0.45), (-0.185, 0, 0), (0, PI / 2, 0)))
    b.joint(f"{p}_joint3", "prismatic", f"{p}_link2", f"{p}_link3", (0.40, 0, 0), (0, 0, 0), (1, 0, 0),
            0.0, 0.40, 0.6, 40.0)
    b.link(f"{p}_suction_link", 0.05, [(cyl(0.032, 0.05), (0.025, 0, 0), (0, PI / 2, 0), "suction")])
    b.joint(f"{p}_suction_joint", "fixed", f"{p}_link3", f"{p}_suction_link", (0.04, 0, 0))
    b.frame(f"{p}_tcp", f"{p}_suction_link", (0.06, 0, 0))
    _camera(b, "camera", "body_link", (0.19, 0, -0.02), (0, 0.2, 0), mass=0.08)
    _camera(b, f"{p}_wrist_camera", f"{p}_link2", (0.30, 0, 0.035), (0, 0, 0))
    _std_sensors(b, "body_link", (0, 0, 0), (-0.08, 0, 0.13), (0.08, 0, 0.13))
    b.ag(f'<arm name="{p}" base="{p}_base_link" tip="{p}_tcp" home="0 0 0" tool="suction" grip_force="6" '
         f'pull_force="25" ee_max_speed="0.8" power_w="40"/>')
    for name, typ, frame, rate in (("camera", "rgbd_camera", "camera_link", 15), ("imu", "imu", "imu_link", 100),
                                   ("gnss", "gnss", "gnss_link", 10), ("lidar", "lidar", "lidar_link", 10),
                                   ("wrist_camera", "rgbd_camera", f"{p}_wrist_camera_link", 15),
                                   ("battery", "battery", "base_link", 1)):
        b.ag(f'<sensor name="{name}" type="{typ}" frame="{frame}" rate_hz="{rate}"/>')
    _drone_params(b, max_speed=5.0, max_yaw_rate=1.2, max_tilt=0.45, motor_tau=0.06, drag_cda=0.09,
                  drag_lin=0.4, gear_height=0.25, battery_wh=444.0, eff=0.5, avionics=35.0,
                  footprint=1.38, body_height=0.45, capacity=0, max_vz=2.0, collision_radius=0.72,
                  tethered=0, tether_length=25.0)
    b.param("hold_capacity", 1, "fruit", "drone carries one fruit to a bin")
    caps = {"fly", "harvest", "scout"}
    srcs = ["Concept: Tevel Aerobotics FAR (Flying Autonomous Robot) - multirotor with a light arm and "
            "suction picker, optionally tethered to a ground unit (tevel-tech.com)",
            "Airframe: 1000 mm hex, 15in props, 25 N max thrust/rotor (T/W~2.5), 6.0 kg AUW, 2x6S 10 Ah (444 Wh)",
            "Hover power by momentum theory (Leishman 2006), eta=0.5"]
    return b.xml("drone", "drone_picker", caps, srcs)


# ====================================================================== ground
def _wheel(b, name, parent, xyz, r, w, mass, steer=None):
    if steer:
        b.link(f"{name}_steer_link", 3.0, [(cyl(0.05, 0.12), (0, 0, 0.0), (0, 0, 0), "metal")])
        b.joint(f"{name}_steer_joint", "revolute", parent, f"{name}_steer_link", xyz, (0, 0, 0), (0, 0, 1),
                -steer, steer, 0.8, 2000.0)
        parent, xyz = f"{name}_steer_link", (0, 0, 0)
    b.link(f"{name}_link", mass, [(cyl(r, w), (0, 0, 0), (PI / 2, 0, 0), "rubber"),
                                  (cyl(r * 0.55, w * 1.02), (0, 0, 0), (PI / 2, 0, 0), "metal"),
                                  (box(r * 1.2, w * 1.04, 0.03), (0, 0, 0), (0, 0, 0), "metal")],
           collision=[(cyl(r, w), (0, 0, 0), (PI / 2, 0, 0))])
    b.joint(f"{name}_joint", "continuous", parent, f"{name}_link", xyz, (0, 0, 0), (0, 1, 0), velocity=60.0,
            effort=200.0)


def _ground_params(b, *, max_speed, max_yaw_rate, max_accel, footprint, body_height, battery_wh, capacity,
                   idle_power, crr, drive_eff=0.75):
    b.param("max_speed", max_speed, "m/s")
    b.param("max_yaw_rate", max_yaw_rate, "rad/s")
    b.param("max_accel", max_accel, "m/s^2")
    b.param("footprint_length", footprint[0], "m")
    b.param("footprint_width", footprint[1], "m")
    b.param("body_height", body_height, "m", "collision cylinder top above ground (excl. arm)")
    b.param("collision_radius", 0.5 * math.hypot(*footprint), "m")
    b.param("battery_wh", battery_wh, "Wh")
    b.param("payload_capacity", capacity, "fruit")
    b.param("idle_power_w", idle_power, "W", "computers + sensors")
    b.param("rolling_resistance", crr, "", "Crr on orchard soil (Wong, Theory of Ground Vehicles)")
    b.param("drive_efficiency", drive_eff, "")
    b.param("unload_radius", 3.0, "m", "max distance base<->bin/cart for unloading")


def _sensor_list(b, items):
    for name, typ, frame, rate in items:
        b.ag(f'<sensor name="{name}" type="{typ}" frame="{frame}" rate_hz="{rate}"/>')


def _ground_cameras(b, parent, z, x_front, half_w):
    _camera(b, "camera", parent, (x_front, 0, z), (0, 0.15, 0))
    _camera(b, "camera_left", parent, (0, half_w, z), (0, 0.0, PI / 2))
    _camera(b, "camera_right", parent, (0, -half_w, z), (0, 0.0, -PI / 2))


GROUND_SENSORS = (("camera", "rgbd_camera", "camera_link", 15),
                  ("camera_left", "rgbd_camera", "camera_left_link", 15),
                  ("camera_right", "rgbd_camera", "camera_right_link", 15),
                  ("lidar", "lidar", "lidar_link", 10), ("imu", "imu", "imu_link", 100),
                  ("gnss", "gnss", "gnss_link", 10), ("odom", "wheel_odometry", "base_link", 50),
                  ("battery", "battery", "base_link", 1))


def small_4w_arm(with_arm=True, name="small_4w_arm"):
    b = URDFBuilder(name)
    _std_materials(b)
    r, w = 0.165, 0.114
    wb, tr = 0.512, 0.555
    b.link("base_link")
    b.link("chassis_link", 33.0 if with_arm else 60.0,
           [(box(0.86, 0.50, 0.22), (0, 0, 0.25), (0, 0, 0), "body_yellow" if with_arm else "body_blue"),
            (box(0.99, 0.67, 0.03), (0, 0, 0.375), (0, 0, 0), "frame"),
            (box(0.06, 0.60, 0.08), (0.47, 0, 0.2), (0, 0, 0), "rubber"),
            (box(0.06, 0.60, 0.08), (-0.47, 0, 0.2), (0, 0, 0), "rubber")],
           inertial_geom=(box(0.86, 0.50, 0.22), (0, 0, 0.25), (0, 0, 0)))
    b.joint("chassis_joint", "fixed", "base_link", "chassis_link")
    for nm, sx, sy in (("wheel_fl", 1, 1), ("wheel_fr", 1, -1), ("wheel_rl", -1, 1), ("wheel_rr", -1, -1)):
        _wheel(b, nm, "chassis_link", (sx * wb / 2, sy * tr / 2, r), r, w, 2.5 if with_arm else 4.0)
        b.ag(f'<wheel joint="{nm}_joint" radius="{r}" side="{"left" if sy > 0 else "right"}"/>')
    if with_arm:
        b.link("mast_link", 4.0, [(box(0.14, 0.14, 0.55), (0, 0, 0.275), (0, 0, 0), "frame")])
        b.joint("mast_joint", "fixed", "chassis_link", "mast_link", (0.18, 0, 0.39))
        add_dh_arm(b, "arm0", "mast_link", (0, 0, 0.55), (0, 0, 0), UR5E_DH)
        b.link("bin_link", 2.0, [(box(0.40, 0.55, 0.28), (0, 0, 0.14), (0, 0, 0), "bin_wood")])
        b.joint("bin_joint", "fixed", "chassis_link", "bin_link", (-0.24, 0, 0.39))
        b.ag('<bin link="bin_link" size="0.40 0.55 0.28" transfer="tube"/>')
        b.ag('<arm name="arm0" base="arm0_base_link" tip="arm0_tcp" '
             'home="0 -1.9 2.2 -1.87 -1.5708 0" tool="gripper" grip_force="12" pull_force="30" '
             'ee_max_speed="1.0" power_w="120"/>')
        _ground_cameras(b, "chassis_link", 0.45, 0.47, 0.30)
        sensors = GROUND_SENSORS + (("wrist_camera", "rgbd_camera", "arm0_wrist_camera_link", 15),)
        cap, mass_caps = 60, {"harvest", "scout", "transport"}
        _ground_params(b, max_speed=1.0, max_yaw_rate=2.0, max_accel=1.0, footprint=(0.99, 0.67),
                       body_height=0.95, battery_wh=480.0, capacity=cap, idle_power=120.0, crr=0.08)
    else:
        b.link("bin_link", 8.0, [(box(0.80, 0.60, 0.40), (0, 0, 0.20), (0, 0, 0), "bin_wood")])
        b.joint("bin_joint", "fixed", "chassis_link", "bin_link", (0, 0, 0.39))
        b.ag('<bin link="bin_link" size="0.80 0.60 0.40" transfer="dump"/>')
        _camera(b, "camera", "chassis_link", (0.47, 0, 0.42), (0, 0.15, 0))
        sensors = (GROUND_SENSORS[0],) + GROUND_SENSORS[3:]
        cap, mass_caps = 400, {"transport"}
        _ground_params(b, max_speed=1.5, max_yaw_rate=2.0, max_accel=1.0, footprint=(0.99, 0.67),
                       body_height=0.80, battery_wh=480.0, capacity=cap, idle_power=60.0, crr=0.08)
    _std_sensors(b, "chassis_link", (0, 0, 0.3), (-0.35, 0.2, 0.42), (0.38, 0, 0.42))
    _sensor_list(b, sensors)
    b.param("drive", "skid")
    b.param("track_width", tr, "m", "Husky A200 track 555 mm")
    b.param("wheelbase", wb, "m")
    b.param("wheel_radius", r, "m")
    b.param("icr_chi", 1.5, "", "ICR expansion factor (Mandow et al. 2007, Pioneer 3-AT ~1.5)")
    b.param("slip_long", 0.05, "", "longitudinal slip ratio")
    b.param("slip_lat", 0.01, "s", "lateral slip vy = -slip_lat*vx*wz")
    b.param("max_track_speed", 1.2, "m/s", "side (wheel rim) speed limit")
    b.param("max_yaw_accel", 3.0, "rad/s^2")
    b.param("turn_resistance", 0.5, "", "lateral friction coeff mu_t for turning moment mu_t*W*L/4")
    srcs = ["Base: Clearpath Husky A200 datasheet - 990x670x390 mm, 50 kg, wheel dia 330 mm, track 555 mm, "
            "wheelbase 512 mm, 1.0 m/s, 24V 20Ah (480 Wh), 75 kg payload",
            "Skid-steer kinematics: Mandow et al., 'Experimental kinematics for wheeled skid-steer mobile "
            "robots', IROS 2007 (ICR expansion factor)"]
    if with_arm:
        srcs.append("Arm: Universal Robots UR5e - DH d1=.1625 a2=-.425 a3=-.3922 d4=.1333 d5=.0997 d6=.0996, "
                    "850 mm reach, 20.6 kg, 180 deg/s joints (UR5e technical spec / UR DH page)")
    return b.xml("small_4w", name, mass_caps, srcs)


def transport_cart():
    return small_4w_arm(with_arm=False, name="transport_cart")


def tank_arm():
    b = URDFBuilder("tank_arm")
    _std_materials(b)
    b.link("base_link")
    b.link("hull_link", 150.0, [(box(1.10, 0.42, 0.32), (0, 0, 0.36), (0, 0, 0), "body_green"),
                                (box(1.0, 0.40, 0.02), (0, 0, 0.53), (0, 0, 0), "frame")],
           inertial_geom=(box(1.10, 0.42, 0.32), (0, 0, 0.36), (0, 0, 0)))
    b.joint("hull_joint", "fixed", "base_link", "hull_link")
    tw, tl, th, sr = 0.15, 1.20, 0.30, 0.15
    for side, sy in (("left", 1), ("right", -1)):
        y = sy * 0.29
        b.link(f"track_{side}_link", 18.0,
               [(box(tl - 2 * sr, tw, th), (0, 0, th / 2), (0, 0, 0), "rubber"),
                (box(tl - 2 * sr, tw * 0.6, th * 0.5), (0, sy * 0.01, th / 2), (0, 0, 0), "frame")],
               inertial_geom=(box(tl, tw, th), (0, 0, th / 2), (0, 0, 0)))
        b.joint(f"track_{side}_joint", "fixed", "hull_link", f"track_{side}_link", (0, y, 0))
        for end, sx in (("front", 1), ("rear", -1)):
            nm = f"sprocket_{side}_{end}"
            _wheel(b, nm, f"track_{side}_link", (sx * (tl / 2 - sr), 0, sr), sr, tw, 2.0)
            b.ag(f'<wheel joint="{nm}_joint" radius="{sr}" side="{side}"/>')
    b.link("mast_link", 5.0, [(box(0.14, 0.14, 0.45), (0, 0, 0.225), (0, 0, 0), "frame")])
    b.joint("mast_joint", "fixed", "hull_link", "mast_link", (0.25, 0, 0.54))
    add_dh_arm(b, "arm0", "mast_link", (0, 0, 0.45), (0, 0, 0), COMPACT_DH)
    b.link("bin_link", 1.5, [(box(0.40, 0.40, 0.25), (0, 0, 0.125), (0, 0, 0), "bin_wood")])
    b.joint("bin_joint", "fixed", "hull_link", "bin_link", (-0.30, 0, 0.54))
    b.ag('<bin link="bin_link" size="0.40 0.40 0.25" transfer="tube"/>')
    b.ag('<arm name="arm0" base="arm0_base_link" tip="arm0_tcp" home="0 -1.9 2.2 -1.87 -1.5708 0" '
         'tool="gripper" grip_force="12" pull_force="30" ee_max_speed="0.8" power_w="80"/>')
    _ground_cameras(b, "hull_link", 0.50, 0.56, 0.22)
    _std_sensors(b, "hull_link", (0, 0, 0.36), (-0.45, 0.12, 0.55), (0.50, 0, 0.56))
    _sensor_list(b, GROUND_SENSORS + (("wrist_camera", "rgbd_camera", "arm0_wrist_camera_link", 15),))
    _ground_params(b, max_speed=1.2, max_yaw_rate=1.0, max_accel=0.8, footprint=(1.20, 0.73),
                   body_height=1.0, battery_wh=1500.0, capacity=40, idle_power=100.0, crr=0.06, drive_eff=0.65)
    b.param("drive", "skid")
    b.param("track_width", 0.58, "m", "track centre distance")
    b.param("track_length", tl, "m", "ground contact length")
    b.param("icr_chi", 1.6, "", "tracked ICR expansion (Martinez et al. 2005)")
    b.param("slip_long", 0.04, "")
    b.param("slip_lat", 0.02, "s")
    b.param("max_track_speed", 1.4, "m/s")
    b.param("max_yaw_accel", 1.5, "rad/s^2")
    b.param("turn_resistance", 0.6, "", "mu_t (Wong, Theory of Ground Vehicles, ch. 7: 0.5-0.8 on soil)")
    srcs = ["Narrow orchard tracked carrier, 1.2 x 0.73 m, ~210 kg (cf. Robotnik Guardian / ATV-scale "
            "rubber-track carriers used in orchard robotics)",
            "Track turning: Wong, Theory of Ground Vehicles (4th ed.), ch. 7 - moment of turning resistance "
            "M_r = mu_t W L / 4",
            "ICR kinematics of tracked vehicles: Martinez et al., 'Approximating kinematics for tracked mobile "
            "robots', IJRR 24(10) 2005",
            "Arm: UR-type 6-DoF scaled to ~0.68 m reach (between UR3e and UR5e)"]
    return b.xml("tank", "tank_arm", {"harvest", "scout", "transport"}, srcs)


def large_4w_platform():
    b = URDFBuilder("large_4w_platform")
    _std_materials(b)
    wb, tr, r, w = 2.2, 1.4, 0.40, 0.25
    max_steer = 0.61
    b.link("base_link")
    b.link("chassis_link", 520.0,
           [(box(3.0, 1.2, 0.25), (0, 0, 0.75), (0, 0, 0), "body_orange"),
            (box(3.1, 1.5, 0.04), (0, 0, 0.895), (0, 0, 0), "frame"),
            (box(0.7, 1.0, 0.9), (1.15, 0, 1.36), (0, 0, 0), "body_orange"),
            (box(0.05, 1.5, 0.9), (-1.52, 0, 1.36), (0, 0, 0), "frame")],
           inertial_geom=(box(3.0, 1.2, 0.25), (0, 0, 0.75), (0, 0, 0)))
    b.joint("chassis_joint", "fixed", "base_link", "chassis_link")
    for nm, sx, sy in (("wheel_fl", 1, 1), ("wheel_fr", 1, -1), ("wheel_rl", -1, 1), ("wheel_rr", -1, -1)):
        _wheel(b, nm, "chassis_link", (sx * wb / 2, sy * tr / 2, r), r, w, 25.0,
               steer=max_steer if sx > 0 else None)
        b.ag(f'<wheel joint="{nm}_joint" radius="{r}" side="{"left" if sy > 0 else "right"}"'
             + (f' steer_joint="{nm}_steer_joint"' if sx > 0 else "") + "/>")
    b.link("bin_link", 65.0, [(box(1.2, 1.2, 0.75), (0, 0, 0.375), (0, 0, 0), "bin_wood")])
    b.joint("bin_joint", "fixed", "chassis_link", "bin_link", (-0.2, 0, 0.915))
    b.ag('<bin link="bin_link" size="1.2 1.2 0.75" transfer="tube"/>')
    # Two cartesian picking arms, one per side (FFRobotics / Abundant-style platforms)
    for i, s in enumerate((1, -1)):
        p = f"arm{i}"
        b.link(f"{p}_base_link", 30.0, [(box(0.12, 0.12, 2.6), (0, 0, 1.3), (0, 0, 0), "metal")])
        b.joint(f"{p}_mount_joint", "fixed", "chassis_link", f"{p}_base_link", (0.55, s * 0.68, 0.5))
        b.link(f"{p}_carriage_link", 6.0, [(box(1.8, 0.10, 0.10), (0, 0, 0), (0, 0, 0), "metal")])
        b.joint(f"{p}_lift_joint", "prismatic", f"{p}_base_link", f"{p}_carriage_link", (0, s * 0.11, 0.3),
                (0, 0, 0), (0, 0, 1), 0.0, 2.2, 0.8, 2000.0)
        b.link(f"{p}_slide_link", 4.0, [(box(0.14, 0.14, 0.14), (0, 0, 0), (0, 0, 0), "arm_white")])
        b.joint(f"{p}_slide_joint", "prismatic", f"{p}_carriage_link", f"{p}_slide_link", (0, s * 0.10, 0),
                (0, 0, 0), (1, 0, 0), -0.8, 0.8, 1.0, 600.0)
        b.link(f"{p}_reach_link", 3.0, [(box(0.07, 0.9, 0.07), (0, -s * 0.45 + s * 0.1, 0), (0, 0, 0), "arm_white")],
               inertial_geom=(box(0.07, 0.9, 0.07), (0, -s * 0.35, 0), (0, 0, 0)))
        b.joint(f"{p}_reach_joint", "prismatic", f"{p}_slide_link", f"{p}_reach_link", (0, 0, 0), (0, 0, 0),
                (0, s, 0), 0.0, 0.9, 1.0, 400.0)
        b.link(f"{p}_wrist_link", 1.0, [(cyl(0.04, 0.09), (0, 0, 0), (0, PI / 2, 0), "arm_blue")])
        b.joint(f"{p}_wrist_joint", "revolute", f"{p}_reach_link", f"{p}_wrist_link", (0, s * 0.12, 0),
                (0, 0, 0), (1, 0, 0), -1.0, 1.0, 2.0, 30.0)
        b.link(f"{p}_tool0", 0.0)
        b.joint(f"{p}_tool0_joint", "fixed", f"{p}_wrist_link", f"{p}_tool0", (0, s * 0.04, 0), (-s * PI / 2, 0, 0))
        _gripper(b, p, f"{p}_tool0", 0.12)
        _camera(b, f"{p}_wrist_camera", f"{p}_slide_link", (0.0, s * 0.08, 0.12), (0, 0.2, s * PI / 2))
        b.ag(f'<arm name="{p}" base="{p}_base_link" tip="{p}_tcp" home="0.6 0 0.05 0" tool="vacuum_tube" '
             f'grip_force="10" pull_force="35" ee_max_speed="1.2" power_w="250"/>')
    _ground_cameras(b, "chassis_link", 1.3, 1.52, 0.76)
    _std_sensors(b, "chassis_link", (0, 0, 0.75), (1.2, 0.3, 1.83), (1.52, 0, 1.0))
    _sensor_list(b, GROUND_SENSORS + (("wrist_camera", "rgbd_camera", "arm0_wrist_camera_link", 15),
                                      ("wrist_camera_1", "rgbd_camera", "arm1_wrist_camera_link", 15)))
    _ground_params(b, max_speed=2.0, max_yaw_rate=0.5, max_accel=0.5, footprint=(3.1, 1.6), body_height=1.85,
                   battery_wh=20000.0, capacity=1000, idle_power=400.0, crr=0.07, drive_eff=0.7)
    b.param("drive", "ackermann")
    b.param("wheelbase", wb, "m")
    b.param("track_width", tr, "m")
    b.param("wheel_radius", r, "m")
    b.param("lr", wb / 2, "m", "rear axle to base_link")
    b.param("max_steer", max_steer, "rad", "35 deg")
    b.param("max_steer_rate", 0.6, "rad/s")
    b.param("max_decel", 1.5, "m/s^2")
    srcs = ["Self-propelled orchard harvest platforms (e.g. Automated Ag Systems Bandit Xpress, Hydralada, "
            "FFRobotics multi-arm platform): ~3 m long, 1.5 m wide, 2-10 km/h, carries a standard bin",
            "Standard apple bin 1.2 x 1.2 x 0.75 m (~18-20 bu, ~400 kg); onboard capacity here 1000 fruit",
            "Kinematic bicycle model about the centre: Rajamani, Vehicle Dynamics and Control (2nd ed.) ch. 2",
            "Cartesian picking arms: FFRobotics / Abundant-style multi-arm units"]
    return b.xml("large_4w", "large_4w_platform", {"harvest", "scout", "transport"}, srcs)


GENERATORS = {
    "drone_scout": drone_scout,
    "drone_picker": drone_picker,
    "small_4w_arm": small_4w_arm,
    "tank_arm": tank_arm,
    "large_4w_platform": large_4w_platform,
    "transport_cart": transport_cart,
}


def generate_all(out_dir: str = URDF_DIR) -> dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    out = {}
    for name, fn in GENERATORS.items():
        text = fn()
        path = os.path.join(out_dir, f"{name}.urdf")
        with open(path, "w") as f:
            f.write(text)
        out[name] = path
    return out


if __name__ == "__main__":
    for n, p in generate_all().items():
        print(n, p)
