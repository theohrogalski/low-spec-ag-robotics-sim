"""Pure-python URDF parser (xml.etree) and kinematic tree. OWNER: robots team.

``URDFModel.load(path)`` parses a URDF file into links, joints, materials and
the AgSim ``<agsim>`` extension block (ROS tools ignore unknown top-level
tags, so the same file is valid for ``check_urdf`` / robot_state_publisher).

Supported: link inertial / visual / collision with primitive geometry
(box, cylinder, sphere; meshes are parsed but flagged), joint types
fixed, revolute, continuous, prismatic (floating/planar are treated as fixed).

Transforms are 4x4 homogeneous numpy arrays; URDF ``rpy`` is fixed-axis
roll-pitch-yaw, i.e. R = Rz(yaw) Ry(pitch) Rx(roll) (same as
``agsim.core.types.rpy_to_matrix``). A joint's child frame is
``T_parent @ T_origin @ T_motion(q)`` where the motion is a rotation of q rad
about ``axis`` (revolute/continuous) or a translation of q m along ``axis``
(prismatic), with the axis expressed in the joint frame.

The ``<agsim>`` block grammar (all attributes are converted to float when
possible, numeric lists "a b c" to tuples)::

    <agsim kind="drone" type="drone_scout">
      <capabilities>fly scout</capabilities>
      <param name="max_speed" value="8.0" unit="m/s" source="..."/>
      <arm name="arm0" base="arm0_base_link" tip="arm0_tool0" home="0 0 0" tool="gripper"/>
      <rotor joint="rotor_0_joint" dir="1" max_thrust="8.0"/>
      <wheel joint="wheel_fl_joint" radius="0.165" side="left" steer_joint="..."/>
      <sensor name="camera" type="rgbd_camera" frame="camera_link" rate_hz="15"/>
      <source>free text reference</source>
    </agsim>

parsed into ``model.agsim = {'kind', 'type', 'capabilities': set, 'params': {name: value},
'arms': [dict], 'rotors': [dict], 'wheels': [dict], 'sensors': [dict], 'sources': [str],
'gimbal': dict|None, 'bin': dict|None}``.
"""
from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np

from agsim.core.types import rpy_to_matrix

URDF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "urdf")


# ------------------------------------------------------------------ helpers
def _floats(s: str | None, n: int | None = None, default=None):
    if s is None:
        return default
    vals = tuple(float(v) for v in s.split())
    if n is not None and len(vals) != n:
        raise ValueError(f"expected {n} numbers, got {s!r}")
    return vals


def make_tf(xyz=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0)) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rpy_to_matrix(*rpy)
    T[:3, 3] = xyz
    return T


def matrix_to_rpy(R: np.ndarray) -> tuple[float, float, float]:
    """Inverse of rpy_to_matrix (ZYX); pitch in [-pi/2, pi/2]."""
    sp = -float(R[2, 0])
    sp = max(-1.0, min(1.0, sp))
    pitch = math.asin(sp)
    if abs(sp) < 1.0 - 1e-9:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:  # gimbal lock: put everything in yaw
        roll = 0.0
        yaw = math.atan2(-float(R[0, 1]), float(R[1, 1]))
    return roll, pitch, yaw


def axis_rotation(axis: np.ndarray, q: float) -> np.ndarray:
    """3x3 rotation of angle q about unit axis (Rodrigues)."""
    x, y, z = axis
    c, s = math.cos(q), math.sin(q)
    C = 1.0 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])


def _num(v: str):
    try:
        f = float(v)
        return f
    except ValueError:
        parts = v.split()
        if len(parts) > 1:
            try:
                return tuple(float(p) for p in parts)
            except ValueError:
                pass
        return v


# ------------------------------------------------------------------ data
@dataclass
class Geometry:
    type: str                    # box | cylinder | sphere | mesh
    size: tuple                  # box (x,y,z); cylinder (radius, length); sphere (radius,)
    filename: str = ""


@dataclass
class Visual:
    geometry: Geometry
    origin: np.ndarray           # (4,4) link -> visual
    material: str = ""
    color: tuple = (0.7, 0.7, 0.7, 1.0)
    name: str = ""


@dataclass
class Link:
    name: str
    mass: float = 0.0
    com: np.ndarray = field(default_factory=lambda: np.zeros(3))
    com_rpy: tuple = (0.0, 0.0, 0.0)
    inertia: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))   # about COM, COM frame
    has_inertial: bool = False
    visuals: list = field(default_factory=list)
    collisions: list = field(default_factory=list)


@dataclass
class Joint:
    name: str
    type: str
    parent: str
    child: str
    origin: np.ndarray           # (4,4)
    xyz: tuple = (0.0, 0.0, 0.0)
    rpy: tuple = (0.0, 0.0, 0.0)
    axis: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))
    lower: float = -math.inf
    upper: float = math.inf
    velocity: float = math.inf
    effort: float = math.inf

    @property
    def movable(self) -> bool:
        return self.type in ("revolute", "continuous", "prismatic")

    def motion(self, q: float) -> np.ndarray:
        """(4,4) joint motion transform for position q."""
        T = np.eye(4)
        if self.type in ("revolute", "continuous"):
            T[:3, :3] = axis_rotation(self.axis, q)
        elif self.type == "prismatic":
            T[:3, 3] = self.axis * q
        return T


# ------------------------------------------------------------------ model
class URDFModel:
    """Parsed URDF + kinematic tree. Read-only after construction (safe to
    share between robot instances)."""

    def __init__(self, root: ET.Element, path: str = ""):
        if root.tag != "robot":
            raise ValueError("URDF root element must be <robot>")
        self.path = path
        self.name = root.get("name", "")
        self.materials: dict[str, tuple] = {}
        self.links: dict[str, Link] = {}
        self.joints: dict[str, Joint] = {}
        for m in root.findall("material"):
            c = m.find("color")
            if c is not None:
                self.materials[m.get("name")] = _floats(c.get("rgba"), 4)
        for le in root.findall("link"):
            lk = self._parse_link(le)
            if lk.name in self.links:
                raise ValueError(f"duplicate link {lk.name}")
            self.links[lk.name] = lk
        for je in root.findall("joint"):
            j = self._parse_joint(je)
            if j.name in self.joints:
                raise ValueError(f"duplicate joint {j.name}")
            self.joints[j.name] = j
        self._build_tree()
        self.agsim = self._parse_agsim(root.find("agsim"))

    # ---------------------------------------------------------- loading
    @classmethod
    def load(cls, path_or_name: str) -> "URDFModel":
        path = path_or_name
        if not os.path.isabs(path) and not os.path.exists(path):
            cand = os.path.join(URDF_DIR, path if path.endswith(".urdf") else path + ".urdf")
            path = cand
        return cls(ET.parse(path).getroot(), path)

    @classmethod
    def from_string(cls, text: str) -> "URDFModel":
        return cls(ET.fromstring(text), "")

    # ---------------------------------------------------------- parsing
    def _parse_origin(self, el) -> tuple[np.ndarray, tuple, tuple]:
        o = el.find("origin") if el is not None else None
        xyz = _floats(o.get("xyz"), 3, (0.0, 0.0, 0.0)) if o is not None else (0.0, 0.0, 0.0)
        rpy = _floats(o.get("rpy"), 3, (0.0, 0.0, 0.0)) if o is not None else (0.0, 0.0, 0.0)
        return make_tf(xyz, rpy), xyz, rpy

    def _parse_geometry(self, el) -> Geometry:
        g = el.find("geometry")
        if g is None or len(g) == 0:
            raise ValueError("visual/collision without geometry")
        s = g[0]
        if s.tag == "box":
            return Geometry("box", _floats(s.get("size"), 3))
        if s.tag == "cylinder":
            return Geometry("cylinder", (float(s.get("radius")), float(s.get("length"))))
        if s.tag == "sphere":
            return Geometry("sphere", (float(s.get("radius")),))
        if s.tag == "mesh":
            return Geometry("mesh", _floats(s.get("scale"), 3, (1.0, 1.0, 1.0)), s.get("filename", ""))
        raise ValueError(f"unknown geometry {s.tag}")

    def _parse_link(self, le) -> Link:
        lk = Link(le.get("name"))
        ie = le.find("inertial")
        if ie is not None:
            lk.has_inertial = True
            T, xyz, rpy = self._parse_origin(ie)
            lk.com = np.array(xyz)
            lk.com_rpy = rpy
            m = ie.find("mass")
            lk.mass = float(m.get("value")) if m is not None else 0.0
            ii = ie.find("inertia")
            if ii is not None:
                g = lambda k: float(ii.get(k, 0.0))  # noqa: E731
                lk.inertia = np.array([[g("ixx"), g("ixy"), g("ixz")],
                                       [g("ixy"), g("iyy"), g("iyz")],
                                       [g("ixz"), g("iyz"), g("izz")]])
        for ve in le.findall("visual"):
            T, _, _ = self._parse_origin(ve)
            geom = self._parse_geometry(ve)
            color = (0.7, 0.7, 0.7, 1.0)
            mname = ""
            me = ve.find("material")
            if me is not None:
                mname = me.get("name", "")
                ce = me.find("color")
                if ce is not None:
                    color = _floats(ce.get("rgba"), 4)
                elif mname in self.materials:
                    color = self.materials[mname]
            lk.visuals.append(Visual(geom, T, mname, color, ve.get("name", "")))
        for ce in le.findall("collision"):
            T, _, _ = self._parse_origin(ce)
            lk.collisions.append(Visual(self._parse_geometry(ce), T, name=ce.get("name", "")))
        return lk

    def _parse_joint(self, je) -> Joint:
        T, xyz, rpy = self._parse_origin(je)
        jt = je.get("type")
        if jt not in ("fixed", "revolute", "continuous", "prismatic", "floating", "planar"):
            raise ValueError(f"joint {je.get('name')}: bad type {jt}")
        ax = je.find("axis")
        axis = np.array(_floats(ax.get("xyz"), 3) if ax is not None else (1.0, 0.0, 0.0))
        n = np.linalg.norm(axis)
        if n == 0:
            raise ValueError(f"joint {je.get('name')}: zero axis")
        j = Joint(je.get("name"), jt, je.find("parent").get("link"), je.find("child").get("link"),
                  T, xyz, rpy, axis / n)
        lim = je.find("limit")
        if jt in ("revolute", "prismatic") and lim is None:
            raise ValueError(f"joint {j.name}: {jt} requires <limit>")
        if lim is not None:
            if jt != "continuous":
                j.lower = float(lim.get("lower", 0.0))
                j.upper = float(lim.get("upper", 0.0))
            j.velocity = float(lim.get("velocity", math.inf))
            j.effort = float(lim.get("effort", math.inf))
        if jt in ("floating", "planar"):
            j.type = "fixed"
        return j

    def _parse_agsim(self, el) -> dict:
        out = {"kind": "", "type": self.name, "capabilities": set(), "params": {},
               "arms": [], "rotors": [], "wheels": [], "sensors": [], "sources": [],
               "gimbal": None, "bin": None}
        if el is None:
            return out
        out["kind"] = el.get("kind", "")
        out["type"] = el.get("type", self.name)
        for c in el:
            attrs = {k: _num(v) for k, v in c.attrib.items()}
            if c.tag == "capabilities":
                out["capabilities"] = set((c.text or "").split())
            elif c.tag == "param":
                out["params"][c.get("name")] = _num(c.get("value"))
            elif c.tag in ("arm", "rotor", "wheel", "sensor"):
                out[c.tag + "s"].append(attrs)
            elif c.tag in ("gimbal", "bin"):
                out[c.tag] = attrs
            elif c.tag == "source":
                out["sources"].append((c.text or "").strip())
        return out

    # ---------------------------------------------------------- tree
    def _build_tree(self) -> None:
        children = {j.child for j in self.joints.values()}
        for j in self.joints.values():
            if j.parent not in self.links or j.child not in self.links:
                raise ValueError(f"joint {j.name} references unknown link")
        roots = [n for n in self.links if n not in children]
        if len(roots) != 1:
            raise ValueError(f"URDF must have exactly one root link, got {roots}")
        if len(children) != len(self.joints):
            raise ValueError("a link has more than one parent joint")
        self.root = roots[0]
        self.parent_joint: dict[str, Joint] = {j.child: j for j in self.joints.values()}
        self.child_joints: dict[str, list[Joint]] = {n: [] for n in self.links}
        for j in self.joints.values():
            self.child_joints[j.parent].append(j)
        # topological (BFS) order of joints
        order, frontier = [], [self.root]
        while frontier:
            nxt = []
            for ln in frontier:
                for j in self.child_joints[ln]:
                    order.append(j)
                    nxt.append(j.child)
            frontier = nxt
        if len(order) != len(self.joints):
            raise ValueError("kinematic loop or disconnected joints")
        self.joint_order: list[Joint] = order
        self.link_order: list[str] = [self.root] + [j.child for j in order]

    @property
    def movable_joints(self) -> list[Joint]:
        return [j for j in self.joint_order if j.movable]

    def chain(self, base: str, tip: str) -> list[Joint]:
        """Joints from link ``base`` down to link ``tip`` (tip must descend from base)."""
        out = []
        ln = tip
        while ln != base:
            if ln not in self.parent_joint:
                raise ValueError(f"{tip} is not a descendant of {base}")
            j = self.parent_joint[ln]
            out.append(j)
            ln = j.parent
        return out[::-1]

    def fk(self, q: dict | None = None, base: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """World (4,4) transform of every link given joint positions ``q``
        (dict name -> value; missing joints = 0) and root transform ``base``."""
        q = q or {}
        T = {self.root: np.eye(4) if base is None else base}
        for j in self.joint_order:
            Tj = T[j.parent] @ j.origin
            if j.movable:
                v = q.get(j.name, 0.0)
                if v != 0.0:
                    Tj = Tj @ j.motion(v)
            T[j.child] = Tj
        return T

    def relative_transform(self, frm: str, to: str, q: dict | None = None) -> np.ndarray:
        T = self.fk(q)
        return np.linalg.inv(T[frm]) @ T[to]

    # ---------------------------------------------------------- mass props
    def total_mass(self) -> float:
        return float(sum(lk.mass for lk in self.links.values()))

    def mass_properties(self, q: dict | None = None, subtree: set | None = None):
        """(mass, com (3,), inertia about com (3,3)) in root frame."""
        T = self.fk(q)
        m_tot, mc = 0.0, np.zeros(3)
        items = []
        for name, lk in self.links.items():
            if subtree is not None and name not in subtree:
                continue
            if lk.mass <= 0:
                continue
            Tc = T[name] @ make_tf(lk.com, lk.com_rpy)
            R, p = Tc[:3, :3], Tc[:3, 3]
            items.append((lk.mass, p, R @ lk.inertia @ R.T))
            m_tot += lk.mass
            mc += lk.mass * p
        com = mc / m_tot if m_tot > 0 else np.zeros(3)
        I = np.zeros((3, 3))
        for m, p, Ic in items:
            r = p - com
            I += Ic + m * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
        return m_tot, com, I

    # ---------------------------------------------------------- export
    def to_urdf(self) -> str:
        """Serialise back to URDF XML (round-trip; <agsim> block not re-emitted)."""
        def fmt(v):
            return " ".join(f"{x:.9g}" for x in v)

        def geom_xml(g: Geometry):
            if g.type == "box":
                return f'<box size="{fmt(g.size)}"/>'
            if g.type == "cylinder":
                return f'<cylinder radius="{g.size[0]:.9g}" length="{g.size[1]:.9g}"/>'
            if g.type == "sphere":
                return f'<sphere radius="{g.size[0]:.9g}"/>'
            return f'<mesh filename="{g.filename}" scale="{fmt(g.size)}"/>'

        def origin_xml(T):
            from agsim.robots.urdf_model import matrix_to_rpy as m2r
            return f'<origin xyz="{fmt(T[:3, 3])}" rpy="{fmt(m2r(T[:3, :3]))}"/>'

        out = [f'<robot name="{self.name}">']
        for name, lk in self.links.items():
            out.append(f'  <link name="{name}">')
            if lk.has_inertial:
                I = lk.inertia
                out.append(f'    <inertial><origin xyz="{fmt(lk.com)}" rpy="{fmt(lk.com_rpy)}"/>'
                           f'<mass value="{lk.mass:.9g}"/><inertia ixx="{I[0,0]:.9g}" ixy="{I[0,1]:.9g}" '
                           f'ixz="{I[0,2]:.9g}" iyy="{I[1,1]:.9g}" iyz="{I[1,2]:.9g}" izz="{I[2,2]:.9g}"/></inertial>')
            for v in lk.visuals:
                out.append(f'    <visual>{origin_xml(v.origin)}<geometry>{geom_xml(v.geometry)}</geometry>'
                           f'<material name="{v.material}"><color rgba="{fmt(v.color)}"/></material></visual>')
            for c in lk.collisions:
                out.append(f'    <collision>{origin_xml(c.origin)}<geometry>{geom_xml(c.geometry)}</geometry></collision>')
            out.append("  </link>")
        for j in self.joint_order:
            out.append(f'  <joint name="{j.name}" type="{j.type}"><parent link="{j.parent}"/>'
                       f'<child link="{j.child}"/><origin xyz="{fmt(j.xyz)}" rpy="{fmt(j.rpy)}"/>'
                       f'<axis xyz="{fmt(j.axis)}"/>')
            if j.type in ("revolute", "prismatic"):
                out.append(f'    <limit lower="{j.lower:.9g}" upper="{j.upper:.9g}" '
                           f'velocity="{j.velocity:.9g}" effort="{j.effort:.9g}"/>')
            elif j.type == "continuous" and math.isfinite(j.velocity):
                out.append(f'    <limit velocity="{j.velocity:.9g}" effort="{j.effort:.9g}"/>')
            out.append("  </joint>")
        out.append("</robot>")
        return "\n".join(out)


_CACHE: dict[str, URDFModel] = {}


def load_urdf(name_or_path: str) -> URDFModel:
    """Cached load (models are read-only)."""
    m = _CACHE.get(name_or_path)
    if m is None:
        m = URDFModel.load(name_or_path)
        _CACHE[name_or_path] = m
    return m


def urdf_path(type_name: str) -> str:
    return os.path.join(URDF_DIR, f"{type_name}.urdf")
