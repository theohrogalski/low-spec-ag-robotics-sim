"""Shared helpers for sensor models. OWNER: sensors team.

* small rotation / quaternion utilities (scalar-fast, no scipy in hot path)
* first-order Gauss-Markov process (exact discretisation)
* ``SceneCaster``: thin wrapper around ``agsim.sensors.raycast.get_raycaster``
  that (optionally) culls static geometry to the sensor's range / view cone
  and always culls the dynamic fruit spheres, so that the slow numpy
  reference backend stays usable; fast backends get the full scene so their
  acceleration structures (cached per SceneGeometry) stay valid.
* sensor world pose including optional arm-link parent.
"""
from __future__ import annotations

import math

import numpy as np

from agsim.core.types import Pose, rpy_to_matrix
from agsim.world.base import SceneGeometry

GRAVITY = 9.80665  # m/s^2 standard gravity (ISO 80000-3)

# Fruit states that are physically present in the scene and can be seen /
# hit by rays (ON_TREE, GRASPED, DETACHED_HELD, DROPPED). IN_BIN / DAMAGED
# fruit are inside a bin -> not rendered as separate spheres.
VISIBLE_FRUIT_STATES = (0, 1, 2, 4)


# ----------------------------------------------------------------- rotations
def skew(v) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def so3_exp(phi) -> np.ndarray:
    """Rodrigues: rotation vector (3,) -> (3,3)."""
    th = math.sqrt(phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2])
    K = skew(phi)
    if th < 1e-8:
        return np.eye(3) + K + 0.5 * K @ K
    return np.eye(3) + (math.sin(th) / th) * K + ((1 - math.cos(th)) / (th * th)) * K @ K


def so3_log(R) -> np.ndarray:
    c = max(-1.0, min(1.0, 0.5 * (R[0, 0] + R[1, 1] + R[2, 2] - 1.0)))
    th = math.acos(c)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-7:
        return 0.5 * w
    if th > math.pi - 1e-6:      # near pi: use eigen-decomposition
        vals, vecs = np.linalg.eigh(0.5 * (R + R.T))
        ax = vecs[:, np.argmax(vals)]
        return ax * th
    return (th / (2 * math.sin(th))) * w


def matrix_to_rpy(R) -> tuple[float, float, float]:
    """(3,3) -> roll, pitch, yaw (ZYX intrinsic, matches core.types.rpy_to_matrix)."""
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    roll = math.atan2(R[2, 1], R[2, 2])
    yaw = math.atan2(R[1, 0], R[0, 0])
    return roll, pitch, yaw


def matrix_to_quat(R) -> np.ndarray:
    """(3,3) -> quaternion (x, y, z, w), w >= 0."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w])
    q /= np.linalg.norm(q)
    return q if q[3] >= 0 else -q


def quat_to_matrix(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def pose_from_matrix(p, R) -> Pose:
    r, pch, y = matrix_to_rpy(R)
    return Pose(float(p[0]), float(p[1]), float(p[2]), r, pch, y)


# ----------------------------------------------------------------- random processes
class GaussMarkov:
    """Vector first-order Gauss-Markov process with stationary std ``sigma``
    and correlation time ``tau`` (s) (both scalar or per-element arrays),
    discretised exactly:

        x_{k+1} = phi x_k + sqrt(1 - phi^2) sigma w_k,  phi = exp(-dt/tau)

    Initialised from the stationary distribution (so statistics are valid
    from the first sample). tau = inf -> random constant; tau <= 0 -> white.
    phi is cached for repeated dt (the common fixed-rate case).
    """

    def __init__(self, sigma, tau, rng: np.random.Generator, dim: int = 3):
        self.dim = dim
        self.sigma = np.broadcast_to(np.asarray(sigma, float), (dim,)).copy()
        self.rng = rng
        self.tau = tau
        self.x = self.sigma * rng.standard_normal(dim)

    @property
    def tau(self):
        return self._tau

    @tau.setter
    def tau(self, v):
        self._tau = np.broadcast_to(np.asarray(v, float), (self.dim,)).copy()
        self._dt = None

    def coeffs(self, dt: float):
        """(phi, gain) arrays for step dt (cached), for jitted callers that
        update ``x`` in place as x = phi x + gain w."""
        if dt != self._dt:
            self.step_coeffs(dt)
        return self._phi, self._gain

    def step_coeffs(self, dt):
        tau = self._tau
        with np.errstate(divide="ignore", invalid="ignore"):
            phi = np.where(tau <= 0, 0.0, np.where(np.isinf(tau), 1.0, np.exp(-max(dt, 0.0) / tau)))
        self._phi = phi
        self._gain = np.sqrt(np.maximum(1 - phi * phi, 0.0)) * self.sigma
        self._dt = dt

    def step(self, dt: float) -> np.ndarray:
        if dt != self._dt:
            tau = self._tau
            with np.errstate(divide="ignore", invalid="ignore"):
                phi = np.where(tau <= 0, 0.0, np.where(np.isinf(tau), 1.0, np.exp(-max(dt, 0.0) / tau)))
            self._phi = phi
            self._gain = np.sqrt(np.maximum(1 - phi * phi, 0.0)) * self.sigma
            self._dt = dt
        self.x = self._phi * self.x + self._gain * self.rng.standard_normal(self.dim)
        return self.x


def cross3(a, b) -> np.ndarray:
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


# ----------------------------------------------------------------- frames
# camera_link (REP-103: x fwd, y left, z up) -> optical (x right, y down, z fwd)
R_LINK_FROM_OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def sensor_world_RT(sensor, robot) -> tuple[np.ndarray, np.ndarray]:
    """World rotation (3,3) and position (3,) of a sensor's mount frame.

    If ``sensor.parent_link`` is set and ``robot.link_transforms()`` provides
    that link (e.g. an arm-mounted wrist camera), the mount is relative to
    that link; otherwise relative to the robot base (``robot.state.pose``).
    """
    Rm = sensor._R_mount
    tm = sensor._t_mount
    parent = getattr(sensor, "parent_link", None)
    if parent:
        try:
            T = robot.link_transforms().get(parent)
        except Exception:      # robot without TF support
            T = None
        if T is not None:
            T = np.asarray(T, float)
            return T[:3, :3] @ Rm, T[:3, :3] @ tm + T[:3, 3]
    pose = robot.state.pose
    Rb = rpy_to_matrix(pose.roll, pose.pitch, pose.yaw)
    return Rb @ Rm, Rb @ tm + np.array([pose.x, pose.y, pose.z])


def init_mount(sensor) -> None:
    sensor._R_mount = sensor.mount.rotation_matrix()
    sensor._t_mount = sensor.mount.position
    sensor.parent_link = sensor.cfg.get("parent_link")


# ----------------------------------------------------------------- ray casting
def _subset_geometry(g: SceneGeometry, s_mask, c_mask, b_mask) -> SceneGeometry:
    return SceneGeometry(
        sphere_center=g.sphere_center[s_mask], sphere_radius=g.sphere_radius[s_mask],
        sphere_density=g.sphere_density[s_mask], sphere_owner=g.sphere_owner[s_mask],
        capsule_p0=g.capsule_p0[c_mask], capsule_p1=g.capsule_p1[c_mask],
        capsule_radius=g.capsule_radius[c_mask], capsule_rigid=g.capsule_rigid[c_mask],
        capsule_owner=g.capsule_owner[c_mask],
        box_lo=g.box_lo[b_mask], box_hi=g.box_hi[b_mask], version=g.version)


def _in_range_cone(c, rad, origin, max_range, axis, cos_half, sin_half):
    """Mask of bounding spheres (c (N,3), rad (N,)) intersecting the ball of
    radius max_range around origin and (if axis is not None) the cone."""
    d = c - origin
    dist = np.sqrt(np.einsum("ij,ij->i", d, d))
    m = dist - rad <= max_range
    if axis is not None:
        along = d @ axis
        perp = np.sqrt(np.maximum(dist * dist - along * along, 0.0))
        # sphere intersects cone iff angular distance - asin(r/d) <= half angle
        # conservative test: perp*cos - along*sin <= rad
        m &= (perp * cos_half - along * sin_half <= rad) | (dist <= rad)
    return m


class SceneCaster:
    """Ray-cast the environment from one sensor.

    ``cast(env, origins, dirs, max_range, u, center, axis, half_angle)``
    returns (dist, kind, index, ctx) where ``index`` refers to the
    primitive arrays in ``ctx`` (a dict with the (possibly culled)
    ``geom`` and the fruit subset ``fruit_ids``, ``fruit_pos``,
    ``fruit_radius``) so callers can compute normals / colours.

    cfg keys: ``raycaster`` (backend name, default "numba"; falls back to the
    numpy reference automatically), ``cull_geometry`` ("auto" | true | false;
    auto = cull only for the numpy reference backend).
    """

    def __init__(self, cfg: dict):
        from agsim.sensors.raycast import _BACKENDS, get_raycaster
        name = cfg.get("raycaster", "numba")
        self.fn = get_raycaster(name)
        self.backend = next((k for k, v in _BACKENDS.items() if v is self.fn), "numpy")
        cull = cfg.get("cull_geometry", "auto")
        self.cull = (self.backend == "numpy") if cull == "auto" else bool(cull)
        self._cache_key = None
        self._cache_geom = None
        self._cap_c = None

    def _capsule_bounds(self, g):
        c = 0.5 * (g.capsule_p0 + g.capsule_p1)
        r = 0.5 * np.linalg.norm(g.capsule_p1 - g.capsule_p0, axis=1) + g.capsule_radius
        return c, r

    def geometry_for(self, env, center, max_range, axis=None, half_angle=None):
        g = env.geometry
        if not self.cull:
            return g
        center = np.asarray(center, float)
        if axis is not None:
            cos_h, sin_h = math.cos(half_angle), math.sin(half_angle)
        else:
            cos_h = sin_h = 0.0
        if self._cap_c is None or self._cap_c[0] is not g or self._cap_c[1] != g.version:
            self._cap_c = (g, g.version, *self._capsule_bounds(g))
        s_mask = _in_range_cone(g.sphere_center, g.sphere_radius, center, max_range, axis, cos_h, sin_h)
        c_mask = _in_range_cone(self._cap_c[2], self._cap_c[3], center, max_range, axis, cos_h, sin_h)
        if g.box_lo.shape[0]:
            bc = 0.5 * (g.box_lo + g.box_hi)
            br = 0.5 * np.linalg.norm(g.box_hi - g.box_lo, axis=1)
            b_mask = _in_range_cone(bc, br, center, max_range, axis, cos_h, sin_h)
        else:
            b_mask = np.zeros(0, bool)
        return _subset_geometry(g, s_mask, c_mask, b_mask)

    @staticmethod
    def fruit_subset(env, center, max_range):
        f = getattr(env, "fruits", None)
        if f is None or f.n == 0:
            return np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros(0)
        d2 = np.sum((f.pos - center) ** 2, axis=1)
        m = d2 < (max_range + 0.2) ** 2
        st = f.state
        vis = np.zeros_like(m)
        for s in VISIBLE_FRUIT_STATES:
            vis |= st == s
        ids = np.nonzero(m & vis)[0]
        return ids, f.pos[ids], f.radius[ids]

    def cast(self, env, origins, dirs, max_range, u=None, center=None, axis=None,
             half_angle=None, ground_z=None, with_fruit=True):
        center = origins[0] if center is None else center
        mr = float(np.max(max_range))
        geom = self.geometry_for(env, center, mr, axis, half_angle)
        if with_fruit:
            fid, fpos, frad = self.fruit_subset(env, center, mr)
        else:
            fid, fpos, frad = np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros(0)
        if ground_z is None:
            ground_z = float(np.asarray(env.terrain_height(center[0], center[1])))
        dist, kind, index = self.fn(geom, origins, dirs, max_range, u=u,
                                    fruit_pos=fpos if fid.size else None,
                                    fruit_radius=frad if fid.size else None,
                                    ground_z=ground_z)
        ctx = {"geom": geom, "fruit_ids": fid, "fruit_pos": fpos, "fruit_radius": frad,
               "ground_z": ground_z}
        return dist, kind, index, ctx


def logistic(x):
    return 1.0 / (1.0 + np.exp(-x))


def default_mount_rpy_matrix(rpy) -> np.ndarray:
    return rpy_to_matrix(*rpy)
