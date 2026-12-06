"""Tiny float32 matrix helpers for the renderer (column-vector convention).

All matrices are numpy (4,4) float32 in *row-major math* layout, i.e. ``M @ v``.
They are uploaded to GLSL with ``M.T.tobytes()`` (GLSL is column-major).
World frame is REP-103: x east, y north, z up.
"""
from __future__ import annotations

import math

import numpy as np


def perspective(fovy_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    m = np.zeros((4, 4), np.float32)
    m[0, 0] = f / max(aspect, 1e-6)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2.0 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def ortho(l, r, b, t, n, f) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = 2.0 / (r - l)
    m[1, 1] = 2.0 / (t - b)
    m[2, 2] = -2.0 / (f - n)
    m[0, 3] = -(r + l) / (r - l)
    m[1, 3] = -(t + b) / (t - b)
    m[2, 3] = -(f + n) / (f - n)
    return m


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    eye = np.asarray(eye, np.float64)
    target = np.asarray(target, np.float64)
    fwd = target - eye
    fwd /= max(np.linalg.norm(fwd), 1e-9)
    up = np.asarray(up, np.float64)
    side = np.cross(fwd, up)
    if np.linalg.norm(side) < 1e-6:            # looking straight up/down
        side = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
    side /= np.linalg.norm(side)
    u = np.cross(side, fwd)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = side
    m[1, :3] = u
    m[2, :3] = -fwd
    m[0, 3] = -side @ eye
    m[1, 3] = -u @ eye
    m[2, 3] = fwd @ eye
    return m


def frustum_planes(viewproj: np.ndarray) -> np.ndarray:
    """(6,4) normalised planes (a,b,c,d) with a*x+b*y+c*z+d >= 0 inside."""
    m = viewproj.astype(np.float64)
    planes = np.array([m[3] + m[0], m[3] - m[0], m[3] + m[1],
                       m[3] - m[1], m[3] + m[2], m[3] - m[2]])
    n = np.linalg.norm(planes[:, :3], axis=1, keepdims=True)
    return planes / np.maximum(n, 1e-12)


def spheres_in_frustum(planes: np.ndarray, centers: np.ndarray, radii) -> np.ndarray:
    """Boolean mask of spheres intersecting the frustum (vectorised)."""
    d = centers @ planes[:, :3].T + planes[:, 3]
    return np.all(d >= -np.asarray(radii).reshape(-1, 1), axis=1)


def aabbs_in_frustum(planes: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Boolean mask of AABBs (K,3) intersecting the frustum ("p-vertex" test)."""
    n = planes[:, :3]
    # positive vertex per (box, plane)
    pv = np.where(n[None, :, :] >= 0, hi[:, None, :], lo[:, None, :])
    d = np.einsum("kpj,pj->kp", pv, n) + planes[:, 3]
    return np.all(d >= 0, axis=1)


def rpy_matrix(roll, pitch, yaw) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def pose_matrix(pose6) -> np.ndarray:
    """(x,y,z,r,p,y) -> (4,4) float64 world transform."""
    m = np.eye(4)
    m[:3, :3] = rpy_matrix(pose6[3], pose6[4], pose6[5])
    m[:3, 3] = pose6[:3]
    return m


def rot_z(a: float) -> np.ndarray:
    m = np.eye(4)
    c, s = math.cos(a), math.sin(a)
    m[0, 0], m[0, 1], m[1, 0], m[1, 1] = c, -s, s, c
    return m


def translate(x, y, z) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def scale(sx, sy, sz) -> np.ndarray:
    return np.diag([sx, sy, sz, 1.0])


def project(viewproj: np.ndarray, pts: np.ndarray, width: float, height: float):
    """World points (N,3) -> (screen xy (N,2) in pixels (top-left origin), visible mask)."""
    pts = np.atleast_2d(np.asarray(pts, np.float64))
    h = np.c_[pts, np.ones(len(pts))] @ viewproj.T.astype(np.float64)
    w = h[:, 3]
    vis = w > 1e-4
    ndc = h[:, :3] / np.where(vis, w, 1.0)[:, None]
    sx = (ndc[:, 0] * 0.5 + 0.5) * width
    sy = (1.0 - (ndc[:, 1] * 0.5 + 0.5)) * height
    vis &= (np.abs(ndc[:, 0]) <= 1.2) & (np.abs(ndc[:, 1]) <= 1.2) & (ndc[:, 2] <= 1.0)
    return np.c_[sx, sy], vis
