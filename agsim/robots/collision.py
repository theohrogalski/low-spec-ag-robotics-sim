"""Cheap robot collision checks. OWNER: robots team.

Every robot is approximated by vertical cylinders (centre xy, radius r,
z range [z_lo, z_hi]) - ``URDFRobot.collision_circles()``: one for drones, a
chain of k = ceil(2.5 L/W) along the body for ground robots.

Static obstacles are the *rigid* capsules (trunks, thick branches) and the
axis-aligned boxes (bins, posts) of ``env.geometry``. Rigid capsules are put
in a uniform 2-D grid hash (cell = 2 m) built once per ``geometry.version``
and cached on the environment object, so a query touches only nearby
capsules and is usually rejected by an AABB test before the exact
segment-segment distance (Ericson, *Real-Time Collision Detection* 5.1.9).

Robot-robot collisions use the fleet list kept on the env object
(``fleet_of(env)``); robots register themselves on their first ``step``.
"""
from __future__ import annotations

import math

import numpy as np

CELL = 2.0


def seg_seg_dist(p1, q1, p2, q2):
    """Distance between segment p1-q1 (single, (3,)) and N segments p2-q2 ((N,3)).
    Returns (N,) distances."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = float(d1 @ d1)
    e = np.einsum("ij,ij->i", d2, d2)
    f = np.einsum("ij,ij->i", d2, r)
    c = r @ d1
    b = d2 @ d1
    eps = 1e-12
    if a <= eps:
        s = np.zeros_like(e)
        t = np.where(e > eps, np.clip(f / np.maximum(e, eps), 0.0, 1.0), 0.0)
    else:
        denom = a * e - b * b
        s = np.where(denom > eps, np.clip((b * f - c * e) / np.maximum(denom, eps), 0.0, 1.0), 0.0)
        t = np.where(e > eps, (b * s + f) / np.maximum(e, eps), 0.0)
        lo = t < 0.0
        hi = t > 1.0
        s = np.where(lo, np.clip(-c / a, 0.0, 1.0), s)
        s = np.where(hi, np.clip((b - c) / a, 0.0, 1.0), s)
        t = np.clip(t, 0.0, 1.0)
    cp1 = p1 + s[:, None] * d1
    cp2 = p2 + t[:, None] * d2
    return np.sqrt(np.einsum("ij,ij->i", cp1 - cp2, cp1 - cp2))


class StaticObstacles:
    """Grid hash over rigid capsules + list of boxes for one geometry version."""

    def __init__(self, geom):
        self.version = getattr(geom, "version", 0)
        rigid = np.asarray(geom.capsule_rigid, bool) if len(geom.capsule_rigid) else np.zeros(0, bool)
        idx = np.nonzero(rigid)[0]
        self.cap_idx = idx
        self.p0 = np.asarray(geom.capsule_p0, float)[idx]
        self.p1 = np.asarray(geom.capsule_p1, float)[idx]
        self.rad = np.asarray(geom.capsule_radius, float)[idx]
        lo = np.minimum(self.p0, self.p1) - self.rad[:, None]
        hi = np.maximum(self.p0, self.p1) + self.rad[:, None]
        self.lo, self.hi = lo, hi
        self.grid: dict[tuple[int, int], np.ndarray] = {}
        tmp: dict[tuple[int, int], list[int]] = {}
        for k in range(len(idx)):
            for ix in range(int(math.floor(lo[k, 0] / CELL)), int(math.floor(hi[k, 0] / CELL)) + 1):
                for iy in range(int(math.floor(lo[k, 1] / CELL)), int(math.floor(hi[k, 1] / CELL)) + 1):
                    tmp.setdefault((ix, iy), []).append(k)
        self.grid = {key: np.array(v, np.int64) for key, v in tmp.items()}
        self.box_lo = np.asarray(geom.box_lo, float)
        self.box_hi = np.asarray(geom.box_hi, float)

    def penetration(self, x, y, r, z_lo, z_hi) -> tuple[float, str]:
        """Max penetration depth (m, >0 = collision) of the robot cylinder, and what it hit."""
        best, what = 0.0, ""
        if self.grid:
            cands = []
            for ix in range(int(math.floor((x - r) / CELL)), int(math.floor((x + r) / CELL)) + 1):
                for iy in range(int(math.floor((y - r) / CELL)), int(math.floor((y + r) / CELL)) + 1):
                    c = self.grid.get((ix, iy))
                    if c is not None:
                        cands.append(c)
            if cands:
                c = np.unique(np.concatenate(cands)) if len(cands) > 1 else cands[0]
                lo, hi = self.lo[c], self.hi[c]
                m = ((lo[:, 0] < x + r) & (hi[:, 0] > x - r) & (lo[:, 1] < y + r) & (hi[:, 1] > y - r)
                     & (lo[:, 2] < z_hi) & (hi[:, 2] > z_lo))
                if m.any():
                    c = c[m]
                    d = seg_seg_dist(np.array([x, y, z_lo]), np.array([x, y, z_hi]), self.p0[c], self.p1[c])
                    pen = r + self.rad[c] - d
                    k = int(np.argmax(pen))
                    if pen[k] > best:
                        best, what = float(pen[k]), f"capsule:{int(self.cap_idx[c[k]])}"
        if len(self.box_lo):
            bl, bh = self.box_lo, self.box_hi
            zov = (bl[:, 2] < z_hi) & (bh[:, 2] > z_lo)
            if zov.any():
                dx = np.maximum(np.maximum(bl[:, 0] - x, x - bh[:, 0]), 0.0)
                dy = np.maximum(np.maximum(bl[:, 1] - y, y - bh[:, 1]), 0.0)
                pen = np.where(zov, r - np.hypot(dx, dy), -1.0)
                k = int(np.argmax(pen))
                if pen[k] > best:
                    best, what = float(pen[k]), f"box:{k}"
        return best, what


def obstacles_of(env) -> StaticObstacles | None:
    geom = getattr(env, "geometry", None)
    if geom is None:
        return None
    cache = getattr(env, "_agsim_robot_obstacles", None)
    if cache is None or cache.version != getattr(geom, "version", 0) or cache._geom_id != id(geom):
        cache = StaticObstacles(geom)
        cache._geom_id = id(geom)
        try:
            env._agsim_robot_obstacles = cache
        except Exception:
            pass
    return cache


def fleet_of(env) -> list:
    """Robots sharing this environment (registered on first step)."""
    fl = getattr(env, "_agsim_fleet", None)
    if fl is None:
        fl = []
        try:
            env._agsim_fleet = fl
        except Exception:
            pass
    return fl


def robot_penetration(robot, x, y, z_lo, z_hi, r, fleet) -> tuple[float, str]:
    best, what = 0.0, ""
    for o in fleet:
        if o is robot:
            continue
        # broad phase: bounding circle of the other robot (offsets + radius)
        bo = getattr(o, "_bound_r", None)
        if bo is None:
            offs = np.atleast_1d(np.asarray(getattr(o, "col_offsets", 0.0), float))
            bo = o._bound_r = float(np.max(np.abs(offs))) + float(getattr(o, "collision_radius", 0.5))
        op = o.state.pose
        if math.hypot(x - op.x, y - op.y) >= r + bo:
            continue
        for ox, oy, ozl, ozh, orr in o.collision_circles():
            if ozl >= z_hi or ozh <= z_lo:
                continue
            pen = r + orr - math.hypot(x - ox, y - oy)
            if pen > best:
                best, what = pen, f"robot:{o.id}"
    return best, what
