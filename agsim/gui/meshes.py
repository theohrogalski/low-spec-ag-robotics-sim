"""Procedural unit meshes used for instanced rendering.

Every function returns float32 vertex arrays and uint32 index arrays (or a
non-indexed float32 array) in *unit* space; instance attributes place, scale
and orient them in the vertex shaders.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=8)
def icosphere(subdiv: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Unit icosphere: (V,3) positions (== normals), (T*3,) uint32 indices.
    subdiv 0 -> 20 tris, 1 -> 80, 2 -> 320, 3 -> 1280."""
    t = (1.0 + math.sqrt(5.0)) / 2.0
    verts = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
             (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
             (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    verts = [np.array(v, np.float64) / np.linalg.norm(v) for v in verts]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
             (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
             (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
             (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(subdiv):
        cache: dict = {}

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = verts[a] + verts[b]
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]
        nf = []
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = nf
    v = np.array(verts, np.float32)
    i = np.array(faces, np.uint32).reshape(-1)
    return v, i


@lru_cache(maxsize=8)
def capsule(segments: int = 8, cap_rings: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Unit capsule along local +z from end 0 to end 1.

    Vertex layout (5 floats): offset xyz (unit sphere / radial direction, scaled
    by the instance radius), t (0 at p0, 1 at p1), u (angle / 2pi, for bark).
    cap_rings = 0 -> open prism (cheap far LOD)."""
    vs, idx = [], []
    rings = []   # list of (t, z_off, r_scale)
    for k in range(cap_rings, 0, -1):           # bottom hemisphere
        a = (k / (cap_rings + 1)) * (math.pi / 2)
        rings.append((0.0, -math.sin(a), math.cos(a)))
    rings.append((0.0, 0.0, 1.0))
    rings.append((1.0, 0.0, 1.0))
    for k in range(1, cap_rings + 1):           # top hemisphere
        a = (k / (cap_rings + 1)) * (math.pi / 2)
        rings.append((1.0, math.sin(a), math.cos(a)))
    for (tt, zo, rs) in rings:
        for s in range(segments + 1):
            ang = 2 * math.pi * s / segments
            vs.append((math.cos(ang) * rs, math.sin(ang) * rs, zo, tt, s / segments))
    nr = len(rings)
    for r in range(nr - 1):
        for s in range(segments):
            a = r * (segments + 1) + s
            b = a + segments + 1
            idx += [a, b, a + 1, a + 1, b, b + 1]
    if cap_rings > 0:   # poles
        bot = len(vs); vs.append((0, 0, -1, 0.0, 0.5))
        top = len(vs); vs.append((0, 0, 1, 1.0, 0.5))
        for s in range(segments):
            idx += [bot, s + 1, s]
            base = (nr - 1) * (segments + 1)
            idx += [top, base + s, base + s + 1]
    return np.array(vs, np.float32), np.array(idx, np.uint32)


def box() -> tuple[np.ndarray, np.ndarray]:
    """Unit cube [-0.5,0.5]^3 with flat normals: (24,6) pos+normal, (36,) idx."""
    vs, idx = [], []
    for axis in range(3):
        for sgn in (-1.0, 1.0):
            n = np.zeros(3); n[axis] = sgn
            u = np.zeros(3); u[(axis + 1) % 3] = 1
            v = np.cross(n, u)
            base = len(vs)
            for (a, b) in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = 0.5 * n + 0.5 * a * u + 0.5 * b * v
                vs.append((*p, *n))
            idx += [base, base + 1, base + 2, base, base + 2, base + 3]
    return np.array(vs, np.float32), np.array(idx, np.uint32)


def cylinder(segments: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Unit cylinder radius 1, z in [-0.5, 0.5], with caps: pos+normal."""
    vs, idx = [], []
    for s in range(segments + 1):
        a = 2 * math.pi * s / segments
        c, sn = math.cos(a), math.sin(a)
        vs.append((c, sn, -0.5, c, sn, 0)); vs.append((c, sn, 0.5, c, sn, 0))
    for s in range(segments):
        a = 2 * s
        idx += [a, a + 2, a + 1, a + 1, a + 2, a + 3]
    for z, nz in ((-0.5, -1.0), (0.5, 1.0)):
        center = len(vs); vs.append((0, 0, z, 0, 0, nz))
        for s in range(segments + 1):
            a = 2 * math.pi * s / segments
            vs.append((math.cos(a), math.sin(a), z, 0, 0, nz))
        for s in range(segments):
            if nz > 0:
                idx += [center, center + 1 + s, center + 2 + s]
            else:
                idx += [center, center + 2 + s, center + 1 + s]
    return np.array(vs, np.float32), np.array(idx, np.uint32)


def sphere_pn(subdiv: int = 2) -> tuple[np.ndarray, np.ndarray]:
    v, i = icosphere(subdiv)
    return np.c_[v, v].astype(np.float32), i


def quad_corners() -> np.ndarray:
    """Triangle-strip unit quad corners in [-1,1]^2."""
    return np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]], np.float32)
