"""Renderer-facing scene data (pure numpy, no GL).

``StaticScene``  - built once (and whenever ``geometry_version`` changes) from
                   ``env.geometry`` + ``env.trees()/lanes()/bins()``.
``FrameScene``   - built every frame from ``sim.snapshot()`` + robot visuals.

Keeping these GL-free lets unit tests construct exact scenes (e.g. a known
fruit setup) and feed them straight into ``Renderer.render``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .glmath import pose_matrix, rot_z

F32 = np.float32


def _z(n, k=3):
    return np.zeros((n, k), F32) if k else np.zeros((n,), F32)


@dataclass
class StaticScene:
    sphere_center: np.ndarray = field(default_factory=lambda: _z(0))
    sphere_radius: np.ndarray = field(default_factory=lambda: _z(0, 0))
    sphere_density: np.ndarray = field(default_factory=lambda: _z(0, 0))
    capsule_p0: np.ndarray = field(default_factory=lambda: _z(0))
    capsule_p1: np.ndarray = field(default_factory=lambda: _z(0))
    capsule_radius: np.ndarray = field(default_factory=lambda: _z(0, 0))
    box_lo: np.ndarray = field(default_factory=lambda: _z(0))
    box_hi: np.ndarray = field(default_factory=lambda: _z(0))
    box_color: np.ndarray = field(default_factory=lambda: _z(0, 4))
    lanes: list = field(default_factory=list)      # (x0,y0,x1,y1,width)
    rows: list = field(default_factory=list)       # (x0,y0,x1,y1)
    row_width: float = 1.1
    field_rect: tuple = (-10.0, -10.0, 10.0, 10.0)
    sphere_owner: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))  # tree id (-1 none)
    tree_pos: np.ndarray = field(default_factory=lambda: _z(0))
    tree_canopy: np.ndarray = field(default_factory=lambda: _z(0, 0))
    tree_height: np.ndarray = field(default_factory=lambda: _z(0, 0))
    bins: list = field(default_factory=list)       # dicts {'id','pos','capacity','count'}
    stations: list = field(default_factory=list)
    bounds: tuple = (-10.0, 10.0, -10.0, 10.0)
    ground_z: float = 0.0
    version: int = 0

    @property
    def center(self) -> np.ndarray:
        x0, x1, y0, y1 = self.bounds
        return np.array([(x0 + x1) / 2, (y0 + y1) / 2, self.ground_z])

    @property
    def extent(self) -> float:
        x0, x1, y0, y1 = self.bounds
        return float(max(x1 - x0, y1 - y0))


@dataclass
class FrameScene:
    t: float = 0.0
    fruit_pos: np.ndarray | None = None        # (N,3)
    fruit_radius: np.ndarray | None = None     # (N,)
    fruit_ripeness: np.ndarray | None = None
    fruit_state: np.ndarray | None = None
    fruit_bruise: np.ndarray | None = None
    prims: dict = field(default_factory=dict)  # 'box'|'cylinder'|'sphere' -> (K,24) f32
    blobs: np.ndarray = field(default_factory=lambda: _z(0, 8))   # x,y,rx,ry,str,yaw,z,kind
    lines: np.ndarray = field(default_factory=lambda: _z(0, 12))  # p0,w,p1,dash,rgba
    points: np.ndarray = field(default_factory=lambda: _z(0, 9))  # p,size,rgba,shape
    focus: np.ndarray | None = None            # shadow-map centre (camera target)


# ------------------------------------------------------------------ static
def _lane_tuple(l):
    p0, p1 = l["p0"], l["p1"]
    return (float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]), float(l.get("width", 2.0)))


def foliage_clusters(center: np.ndarray, radius: np.ndarray, density: np.ndarray, owner: np.ndarray,
                     per: int = 6, max_k: int = 8, shrink: float = 0.82, seed: int = 11) -> np.ndarray:
    """Distance LOD for canopies: k-means each tree's foliage spheres (``owner`` = tree id) into
    ~n/``per`` clusters and return impostor rows (x, y, z, r, density, seed). A cluster's radius is
    the bounding radius of its members times ``shrink`` (bounding spheres over-estimate the leafy
    volume). Spheres without an owner are grouped in 4 m cells."""
    rng = np.random.default_rng(seed)
    n = len(radius)
    if n == 0:
        return np.zeros((0, 6), F32)
    own = owner.astype(np.int64).copy()
    loose = own < 0
    if loose.any():
        cell = np.floor(center[loose, :2] / 4.0).astype(np.int64)
        own[loose] = 10_000_000 + cell[:, 0] * 10_007 + cell[:, 1]
    out = []
    order = np.argsort(own, kind="stable")
    uniq, start = np.unique(own[order], return_index=True)
    end = np.r_[start[1:], n]
    for s0, e0 in zip(start, end):
        idx = order[s0:e0]
        c, r, d = center[idx].astype(np.float64), radius[idx].astype(np.float64), density[idx]
        k = int(np.clip(round(len(idx) / per), 1, max_k))
        cent = c[rng.choice(len(idx), k, replace=False)]
        for _ in range(6):
            lab = np.argmin(((c[:, None, :] - cent[None]) ** 2).sum(-1), axis=1)
            for j in range(k):
                m = lab == j
                if m.any():
                    cent[j] = np.average(c[m], axis=0, weights=r[m] ** 3)
        lab = np.argmin(((c[:, None, :] - cent[None]) ** 2).sum(-1), axis=1)
        for j in range(k):
            m = lab == j
            if not m.any():
                continue
            rr = float((np.linalg.norm(c[m] - cent[j], axis=1) + r[m]).max()) * shrink
            out.append((*cent[j], max(rr, float(r[m].max())), float(d[m].mean()), rng.random() * 100.0))
    return np.asarray(out, F32)


def static_from_env(env) -> StaticScene:
    """Extract everything the renderer draws statically from an Environment."""
    g = env.geometry
    s = StaticScene()
    f = lambda a, k=None: np.ascontiguousarray(np.asarray(a, F32).reshape((-1, k) if k else (-1,)))
    s.sphere_center = f(g.sphere_center, 3)
    s.sphere_radius = f(g.sphere_radius)
    s.sphere_density = f(g.sphere_density) if len(g.sphere_density) == len(g.sphere_radius) \
        else np.full(len(s.sphere_radius), 0.7, F32)
    own = getattr(g, "sphere_owner", None)
    s.sphere_owner = (np.asarray(own, np.int32).reshape(-1) if own is not None and len(own) == len(s.sphere_radius)
                      else np.full(len(s.sphere_radius), -1, np.int32))
    s.capsule_p0 = f(g.capsule_p0, 3)
    s.capsule_p1 = f(g.capsule_p1, 3)
    s.capsule_radius = f(g.capsule_radius)
    s.box_lo = f(g.box_lo, 3)
    s.box_hi = f(g.box_hi, 3)
    s.version = int(getattr(g, "version", 0))
    try:
        s.bounds = tuple(float(v) for v in env.bounds())
    except Exception:
        pass
    trees = list(env.trees() or [])
    if trees:
        s.tree_pos = np.array([t["pos"] for t in trees], F32).reshape(-1, 3)
        s.tree_canopy = np.array([t.get("canopy_radius", 1.0) for t in trees], F32)
        s.tree_height = np.array([t.get("height", 3.0) for t in trees], F32)
        s.ground_z = float(np.median(s.tree_pos[:, 2]))
        # tree rows -> herbicide strips (group by 'row')
        rows: dict = {}
        for t in trees:
            rows.setdefault(t.get("row", 0), []).append(t["pos"])
        for pts in rows.values():
            p = np.array(pts, float)
            if len(p) < 2:
                continue
            d = p[:, :2] - p[:, :2].mean(0)
            u = np.linalg.svd(d, full_matrices=False)[2][0]
            proj = d @ u
            a = p[:, :2].mean(0) + u * (proj.min() - 0.8)
            b = p[:, :2].mean(0) + u * (proj.max() + 0.8)
            s.rows.append((a[0], a[1], b[0], b[1]))
        xy = s.tree_pos[:, :2]
        pad = 2.5
        s.field_rect = (float(xy[:, 0].min() - pad), float(xy[:, 1].min() - pad),
                        float(xy[:, 0].max() + pad), float(xy[:, 1].max() + pad))
    s.lanes = [_lane_tuple(l) for l in (env.lanes() or [])][:24]
    s.rows = s.rows[:24]
    try:
        s.bins = list(env.bins() or [])
    except Exception:
        s.bins = []
    try:
        s.stations = list(env.charging_stations() or [])
    except Exception:
        s.stations = []
    s.box_color = classify_box_colors(s)
    return s


def classify_box_colors(s: StaticScene) -> np.ndarray:
    """Heuristic materials for infrastructure boxes: bins -> wooden crates,
    tall thin -> trellis posts, rest -> concrete/grey."""
    n = len(s.box_lo)
    col = np.tile(np.array([[0.62, 0.62, 0.60, 1.0]], F32), (n, 1))
    if n == 0:
        return col
    size = s.box_hi - s.box_lo
    ctr = (s.box_hi + s.box_lo) * 0.5
    post = (size[:, 2] > 1.0) & (size[:, 0] < 0.3) & (size[:, 1] < 0.3)
    col[post] = (0.55, 0.45, 0.33, 1.0)
    for b in s.bins:
        p = np.asarray(b["pos"], F32)
        d = np.linalg.norm(ctr[:, :2] - p[:2], axis=1)
        col[d < 0.8] = (0.72, 0.50, 0.28, 1.0)
    st = np.zeros(n, bool)
    for c in s.stations:
        p = np.asarray(c["pos"], F32)
        st |= np.linalg.norm(ctr[:, :2] - p[:2], axis=1) < 0.8
    col[st] = (0.25, 0.30, 0.38, 1.0)
    return col


# ------------------------------------------------------------------ robots
RIPENESS_STOPS = ((0.42, 0.62, 0.12), (0.93, 0.76, 0.18), (0.78, 0.07, 0.05))


def ripeness_rgb(r: np.ndarray) -> np.ndarray:
    """sRGB colour for ripeness 0..1 (same ramp as fruit.glsl) — used by UI."""
    r = np.clip(np.asarray(r, float), 0, 1)[..., None]
    g, y, rd = (np.array(c) for c in RIPENESS_STOPS)
    return np.where(r < 0.5, g + (y - g) * (r * 2), y + (rd - y) * ((r - 0.5) * 2))


def prim_instances(models: np.ndarray, colors: np.ndarray, mats: np.ndarray) -> np.ndarray:
    """Pack (K,4,4) models + (K,4) colors + (K,4) mats -> (K,24) f32 instance rows
    (model columns first, matching ``in_m0..in_m3`` in robot.glsl)."""
    k = len(models)
    out = np.empty((k, 24), F32)
    out[:, :16] = np.transpose(models, (0, 2, 1)).reshape(k, 16)
    out[:, 16:20] = colors
    out[:, 20:24] = mats
    return out


def box_instances(lo, hi, colors) -> np.ndarray:
    k = len(lo)
    m = np.zeros((k, 4, 4), F32)
    size = np.maximum(hi - lo, 1e-3)
    m[:, 0, 0], m[:, 1, 1], m[:, 2, 2], m[:, 3, 3] = size[:, 0], size[:, 1], size[:, 2], 1
    m[:, :3, 3] = (lo + hi) * 0.5
    mats = np.tile(np.array([[0.08, 16.0, 0.0, 0.0]], F32), (k, 1))
    return prim_instances(m, colors, mats)


class RobotVisualCache:
    """Pre-processes ``robot.visuals()`` into per-type arrays so per-frame work
    is one batched matmul: world = link_tf[link] @ origin @ scale (@ spin)."""

    MAT = {"metal": (0.6, 64.0), "plastic": (0.25, 24.0), "rubber": (0.03, 6.0)}

    def __init__(self, robots: list):
        self.items = []   # (robot_idx, link, type, origin (4,4), scale (4,4), color, mat, spin)
        for ri, rb in enumerate(robots):
            try:
                vis = list(rb.visuals() or [])
            except Exception:
                vis = []
            if not vis:
                vis = fallback_visuals(getattr(rb, "kind", "small_4w"))
            for v in vis:
                self._add(ri, v)
        self.by_type: dict = {}
        for typ in ("box", "cylinder", "sphere"):
            its = [it for it in self.items if it[2] == typ]
            self.by_type[typ] = (
                [it[0] for it in its], [it[1] for it in its],
                np.array([it[3] for it in its], float).reshape(-1, 4, 4),
                np.array([it[4] for it in its], float).reshape(-1, 4, 4),
                np.array([it[5] for it in its], F32).reshape(-1, 4),
                np.array([it[6] for it in its], F32).reshape(-1, 4),
                np.array([it[7] for it in its], float))

    def _add(self, ri, v):
        typ = v["type"]
        size = np.asarray(v["size"], float).reshape(-1)
        if typ == "box":
            sc = np.diag([size[0], size[1], size[2], 1.0])
        elif typ == "cylinder":
            sc = np.diag([size[0], size[0], size[1], 1.0])
        else:
            sc = np.diag([size[0], size[0], size[0], 1.0])
        origin = np.asarray(v.get("origin", np.eye(4)), float)
        color = tuple(v.get("color", (0.7, 0.7, 0.7, 1.0)))
        if len(color) == 3:
            color = (*color, 1.0)
        link = v.get("link", "base_link")
        lname = link.lower()
        spin = 1.0 if ("rotor" in lname or "prop" in lname) else 0.0
        emis = float(v.get("emissive", 0.0))
        mname = v.get("material", "metal" if max(color[:3]) - min(color[:3]) < 0.08 else "plastic")
        if "wheel" in lname or "track" in lname or "tire" in lname:
            mname = "rubber"
        sp, sh = self.MAT.get(mname, self.MAT["plastic"])
        mat = np.array([sp, sh, emis, 1.0 if typ != "box" else 0.0], F32)
        if spin and typ == "cylinder" and size[1] < 0.3 * size[0]:
            # rotor disc -> hub + two spinning blades (reads as a propeller)
            r = size[0]
            hub = np.diag([r * 0.18, r * 0.18, max(size[1], 0.01) * 2, 1.0])
            self.items.append((ri, link, "cylinder", origin, hub, np.array(color, F32), mat, 0.0))
            for k in range(2):
                blade = np.diag([2 * r, r * 0.16, 0.006, 1.0])
                o = origin @ rot_z(k * math.pi / 2 + 0.3)
                self.items.append((ri, link, "box", o, blade,
                                   np.array((0.10, 0.11, 0.12, 1.0), F32),
                                   np.array([0.3, 32.0, 0.0, 1.0], F32), 1.0))
            return
        self.items.append((ri, link, typ, origin, sc, np.array(color, F32), mat, spin))

    def build(self, robot_snaps: list, t: float) -> dict:
        out = {}
        for typ, (ridx, links, origin, sc, colors, mats, spin) in self.by_type.items():
            if not ridx:
                continue
            world = np.empty((len(ridx), 4, 4))
            for k, (ri, ln) in enumerate(zip(ridx, links)):
                rs = robot_snaps[ri] if ri < len(robot_snaps) else None
                if rs is None:
                    world[k] = np.eye(4)
                    continue
                T = (rs.get("link_tf") or {}).get(ln)
                if T is None:
                    T = rs.get("_base_T")
                    if T is None:
                        T = pose_matrix(rs["pose"])
                        rs["_base_T"] = T
                world[k] = T
            loc = origin
            if spin.any():
                loc = origin.copy()
                for k in np.nonzero(spin)[0]:
                    loc[k] = origin[k] @ rot_z(t * 37.0 + k * 1.3)
            models = np.einsum("kij,kjl,klm->kim", world, loc, sc).astype(F32)
            out[typ] = prim_instances(models, colors, mats)
        return out


def fallback_visuals(kind: str) -> list:
    """Simple primitive models when a robot has no URDF visuals yet."""
    I = np.eye(4)

    def T(x, y, z):
        m = np.eye(4); m[:3, 3] = (x, y, z); return m
    if "drone" in kind:
        v = [{"link": "base_link", "type": "box", "size": (0.34, 0.34, 0.12), "origin": I,
              "color": (0.92, 0.93, 0.95, 1)}]
        for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
            v.append({"link": "base_link", "type": "cylinder", "size": (0.02, 0.33),
                      "origin": T(sx * 0.12, sy * 0.12, 0.02) @ _rot_to(np.array([sx, sy, 0.0])),
                      "color": (0.2, 0.2, 0.22, 1)})
            v.append({"link": f"rotor_{i}", "type": "cylinder", "size": (0.13, 0.01),
                      "origin": T(sx * 0.24, sy * 0.24, 0.07), "color": (0.15, 0.16, 0.18, 0.9)})
        return v
    L, W = (1.6, 1.1) if kind != "large_4w" else (3.2, 2.0)
    v = [{"link": "base_link", "type": "box", "size": (L, W, 0.35), "origin": T(0, 0, 0.35),
          "color": (0.95, 0.55, 0.12, 1)}]
    for sx in (-1, 1):
        for sy in (-1, 1):
            v.append({"link": "base_link", "type": "cylinder", "size": (0.22, 0.16),
                      "origin": T(sx * L * 0.35, sy * W * 0.55, 0.22) @ _rx(math.pi / 2),
                      "color": (0.12, 0.12, 0.13, 1)})
    return v


def _rx(a):
    m = np.eye(4); c, s = math.cos(a), math.sin(a)
    m[1, 1], m[1, 2], m[2, 1], m[2, 2] = c, -s, s, c
    return m


def _rot_to(d: np.ndarray) -> np.ndarray:
    """Rotation taking +z to direction d (4,4)."""
    d = d / np.linalg.norm(d)
    z = np.array([0, 0, 1.0])
    v = np.cross(z, d)
    c = float(z @ d)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(4) if c > 0 else _rx(math.pi)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + vx + vx @ vx * (1 / (1 + c))
    m = np.eye(4); m[:3, :3] = R
    return m
