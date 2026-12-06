"""Navigation helpers for the classical skill library. OWNER: control-classical.

Everything here works on the *static prior map* handed to brains in
``Observation.prior_map`` ({'lanes','trees','bins','charging','bounds'}) plus
the robot's own state estimate.  Nothing touches ``env``.

Contents
--------
* :class:`MapView`    cached numpy view of a prior map (tree circles, lanes,
                       row direction, side normals, canopy zone tests).
* lane graph planner  ground robots: lanes + headland corridor graph, Dijkstra,
                       straight-line shortcut when the segment is clear.
* :class:`PathTracker` pure-pursuit (default) or Stanley path tracking for
                       skid-steer and Ackermann bases, curvature limited by the
                       minimum turning radius for Ackermann robots.
* :func:`plan_drone_route` 3-D route for drones: direct inside free aisles,
                       otherwise egress -> climb -> cruise at safe altitude ->
                       descend outside the canopy zone -> horizontal approach.
* :func:`lidar_obstacle_ahead` stop test on LaserScan / PointCloud messages.

Conventions: world frame ``map`` (x east, y north, z up), metres, radians.
Ground twist = (vx forward body, wz yaw rate); drone twist = world-frame
(vx, vy, vz) + wz.

Side convention (``side`` = +1 / -1 for tree tasks): let ``u`` be the row
direction at the tree (direction of the nearest lane, canonicalised so that
u_x > 0, or u_y > 0 if the lane is exactly north-south) and ``n = (-u_y, u_x)``
its left normal.  ``side=+1`` is the face of the tree pointing along ``+n``
(for rows running east-west: the north face), ``side=-1`` along ``-n``.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np

from agsim.core.types import Pose

# ------------------------------------------------------------------ small math


def wrap(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.zeros_like(v)


def seg_point_dist(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Distance from p to segment ab and the segment parameter t in [0,1]."""
    ab = b - a
    L2 = float(ab @ ab)
    t = 0.0 if L2 < 1e-12 else float(np.clip((p - a) @ ab / L2, 0.0, 1.0))
    return float(np.linalg.norm(a + t * ab - p)), t


def segment_circles_clear(a, b, centers: np.ndarray, radii: np.ndarray) -> bool:
    """True if 2-D segment a->b does not enter any circle (vectorised)."""
    if centers.shape[0] == 0:
        return True
    a = np.asarray(a, float)[:2]
    b = np.asarray(b, float)[:2]
    ab = b - a
    L2 = float(ab @ ab)
    if L2 < 1e-12:
        d = np.linalg.norm(centers - a, axis=1)
    else:
        t = np.clip((centers - a) @ ab / L2, 0.0, 1.0)
        d = np.linalg.norm(a + t[:, None] * ab - centers, axis=1)
    return bool(np.all(d >= radii))


def _get(d, key, default=None):
    if isinstance(d, dict):
        return d.get(key, default)
    return getattr(d, key, default)


# ------------------------------------------------------------------ map view
class MapView:
    """Numpy view of ``obs.prior_map``. Build with :func:`map_view` (cached)."""

    def __init__(self, prior_map: dict | None):
        pm = prior_map or {}
        self.raw = pm
        trees = list(pm.get("trees", []) or [])
        self.trees = trees
        self.tree_ids = np.array([int(_get(t, "id", i)) for i, t in enumerate(trees)], dtype=np.int64)
        pos = np.array([list(_get(t, "pos", (0, 0, 0)))[:3] + [0.0] * (3 - len(list(_get(t, "pos", (0, 0, 0)))[:3]))
                        for t in trees], dtype=np.float64).reshape(-1, 3)
        self.tree_xy = pos[:, :2].copy()
        self.tree_zbase = pos[:, 2].copy()
        self.tree_h = np.array([float(_get(t, "height", 3.0)) for t in trees], dtype=np.float64)
        self.tree_r = np.array([float(_get(t, "canopy_radius", 1.0)) for t in trees], dtype=np.float64)
        self.tree_top = self.tree_zbase + self.tree_h
        self._id2idx = {int(t): i for i, t in enumerate(self.tree_ids)}
        lanes = list(pm.get("lanes", []) or [])
        self.lanes = lanes
        if lanes:
            p0 = np.array([np.asarray(_get(l, "p0"), float)[:2] for l in lanes])
            p1 = np.array([np.asarray(_get(l, "p1"), float)[:2] for l in lanes])
        else:
            p0 = p1 = np.zeros((0, 2))
        self.lane_p0, self.lane_p1 = p0, p1
        self.lane_w = np.array([float(_get(l, "width", 2.0)) for l in lanes], dtype=np.float64)
        self.lane_ids = [int(_get(l, "id", i)) for i, l in enumerate(lanes)]
        self.bins = list(pm.get("bins", []) or [])
        self.charging = list(pm.get("charging", []) or [])
        b = pm.get("bounds", None)
        self.bounds = tuple(float(x) for x in b) if b is not None else None
        self._graph_cache: dict = {}

    # ---- trees
    def tree_index(self, tree_id: int) -> int:
        if int(tree_id) not in self._id2idx:
            raise KeyError(f"unknown tree_id {tree_id}")
        return self._id2idx[int(tree_id)]

    def canopy_top(self) -> float:
        return float(self.tree_top.max()) if self.tree_top.size else 0.0

    def in_canopy_zone(self, xy, inflate: float = 0.0) -> bool:
        if self.tree_xy.shape[0] == 0:
            return False
        d = np.linalg.norm(self.tree_xy - np.asarray(xy, float)[:2], axis=1)
        return bool(np.any(d < self.tree_r + inflate))

    def push_out(self, xy, inflate: float, iters: int = 30) -> np.ndarray:
        """Nearest-ish point outside every inflated canopy circle (2-D)."""
        p = np.asarray(xy, float)[:2].copy()
        if self.tree_xy.shape[0] == 0:
            return p
        for _ in range(iters):
            d = np.linalg.norm(self.tree_xy - p, axis=1)
            pen = self.tree_r + inflate - d
            k = int(np.argmax(pen))
            if pen[k] <= 1e-6:
                return p
            away = p - self.tree_xy[k]
            if np.linalg.norm(away) < 1e-6:
                away = self.left_normal_at(p)
            p = self.tree_xy[k] + unit(away) * (self.tree_r[k] + inflate + 1e-3)
        return p

    # ---- lanes / rows
    def nearest_lane(self, xy) -> tuple[int, np.ndarray, float, float]:
        """(lane index, projected point, t in [0,1], distance). -1 if no lanes."""
        p = np.asarray(xy, float)[:2]
        best = (-1, p.copy(), 0.0, float("inf"))
        for i in range(self.lane_p0.shape[0]):
            d, t = seg_point_dist(self.lane_p0[i], self.lane_p1[i], p)
            if d < best[3]:
                best = (i, self.lane_p0[i] + t * (self.lane_p1[i] - self.lane_p0[i]), t, d)
        return best

    def lane_dir(self, i: int) -> np.ndarray:
        return canonical_dir(self.lane_p1[i] - self.lane_p0[i])

    def row_dir_at(self, xy) -> np.ndarray:
        """Canonical row direction (unit 2-D) near xy."""
        i, _, _, _ = self.nearest_lane(xy)
        if i >= 0:
            return self.lane_dir(i)
        # fall back: direction to nearest tree in the same 'row'
        if self.tree_xy.shape[0] >= 2:
            p = np.asarray(xy, float)[:2]
            k = int(np.argmin(np.linalg.norm(self.tree_xy - p, axis=1)))
            row = _get(self.trees[k], "row", None)
            others = [j for j in range(len(self.trees)) if j != k and _get(self.trees[j], "row", None) == row]
            if row is not None and others:
                j = min(others, key=lambda j: np.linalg.norm(self.tree_xy[j] - self.tree_xy[k]))
                return canonical_dir(self.tree_xy[j] - self.tree_xy[k])
        return np.array([1.0, 0.0])

    def left_normal_at(self, xy) -> np.ndarray:
        u = self.row_dir_at(xy)
        return np.array([-u[1], u[0]])

    def side_lane(self, tree_id: int, side: int) -> int:
        """Lane on the given side of a tree (closest lane whose centre is on that side), -1 if none."""
        k = self.tree_index(tree_id)
        c = self.tree_xy[k]
        n = self.left_normal_at(c) * (1 if side >= 0 else -1)
        best, bd = -1, float("inf")
        for i in range(self.lane_p0.shape[0]):
            d, t = seg_point_dist(self.lane_p0[i], self.lane_p1[i], c)
            proj = self.lane_p0[i] + t * (self.lane_p1[i] - self.lane_p0[i])
            if (proj - c) @ n > 0.05 and d < bd and t > -1e-9:
                best, bd = i, d
        return best

    def side_point(self, tree_id: int, side: int, standoff: float) -> tuple[np.ndarray, np.ndarray, int]:
        """Viewing/working point on a tree side.

        Returns (xy, outward normal n_side, lane index). The point is on the
        centre line of the lane on that side if one exists (clamped so it is no
        farther than canopy_radius + standoff from the trunk), else trunk +
        n_side * (canopy_radius + standoff).
        """
        k = self.tree_index(tree_id)
        c = self.tree_xy[k]
        n = self.left_normal_at(c) * (1 if side >= 0 else -1)
        li = self.side_lane(tree_id, side)
        want = self.tree_r[k] + standoff
        if li >= 0:
            d, t = seg_point_dist(self.lane_p0[li], self.lane_p1[li], c)
            proj = self.lane_p0[li] + t * (self.lane_p1[li] - self.lane_p0[li])
            # along-row coordinate of the trunk, lateral at the lane centre
            return proj.copy(), n, li
        return c + n * want, n, -1

    def nearest(self, items: list, xy, item_id=None) -> dict | None:
        if not items:
            return None
        if item_id is not None:
            for it in items:
                if int(_get(it, "id", -1)) == int(item_id):
                    return it
            return None
        p = np.asarray(xy, float)[:2]
        return min(items, key=lambda it: float(np.linalg.norm(np.asarray(_get(it, "pos"), float)[:2] - p)))

    # ---- obstacles for ground robots (trunks + lower canopy, conservative)
    def ground_obstacles(self, half_width: float) -> tuple[np.ndarray, np.ndarray]:
        r = np.maximum(0.3, 0.6 * self.tree_r) + half_width
        return self.tree_xy, r

    # ---- ground lane graph
    def lane_graph(self, headland_offset: float) -> "LaneGraph":
        key = round(float(headland_offset), 3)
        g = self._graph_cache.get(key)
        if g is None:
            g = LaneGraph.build(self, headland_offset)
            self._graph_cache[key] = g
        return g


def canonical_dir(v) -> np.ndarray:
    u = unit(np.asarray(v, float)[:2])
    if u[0] < -1e-9 or (abs(u[0]) <= 1e-9 and u[1] < 0):
        u = -u
    return u


_MAP_CACHE: list = []


def map_view(prior_map: dict | None) -> MapView:
    """Cached :class:`MapView` (identity of the prior_map dict is the key)."""
    for pm, mv in _MAP_CACHE:
        if pm is prior_map:
            return mv
    mv = MapView(prior_map)
    _MAP_CACHE.append((prior_map, mv))
    if len(_MAP_CACHE) > 16:
        _MAP_CACHE.pop(0)
    return mv


# ------------------------------------------------------------------ lane graph
@dataclass
class LaneGraph:
    nodes: np.ndarray                      # (N,2)
    edges: list                            # list of (i, j)
    lane_edges: set = field(default_factory=set)

    @staticmethod
    def build(mv: MapView, h_off: float) -> "LaneGraph":
        nodes: list = []
        edges: list = []
        nL = mv.lane_p0.shape[0]
        if nL == 0:
            return LaneGraph(np.zeros((0, 2)), [])
        u0 = mv.lane_dir(0)
        ends_a, ends_b = [], []
        lane_edges = set()
        for i in range(nL):
            a, b = mv.lane_p0[i].copy(), mv.lane_p1[i].copy()
            if (b - a) @ u0 < 0:
                a, b = b, a
            u = unit(b - a)
            ha, hb = a - u * h_off, b + u * h_off
            if mv.bounds is not None:
                xmin, xmax, ymin, ymax = mv.bounds
                ha = np.clip(ha, [xmin + 0.3, ymin + 0.3], [xmax - 0.3, ymax - 0.3])
                hb = np.clip(hb, [xmin + 0.3, ymin + 0.3], [xmax - 0.3, ymax - 0.3])
            ia = len(nodes); nodes.append(a)
            ib = len(nodes); nodes.append(b)
            iha = len(nodes); nodes.append(ha)
            ihb = len(nodes); nodes.append(hb)
            edges += [(ia, ib), (ia, iha), (ib, ihb)]
            lane_edges.add((ia, ib))
            ends_a.append(iha)
            ends_b.append(ihb)
        nvec = np.array([-u0[1], u0[0]])
        nodes_arr = np.array(nodes)
        for ends in (ends_a, ends_b):
            order = sorted(ends, key=lambda k: float(nodes_arr[k] @ nvec))
            for k0, k1 in zip(order[:-1], order[1:]):
                edges.append((k0, k1))
        return LaneGraph(nodes_arr, edges, lane_edges)

    def plan(self, start, goal, mv: MapView, half_width: float) -> np.ndarray | None:
        """Shortest path start->goal through the graph. Start/goal are joined
        to the graph by their projection onto the nearest *clear* edge and by
        direct clear segments to graph nodes."""
        s = np.asarray(start, float)[:2]
        g = np.asarray(goal, float)[:2]
        if self.nodes.shape[0] == 0:
            return None
        oc, orad = mv.ground_obstacles(half_width)
        nodes = [p for p in self.nodes]
        adj: dict[int, list] = {i: [] for i in range(len(nodes))}

        def add_edge(i, j):
            w = float(np.linalg.norm(nodes[i] - nodes[j]))
            adj[i].append((j, w))
            adj[j].append((i, w))

        for i, j in self.edges:
            add_edge(i, j)

        def attach(p) -> int:
            k = len(nodes)
            nodes.append(p)
            adj[k] = []
            # projection onto edges
            cands = []
            for (i, j) in self.edges:
                d, t = seg_point_dist(self.nodes[i], self.nodes[j], p)
                q = self.nodes[i] + t * (self.nodes[j] - self.nodes[i])
                cands.append((d, i, j, q))
            cands.sort(key=lambda c: c[0])
            n_att = 0
            for d, i, j, q in cands[:6]:
                if d < 1e-6 or segment_circles_clear(p, q, oc, orad) or n_att == 0 and d == cands[0][0]:
                    kq = len(nodes)
                    nodes.append(q)
                    adj[kq] = []
                    add_edge(k, kq)
                    add_edge(kq, i)
                    add_edge(kq, j)
                    n_att += 1
                    if n_att >= 2:
                        break
            for i in range(self.nodes.shape[0]):
                if float(np.linalg.norm(self.nodes[i] - p)) < 15.0 and segment_circles_clear(p, self.nodes[i], oc, orad):
                    add_edge(k, i)
            return k

        ks = attach(s)
        kg = attach(g)
        # Dijkstra
        dist = {ks: 0.0}
        prev: dict = {}
        pq = [(0.0, ks)]
        done = set()
        while pq:
            d, u = heapq.heappop(pq)
            if u in done:
                continue
            done.add(u)
            if u == kg:
                break
            for v, w in adj[u]:
                nd = d + w
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))
        if kg not in dist:
            return None
        path = [kg]
        while path[-1] != ks:
            path.append(prev[path[-1]])
        pts = np.array([nodes[k] for k in reversed(path)])
        return simplify_path(pts)


def simplify_path(pts: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Remove duplicate and collinear points."""
    out = [pts[0]]
    for p in pts[1:]:
        if np.linalg.norm(p - out[-1]) > eps:
            out.append(p)
    if len(out) < 3:
        return np.array(out)
    keep = [out[0]]
    for i in range(1, len(out) - 1):
        a, b, c = keep[-1], out[i], out[i + 1]
        cr = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if abs(cr) > 1e-6:
            keep.append(b)
    keep.append(out[-1])
    return np.array(keep)


def plan_ground_path(mv: MapView, start, goal, half_width: float, headland_offset: float = 2.5) -> np.ndarray:
    """(N,2) waypoints from start to goal for a ground robot.

    Straight line when the segment clears every (inflated) trunk/canopy
    obstacle; otherwise lane-graph route. Falls back to a straight line when
    no lanes are known (open field)."""
    s = np.asarray(start, float)[:2]
    g = np.asarray(goal, float)[:2]
    oc, orad = mv.ground_obstacles(half_width)
    if segment_circles_clear(s, g, oc, orad) or mv.lane_p0.shape[0] == 0:
        return np.array([s, g])
    p = mv.lane_graph(headland_offset).plan(s, g, mv, half_width)
    if p is None:
        return np.array([s, g])
    return p


# ------------------------------------------------------------------ path tracking
@dataclass
class TrackerParams:
    lookahead_min: float = 0.6
    lookahead_max: float = 3.0
    lookahead_gain: float = 1.0           # s  (L = L0 + k v)
    max_speed: float = 1.0
    max_yaw_rate: float = 1.0
    max_accel: float = 0.8                # used for the stopping profile
    min_turn_radius: float = 0.0          # >0 => Ackermann (no turning on the spot)
    rotate_in_place_angle: float = 1.0    # rad; skid-steer turns on the spot above this heading error
    stanley_k: float = 1.5
    mode: str = "pure_pursuit"            # pure_pursuit | stanley


class PathTracker:
    """Pure-pursuit / Stanley tracker over a 2-D polyline.

    ``step(x, y, yaw, v_des)`` -> (v, wz, info). Guarantees for Ackermann
    (``min_turn_radius > 0``): ``|wz| <= |v| / min_turn_radius`` and ``wz == 0``
    whenever ``v == 0``.  Progress along the path is monotone (projection
    search window moves forward only).
    """

    def __init__(self, path: np.ndarray, p: TrackerParams):
        self.path = np.asarray(path, float).reshape(-1, 2)
        if self.path.shape[0] == 1:
            self.path = np.vstack([self.path, self.path])
        self.p = p
        seg = np.diff(self.path, axis=0)
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.length = float(self.cum[-1])
        self.s = 0.0

    def point_at(self, s: float) -> np.ndarray:
        s = float(np.clip(s, 0.0, self.length))
        i = int(np.searchsorted(self.cum, s, side="right") - 1)
        i = min(max(i, 0), len(self.seg_len) - 1)
        L = self.seg_len[i]
        t = 0.0 if L < 1e-9 else (s - self.cum[i]) / L
        return self.path[i] + t * (self.path[i + 1] - self.path[i])

    def tangent_at(self, s: float) -> np.ndarray:
        i = int(np.searchsorted(self.cum, min(max(s, 0.0), self.length - 1e-9), side="right") - 1)
        i = min(max(i, 0), len(self.seg_len) - 1)
        return unit(self.path[i + 1] - self.path[i])

    def project(self, xy: np.ndarray, window: float = 3.0) -> tuple[float, float]:
        """Project onto the path near the current progress. Returns (s, signed cross-track)."""
        best_s, best_d, best_sign = self.s, float("inf"), 1.0
        for i in range(len(self.seg_len)):
            if self.cum[i + 1] < self.s - 0.2 or self.cum[i] > self.s + window:
                continue
            a, b = self.path[i], self.path[i + 1]
            d, t = seg_point_dist(a, b, xy)
            if d < best_d:
                best_d = d
                best_s = self.cum[i] + t * self.seg_len[i]
                tg = unit(b - a)
                r = xy - a
                best_sign = 1.0 if (tg[0] * r[1] - tg[1] * r[0]) >= 0 else -1.0
        self.s = max(self.s, best_s)
        return self.s, best_sign * best_d

    def step(self, x: float, y: float, yaw: float, v_des: float) -> tuple[float, float, dict]:
        p = self.p
        xy = np.array([x, y])
        s, cte = self.project(xy)
        goal = self.path[-1]
        dgoal = float(np.linalg.norm(goal - xy))
        remaining = max(self.length - s, 0.0)
        v_cap = min(v_des, p.max_speed, math.sqrt(2.0 * p.max_accel * max(min(remaining, dgoal), 0.0)) + 0.05)
        # slow down before corners: heading change over the next ~1.5 m
        t0, t1 = self.tangent_at(s), self.tangent_at(s + 1.5)
        turn = math.acos(float(np.clip(t0 @ t1, -1.0, 1.0)))
        v_cap = min(v_cap, max(0.25, p.max_speed * (1.0 - 0.75 * min(turn / (math.pi / 2), 1.0))))
        L = float(np.clip(p.lookahead_min + p.lookahead_gain * v_cap, p.lookahead_min, p.lookahead_max))
        carrot = self.point_at(s + L)
        dx, dy = carrot - xy
        c, si = math.cos(yaw), math.sin(yaw)
        bx, by = c * dx + si * dy, -si * dx + c * dy           # carrot in body frame
        dist_c = max(math.hypot(bx, by), 1e-6)
        alpha = math.atan2(by, bx)
        ack = p.min_turn_radius > 0
        kmax = 1.0 / p.min_turn_radius if ack else float("inf")
        info = {"s": s, "cte": cte, "remaining": remaining, "dgoal": dgoal, "alpha": alpha, "carrot": carrot}

        if p.mode == "stanley":
            # Stanley (Thrun et al. 2006) evaluated at a virtual front axle 0.5 m ahead
            fx, fy = x + 0.5 * c, y + 0.5 * si
            pf = self.point_at(s + 0.5)
            tg = self.tangent_at(s + 0.5)
            cte_f = float(tg[0] * (fy - pf[1]) - tg[1] * (fx - pf[0]))
            head_err = wrap(math.atan2(tg[1], tg[0]) - yaw)
            delta = head_err + math.atan2(-p.stanley_k * cte_f, max(v_cap, 0.3) + 0.5)
            kappa = math.tan(float(np.clip(delta, -1.0, 1.0))) / 1.0      # virtual wheelbase 1 m
            alpha_turn = head_err
        else:
            kappa = 2.0 * math.sin(alpha) / max(dist_c, p.lookahead_min * 0.5)
            alpha_turn = alpha

        if not ack:
            if abs(alpha_turn) > p.rotate_in_place_angle:
                w = math.copysign(min(p.max_yaw_rate, 1.5 * abs(alpha_turn)), alpha_turn)
                return 0.0, w, info
            v = v_cap
            if abs(kappa) > 1e-6:
                v = min(v, p.max_yaw_rate / abs(kappa))
            w = float(np.clip(v * kappa, -p.max_yaw_rate, p.max_yaw_rate))
            return v, w, info

        # ---- Ackermann: never turn on the spot, |kappa| <= 1/Rmin
        R = p.min_turn_radius
        if abs(alpha) > math.pi / 2:
            # target behind: full lock toward it unless it lies inside the turning circle
            side = 1.0 if by >= 0 else -1.0
            if math.hypot(bx, by - side * R) < R * 1.05:
                kappa = 0.0
            else:
                kappa = side * kmax
        kappa = float(np.clip(kappa, -kmax, kmax))
        v = max(v_cap, 0.15 if remaining > 0.05 else 0.0)
        if abs(kappa) > 1e-6:
            v = min(v, p.max_yaw_rate / abs(kappa))
        w = v * kappa
        if v <= 0.0:
            w = 0.0
        return v, w, info


# ------------------------------------------------------------------ drones
TRANSIT_PHASES = ("climb", "cruise", "descend")


@dataclass
class DroneLeg:
    target: np.ndarray        # (3,)
    phase: str                # direct | egress | climb | cruise | descend | approach
    tol: float = 0.15


def drone_safe_altitude(mv: MapView, margin: float = 1.0, floor: float = 3.0) -> float:
    return max(mv.canopy_top() + margin, floor) if mv.tree_xy.shape[0] else floor


def plan_drone_route(mv: MapView, start, goal, safe_alt: float, inflate: float = 0.6,
                     final_tol: float = 0.08) -> list[DroneLeg]:
    """3-D route for a drone.

    If the horizontal segment start->goal stays out of every canopy circle
    inflated by ``inflate`` (i.e. it runs inside one aisle or over open
    ground) the drone flies straight ('direct').  Otherwise:
    egress (horizontal, only if start is inside the canopy zone) -> climb to
    ``safe_alt`` -> cruise at ``safe_alt`` -> descend to the goal height at a
    point outside the canopy zone -> horizontal approach to the goal.
    Invariant: in phases climb/cruise/descend the commanded xy is outside the
    inflated canopy zone unless z_cmd >= safe_alt.
    """
    s = np.asarray(start, float).copy()
    g = np.asarray(goal, float).copy()
    zone_r = mv.tree_r + inflate
    if mv.tree_xy.shape[0] == 0 or segment_circles_clear(s[:2], g[:2], mv.tree_xy, zone_r) \
            or (s[2] >= safe_alt - 1e-6 and g[2] >= safe_alt - 1e-6) \
            or _aisle_move_clear(mv, s, g):
        return [DroneLeg(g, "direct", final_tol)]
    legs: list[DroneLeg] = []
    exy = s[:2]
    if mv.in_canopy_zone(s[:2], inflate) and s[2] < safe_alt:
        exy = _aisle_point(mv, s[:2])
        if exy is None:
            exy = mv.push_out(s[:2], inflate + 0.2)
        legs.append(DroneLeg(np.array([exy[0], exy[1], s[2]]), "egress", 0.12))
    cruise_z = max(safe_alt, s[2]) if s[2] < safe_alt + 3.0 else s[2]
    if s[2] < cruise_z - 1e-6:
        legs.append(DroneLeg(np.array([exy[0], exy[1], cruise_z]), "climb", 0.15))
    dxy = g[:2]
    if mv.in_canopy_zone(g[:2], inflate) and g[2] < safe_alt:
        dxy = _aisle_point(mv, g[:2])
        if dxy is None:
            dxy = mv.push_out(g[:2], inflate + 0.2)
    legs.append(DroneLeg(np.array([dxy[0], dxy[1], cruise_z]), "cruise", 0.15))
    if g[2] < cruise_z:
        legs.append(DroneLeg(np.array([dxy[0], dxy[1], g[2]]), "descend", 0.12))
    if np.linalg.norm(dxy - g[:2]) > 1e-3:
        legs.append(DroneLeg(g.copy(), "approach", final_tol))
    else:
        legs[-1].tol = final_tol
    return legs


def _aisle_point(mv: MapView, xy):
    """Closest point on the centreline of the aisle containing xy (the free corridor
    drones use below canopy height), or None if xy is not in an aisle. In dense
    orchards the inflated canopy circles cover the whole aisle, so push_out() could
    only escape to the headland or ended between trees in the row."""
    li, proj, _t, d = mv.nearest_lane(xy)
    if li < 0 or d > 0.5 * float(mv.lane_w[li]) + 0.3:
        return None
    return np.asarray(proj, float)[:2].copy()


def _aisle_move_clear(mv: MapView, s, g, min_clear: float = -0.6, max_len: float = 4.0) -> bool:
    """Short move inside one aisle that never gets closer to any canopy edge than
    the closer of its two endpoints (both already occupied by the drone, e.g. the
    viewpoints of a scan or a pick stand-off): fly it directly instead of the
    egress/climb/cruise/descend detour (which cost ~13 s per 0.45 m scan step in
    narrow v-trellis aisles where the whole aisle lies in the inflated zone).
    ``min_clear`` may be negative: the canopy circle is a crude envelope (V-trellis,
    walls) and pick stand-offs lie inside it; rigid contact is handled by goto's
    stall detection."""
    a, b = np.asarray(s, float)[:2], np.asarray(g, float)[:2]
    if np.linalg.norm(b - a) > max_len:
        return False
    c, r = mv.tree_xy, mv.tree_r
    ends = min(float(np.min(np.linalg.norm(c - a, axis=1) - r)), float(np.min(np.linalg.norm(c - b, axis=1) - r)))
    ab = b - a
    L2 = float(ab @ ab)
    t = np.clip((c - a) @ ab / L2, 0.0, 1.0) if L2 > 1e-12 else np.zeros(len(c))
    path = float(np.min(np.linalg.norm(a + t[:, None] * ab - c, axis=1) - r))
    return path >= min(ends, 10.0) - 0.05 and path >= min_clear


def drone_velocity(pos: np.ndarray, target: np.ndarray, speed: float, gain: float = 1.2,
                   vz_max: float = 1.5, phase: str = "") -> np.ndarray:
    """World-frame velocity setpoint toward target, saturated; vertical phases
    move only vertically (xy held by proportional correction)."""
    e = np.asarray(target, float) - np.asarray(pos, float)
    v = gain * e
    n = float(np.linalg.norm(v[:2]))
    if n > speed:
        v[:2] *= speed / n
    v[2] = float(np.clip(v[2], -vz_max, vz_max))
    if phase == "cruise":
        v[2] = float(np.clip(gain * e[2], -vz_max, vz_max))
    return v


# ------------------------------------------------------------------ lidar
def _mount(spec, frame_id: str):
    sf = getattr(spec, "sensor_frames", {}) or {}
    for key in (frame_id, frame_id.replace("_link", ""), frame_id + "_link"):
        if key in sf:
            xyz, rpy = sf[key]
            return np.asarray(xyz, float), np.asarray(rpy, float)
    return np.zeros(3), np.zeros(3)


def lidar_obstacle_ahead(msgs, spec, v: float, half_width: float, front: float,
                         base_dist: float = 0.35, time_gap: float = 1.0,
                         min_z: float = 0.15, max_z: float = 2.0) -> float:
    """Distance (m, from the front bumper) to the closest LiDAR return inside
    the forward corridor |y| < half_width + 0.1, x in (front, front + d_stop)
    where d_stop = base_dist + time_gap * |v|.  ``inf`` if clear.  Accepts any
    iterable of LaserScanMsg / PointCloudMsg (others ignored)."""
    from agsim.sensors.msgs import LaserScanMsg, PointCloudMsg
    from agsim.core.types import rpy_to_matrix
    d_stop = base_dist + time_gap * abs(v)
    best = float("inf")
    for m in msgs:
        if isinstance(m, LaserScanMsg):
            r = np.asarray(m.ranges, float)
            ang = m.angle_min + m.angle_increment * np.arange(r.size)
            ok = np.isfinite(r) & (r >= m.range_min) & (r <= m.range_max)
            if not ok.any():
                continue
            pts = np.stack([r[ok] * np.cos(ang[ok]), r[ok] * np.sin(ang[ok]), np.zeros(int(ok.sum()))], axis=1)
            xyz, rpy = _mount(spec, m.header.frame_id)
            pts = pts @ rpy_to_matrix(*rpy).T + xyz
            zok = np.ones(pts.shape[0], bool)
        elif isinstance(m, PointCloudMsg):
            pts = np.asarray(m.points, float).reshape(-1, 3)
            xyz, rpy = _mount(spec, m.header.frame_id)
            pts = pts @ rpy_to_matrix(*rpy).T + xyz
            zok = (pts[:, 2] > min_z) & (pts[:, 2] < max_z)
        else:
            continue
        sel = zok & (pts[:, 0] > front) & (pts[:, 0] < front + d_stop) & (np.abs(pts[:, 1]) < half_width + 0.1)
        if sel.any():
            best = min(best, float(pts[sel, 0].min() - front))
    return best


def pose_xyyaw(p: Pose) -> tuple[float, float, float]:
    return float(p.x), float(p.y), float(p.yaw)
