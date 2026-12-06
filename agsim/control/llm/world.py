"""Immutable per-decision snapshot of what a robot knows (``WorldView``).

The LLM brain decides in a worker thread while the simulation keeps
running, so query tools and the validator must never read live,
mutating objects. ``WorldView.from_observation`` copies the needed parts of
an ``Observation`` (own estimate, tasks, the *relevant* part of the fleet
belief, prior map, peers) in the main thread. Only estimated / shared
information is used (information hygiene: no ground truth, no ``env``).

Prior-map parsing is tolerant: trees / bins / charging may be an (N,>=2)
array, a list of dicts with ``id`` and ``pos|position|xyz|center|(x,y)``, a
dict id->pos, or objects with ``.id``/``.pos``. Bounds may be
``{xmin,xmax,ymin,ymax}``, ``{min:[x,y],max:[x,y]}``, a 4-tuple in the
``Environment.bounds()`` order ``(xmin, xmax, ymin, ymax)``, or a (2,2|3)
array ``[[xmin,ymin],[xmax,ymax]]``. Internally bounds are stored as
``(xmin, ymin, xmax, ymax)``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

STATUS_NAMES = {0: "candidate", 1: "confirmed", 2: "assigned", 3: "picked", 4: "failed", 5: "rejected"}
OPEN_STATUSES = (0, 1, 2, 4)       # not picked / not rejected


def _pos_of(d: Any):
    if isinstance(d, dict):
        for k in ("pos", "position", "xyz", "center", "xy"):
            if k in d and d[k] is not None:
                return np.asarray(d[k], dtype=float).ravel()
        if "x" in d and "y" in d:
            return np.array([d["x"], d["y"], d.get("z", 0.0)], dtype=float)
        return None
    for k in ("pos", "position", "xyz", "center"):
        v = getattr(d, k, None)
        if v is not None:
            return np.asarray(v, dtype=float).ravel()
    try:
        a = np.asarray(d, dtype=float).ravel()
        return a if a.size >= 2 else None
    except (TypeError, ValueError):
        return None


def parse_points(entries: Any) -> tuple[np.ndarray, np.ndarray]:
    """-> (ids int64 (N,), xyz float (N,3))."""
    if entries is None:
        return np.zeros(0, np.int64), np.zeros((0, 3))
    if isinstance(entries, np.ndarray) and entries.dtype != object:
        a = np.atleast_2d(entries.astype(float))
        if a.size == 0:
            return np.zeros(0, np.int64), np.zeros((0, 3))
        xyz = np.zeros((a.shape[0], 3))
        xyz[:, :min(3, a.shape[1])] = a[:, :3]
        return np.arange(a.shape[0], dtype=np.int64), xyz
    items = list(entries.items()) if isinstance(entries, dict) else list(enumerate(entries))
    ids, pts = [], []
    for i, e in items:
        p = _pos_of(e)
        if p is None or p.size < 2:
            continue
        eid = e.get("id", i) if isinstance(e, dict) else getattr(e, "id", i)
        try:
            ids.append(int(eid))
        except (TypeError, ValueError):
            ids.append(int(i) if isinstance(i, (int, np.integer)) else len(ids))
        q = np.zeros(3)
        q[:min(3, p.size)] = p[:3]
        pts.append(q)
    if not pts:
        return np.zeros(0, np.int64), np.zeros((0, 3))
    return np.asarray(ids, np.int64), np.asarray(pts)


def parse_bounds(b: Any) -> tuple[float, float, float, float] | None:
    """-> (xmin, ymin, xmax, ymax) or None."""
    if b is None:
        return None
    try:
        if isinstance(b, dict):
            if "xmin" in b:
                return float(b["xmin"]), float(b["ymin"]), float(b["xmax"]), float(b["ymax"])
            if "min" in b and "max" in b:
                lo, hi = np.asarray(b["min"], float), np.asarray(b["max"], float)
                return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])
            return None
        a = np.asarray(b, dtype=float)
        if a.shape == (4,):          # Environment.bounds(): (xmin, xmax, ymin, ymax)
            return float(a[0]), float(a[2]), float(a[1]), float(a[3])
        if a.ndim == 2 and a.shape[0] == 2 and a.shape[1] >= 2:
            return float(a[0, 0]), float(a[0, 1]), float(a[1, 0]), float(a[1, 1])
    except (TypeError, ValueError, KeyError, IndexError):
        return None
    return None


def task_to_dict(t: Any) -> dict:
    tgt = np.asarray(getattr(t, "target", np.zeros(3)), dtype=float).ravel()
    return {"id": int(t.id), "kind": str(t.kind), "tree_id": int(getattr(t, "tree_id", -1)),
            "side": int(getattr(t, "side", 0)),
            "target": [round(float(v), 2) for v in (list(tgt) + [0, 0, 0])[:3]],
            "fruit_ids": [int(f) for f in (getattr(t, "fruit_ids", None) or [])],
            "priority": float(getattr(t, "priority", 1.0)),
            "status": str(getattr(t, "status", "open"))}


@dataclass
class WorldView:
    t: float
    robot_id: str
    kind: str
    capabilities: tuple
    pose: np.ndarray                      # x, y, z, yaw (estimated)
    battery: float
    payload: int
    capacity: int
    max_speed: float = 1.0
    tasks: list[dict] = field(default_factory=list)
    b_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    b_pos: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    b_status: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int8))
    b_ripeness: np.ndarray = field(default_factory=lambda: np.zeros(0))
    b_tree: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    belief_m: int = 0
    trees: tuple = (np.zeros(0, np.int64), np.zeros((0, 3)))
    bins: tuple = (np.zeros(0, np.int64), np.zeros((0, 3)))
    stations: tuple = (np.zeros(0, np.int64), np.zeros((0, 3)))
    bounds: tuple | None = None
    peers: list[dict] = field(default_factory=list)
    instruction: str = ""

    @classmethod
    def from_observation(cls, obs, belief_radius: float | None = None) -> "WorldView":
        spec = obs.spec
        p = obs.pose_est
        pose = np.array([p.x, p.y, p.z, p.yaw], dtype=float)
        bel = obs.belief
        kw: dict = {}
        if bel is not None and getattr(bel, "est_pos", None) is not None and len(bel.est_pos):
            m = int(bel.est_pos.shape[0])
            status = np.asarray(bel.status[:m])
            mask = np.isin(status, OPEN_STATUSES)
            pos = np.asarray(bel.est_pos[:m])
            if belief_radius is not None:
                mask &= np.hypot(pos[:, 0] - pose[0], pos[:, 1] - pose[1]) <= belief_radius
            idx = np.nonzero(mask)[0]
            kw = dict(b_ids=idx.astype(np.int64), b_pos=pos[idx].copy(), b_status=status[idx].copy(),
                      b_ripeness=np.asarray(bel.ripeness[:m])[idx].copy(),
                      b_tree=np.asarray(bel.tree_id[:m])[idx].astype(np.int64), belief_m=m)
        pm = obs.prior_map or {}
        peers = []
        for pid, pd in (obs.peers or {}).items():
            pp = pd.get("pose")
            xy = (float(pp.x), float(pp.y)) if pp is not None else (float("nan"), float("nan"))
            peers.append({"id": str(pid), "kind": pd.get("kind", "?"), "status": str(pd.get("status", ""))[:60],
                          "xy": [round(xy[0], 2), round(xy[1], 2)]})
        return cls(t=float(obs.t), robot_id=str(obs.robot_id), kind=str(spec.kind if spec else "?"),
                   capabilities=tuple(sorted(spec.capabilities)) if spec else (), pose=pose,
                   battery=float(obs.battery), payload=int(obs.payload),
                   capacity=int(obs.payload_capacity), max_speed=float(spec.max_speed if spec else 1.0),
                   tasks=[task_to_dict(t) for t in (obs.tasks or [])],
                   trees=parse_points(pm.get("trees")), bins=parse_points(pm.get("bins")),
                   stations=parse_points(pm.get("charging")), bounds=parse_bounds(pm.get("bounds")),
                   peers=peers, instruction=str(obs.instruction or ""), **kw)

    # ------------------------------------------------------------ queries
    def fruit_status(self, belief_id: int) -> str | None:
        """Status name of an *open* belief entry; 'closed' if it exists but is
        picked/rejected; None if the id is unknown."""
        hit = np.nonzero(self.b_ids == int(belief_id))[0]
        if hit.size:
            return STATUS_NAMES.get(int(self.b_status[hit[0]]), "?")
        if 0 <= int(belief_id) < self.belief_m:
            return "closed"
        return None

    def query_belief(self, tree_id: int | None = None, radius: float | None = None,
                     max_results: int = 10) -> dict:
        if self.b_ids.size == 0:
            return {"count": 0, "fruits": []}
        d = np.hypot(self.b_pos[:, 0] - self.pose[0], self.b_pos[:, 1] - self.pose[1])
        mask = np.ones(self.b_ids.size, bool)
        if tree_id is not None:
            mask &= self.b_tree == int(tree_id)
        if radius is not None:
            mask &= d <= float(radius)
        idx = np.nonzero(mask)[0]
        idx = idx[np.argsort(d[idx], kind="stable")]
        out = []
        for i in idx[:max(1, int(max_results))]:
            out.append({"id": int(self.b_ids[i]), "pos": [round(float(v), 2) for v in self.b_pos[i]],
                        "status": STATUS_NAMES.get(int(self.b_status[i]), "?"),
                        "ripeness": round(float(self.b_ripeness[i]), 2), "tree_id": int(self.b_tree[i]),
                        "dist": round(float(d[i]), 2)})
        return {"count": int(idx.size), "fruits": out}

    def has_tree(self, tree_id: int) -> bool:
        ids = self.trees[0]
        return ids.size == 0 or bool(np.any(ids == int(tree_id)))   # unknown map => don't block

    def has_id(self, which: str, i: int) -> bool:
        ids = getattr(self, which)[0]
        return ids.size == 0 or bool(np.any(ids == int(i)))
