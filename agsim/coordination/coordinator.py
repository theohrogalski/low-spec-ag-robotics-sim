"""Fleet coordinators: task generation, capability matching, allocation, replanning.
OWNER: runtime.

``market`` (central, ``MarketCoordinator``)
    A base station (``comm.base_pos``, default: centroid of the bins, else the
    centre of the min-x headland) runs the allocator over all robots it can
    currently reach through the ``CommModel``. Unreachable robots keep their
    queue but get no new tasks.
``decentralized`` (``DecentralizedCoordinator``)
    No base station: tasks are allocated by the ``auction`` (CBBA-lite)
    allocator over the robot-to-robot comm graph; with a disconnected graph
    two components may claim the same task (``meta['claimants']``), which is
    counted in ``stats['duplicate_claims']`` and resolved once they reconnect.

Task kinds generated (``agsim.core.types.Task``; brains execute ``tasks[0]``):

=================== ==========================================================
``scout_tree``      ``tree_id``, ``side`` (+1/-1: side of the row along the
                    left normal n of the row direction), ``target`` = viewing
                    point in the inter-row lane (x, y, z = 0.6*tree height).
                    One per tree side, created at reset. Done on brain
                    ``task_done``.
``harvest_tree_side`` ``tree_id``, ``side``, ``fruit_ids`` = **belief ids**
                    (indices into the FruitBelief, not ground-truth ids),
                    ``target`` = mean fruit estimate, ``meta['band']`` =
                    'high'|'low' (split at ``height_split`` m),
                    ``meta['approach']`` = (x,y) lane point. Done on
                    ``task_done`` or when every listed fruit is PICKED/REJECTED.
``harvest_fruit``   same with exactly one belief id (``harvest_granularity: fruit``).
``unload``          for one robot (``meta['robot']``); ``target`` = nearest bin,
                    ``meta['bin_id']``. Created when payload >= unload_frac *
                    capacity or on ``need_unload``. Done when payload returns to 0.
``recharge``        for one robot; ``target`` = nearest charging station (or
                    spawn/home), ``meta['station_id']``. Created when battery
                    < recharge_soc or on ``low_battery``. Done when battery >=
                    recharge_done_soc.
``transport``       for robots with 'transport' but not 'harvest' capability
                    (bin carts): drive to ``meta['for']`` harvester (target =
                    its estimated position) when its payload >= transport_frac.
=================== ==========================================================

Capability matching (cost = seconds; ``inf`` = infeasible):
  travel time (lane-aware: ground robots must go round the row ends unless
  target is in the same lane; drones fly straight 3-D) / max_speed,
  + harvest height preference: drones (capability 'fly') pay
  ``height_weight * max(0, height_split - z)``, ground arms pay
  ``height_weight * max(0, z - height_split)`` and cannot take targets above
  their ``max_pick_z`` (robot_status key, default by kind: drone 6.0,
  tank 2.0, small_4w 2.2, large_4w 3.2),
  + ``scout_harvester_penalty`` when a harvest-capable robot scouts,
  - ``priority_weight * (priority - 1)``,
  robots listed in ``task.meta['excluded']`` (failed before) are infeasible.

Replanning: every ``update`` call fills free queue slots (``queue_len``);
every ``replan_period`` s all *non-head* queued tasks are released and the
whole open set is re-allocated. Head tasks time out after ``task_timeout`` s.
Failed harvest fruit are retried by a different robot up to ``max_attempts``.
"""
from __future__ import annotations

import itertools

import numpy as np

from agsim.core.registry import build, register
from agsim.core.types import Task
from agsim.coordination.base import BeliefStatus, Coordinator
from agsim.coordination.comm import CommModel

_FINAL = ("done", "failed")
_DEFAULT_MAX_PICK_Z = {"drone": 6.0, "tank": 2.0, "small_4w": 2.2, "large_4w": 3.2}


def _xy(p) -> np.ndarray:
    if hasattr(p, "x"):
        return np.array([p.x, p.y])
    return np.asarray(p, float)[:2]


def _xyz(p) -> np.ndarray:
    if hasattr(p, "x"):
        return np.array([p.x, p.y, p.z])
    a = np.asarray(p, float)
    return a[:3] if a.size >= 3 else np.array([a[0], a[1], 0.0])


@register("coordinator", "market")
class MarketCoordinator(Coordinator):
    """Central market-based coordinator. See module docstring."""

    decentralized = False

    def __init__(self, cfg: dict | None = None):
        super().__init__(dict(cfg or {}))
        c = self.cfg
        self.replan_period = float(c.get("replan_period", 2.0))
        self.queue_len = int(c.get("queue_len", 2))
        self.height_split = float(c.get("height_split", 2.0))
        self.height_weight = float(c.get("height_weight", 10.0))
        self.granularity = str(c.get("harvest_granularity", "tree_side"))
        self.scout_enabled = bool(c.get("scout", True))
        self.scout_offset = c.get("scout_offset")
        self.scout_harvester_penalty = float(c.get("scout_harvester_penalty", 60.0))
        self.priority_weight = float(c.get("priority_weight", 5.0))
        self.unload_frac = float(c.get("unload_frac", 0.9))
        self.transport_frac = float(c.get("transport_frac", 0.6))
        self.recharge_soc = float(c.get("recharge_soc", 0.2))
        self.recharge_done_soc = float(c.get("recharge_done_soc", 0.95))
        self.task_timeout = float(c.get("task_timeout", 180.0))
        self.max_attempts = int(c.get("max_attempts", 2))
        self.candidate_k = int(c.get("candidate_k", 40))
        self.seed = int(c.get("seed", 0))
        self.comm = CommModel(c.get("comm"), np.random.default_rng([self.seed, 7]))
        alloc = c.get("allocator", "auction" if self.decentralized else "hungarian")
        self.set_allocator(alloc)
        self.tasks: dict[int, Task] = {}
        self.queues: dict[str, list[int]] = {}
        self.events: list[dict] = []
        self.stats: dict = {}
        self._ids = itertools.count()

    # ------------------------------------------------------------ setup
    def set_allocator(self, alloc) -> None:
        """Accept an Allocator instance, a registry name or a cfg dict."""
        if isinstance(alloc, (str, dict)):
            acfg = {"type": alloc} if isinstance(alloc, str) else dict(alloc)
            if acfg["type"] == "auction":
                acfg.setdefault("comm", dict(self.cfg.get("comm") or {}))
                acfg.setdefault("seed", self.seed)
                if self.decentralized:
                    acfg.setdefault("resolve_conflicts", False)
            alloc = build("allocator", acfg)
        self.allocator = alloc
        self.allocator_name = getattr(alloc, "_registry_name", type(alloc).__name__)

    def reset(self, prior_map: dict, robots: list[dict]) -> None:
        self.prior_map = prior_map
        self.robots = {r["id"]: dict(r) for r in robots}
        self.tasks.clear()
        self.queues = {r["id"]: [] for r in robots}
        self.events = []
        self._ids = itertools.count()
        self.comm.reset()
        self.stats = {"created": {}, "done": {}, "failed": {}, "duplicate_claims": 0,
                      "allocations": 0, "alloc_time_s": 0.0}
        self._covered: set[int] = set()
        self._excluded: dict[int, set] = {}
        self._open_key: dict[tuple, int] = {}
        self._next_replan = 0.0
        self._belief = None
        self._geometry(prior_map)
        self.trees = {int(t["id"]): t for t in prior_map.get("trees", [])}
        bins = prior_map.get("bins") or []
        if "base_pos" in (self.cfg.get("comm") or {}):
            self.base_pos = np.asarray(self.cfg["comm"]["base_pos"], float)
        elif bins:
            self.base_pos = np.mean([_xyz(b["pos"]) for b in bins], axis=0)
        else:
            self.base_pos = np.array([*self._origin_headland(), 0.0])
        if self.scout_enabled:
            for tr in prior_map.get("trees", []):
                for side in (1, -1):
                    tgt = self._side_point(tr, side)
                    if tgt is None:
                        continue
                    h = float(tr.get("height", 3.0))
                    self._new_task("scout_tree", np.array([tgt[0], tgt[1], 0.6 * h]),
                                   tree_id=int(tr["id"]), side=side, priority=1.0)

    def _geometry(self, pm: dict) -> None:
        lanes = pm.get("lanes") or []
        if lanes:
            p0 = np.asarray(lanes[0]["p0"], float)[:2]
            p1 = np.asarray(lanes[0]["p1"], float)[:2]
            u = p1 - p0
            u = u / (np.linalg.norm(u) or 1.0)
        else:
            u = np.array([1.0, 0.0])
        self.u = u
        self.n = np.array([-u[1], u[0]])
        trees = pm.get("trees") or []
        if trees:
            xy = np.array([_xy(t["pos"]) for t in trees])
            ls = np.unique(np.round(xy @ self.n, 2))
            gaps = np.diff(ls)
            gaps = gaps[gaps > 0.5]
            self.row_spacing = float(np.median(gaps)) if gaps.size else 4.0
            s = xy @ u
            self.s_min, self.s_max = float(s.min()), float(s.max())
            self.l_min, self.l_max = float(ls.min()), float(ls.max())
        else:
            self.row_spacing = 4.0
            self.s_min = self.s_max = self.l_min = self.l_max = 0.0
        if lanes:
            ss = [float(np.asarray(L[k], float)[:2] @ u) for L in lanes for k in ("p0", "p1")]
            self.s_min, self.s_max = min(ss + [self.s_min]), max(ss + [self.s_max])
        self.bounds = pm.get("bounds")

    def _origin_headland(self) -> np.ndarray:
        l_mid = 0.5 * (self.l_min + self.l_max)
        return self.u * (self.s_min - 2.0) + self.n * l_mid

    def _side_point(self, tree: dict, side: int):
        off = self.scout_offset
        if off is None:
            off = 0.5 * self.row_spacing
        p = _xy(tree["pos"]) + side * float(off) * self.n
        b = self.bounds
        if b is not None and not (b[0] <= p[0] <= b[1] and b[2] <= p[1] <= b[3]):
            return None
        return p

    # ------------------------------------------------------------ tasks
    def _new_task(self, kind, target, **kw) -> Task:
        tid = next(self._ids)
        meta = kw.pop("meta", {})
        t = Task(id=tid, kind=kind, target=np.asarray(target, float), meta=meta, **kw)
        self.tasks[tid] = t
        self.stats["created"][kind] = self.stats["created"].get(kind, 0) + 1
        return t

    def _finish(self, task: Task, status: str, t: float, belief=None, reason: str = "") -> None:
        if task.status in _FINAL:
            return
        task.status = status
        self.stats[status][task.kind] = self.stats[status].get(task.kind, 0) + 1
        for q in self.queues.values():
            if task.id in q:
                q.remove(task.id)
        self.events.append({"t": t, "type": f"task_{status}", "task_id": task.id,
                            "kind": task.kind, "robot_id": task.assigned_to, "reason": reason})
        key = task.meta.get("key")
        if key is not None and self._open_key.get(key) == task.id:
            del self._open_key[key]
        belief = belief if belief is not None else self._belief
        if task.kind.startswith("harvest") and belief is not None:
            ids = [i for i in task.fruit_ids if i < belief.m]
            for i in ids:
                self._covered.discard(i)
                st = belief.status[i]
                if st in (BeliefStatus.PICKED, BeliefStatus.REJECTED, BeliefStatus.CANDIDATE):
                    continue
                if status == "done" and st == BeliefStatus.CONFIRMED:
                    continue
                # fruit left unresolved by this task = one more attempt by this robot
                if task.assigned_to:
                    self._excluded.setdefault(i, set()).add(task.assigned_to)
                if st != BeliefStatus.FAILED:     # brain's pick_failed already counted it
                    belief.attempts[i] += 1
                belief.status[i] = (BeliefStatus.CONFIRMED if belief.attempts[i] < self.max_attempts
                                    else BeliefStatus.FAILED)
        elif task.kind == "scout_tree" and status == "failed":
            n = task.meta.get("tries", 0) + 1
            if n < self.max_attempts:
                ex = set(task.meta.get("excluded", ())) | ({task.assigned_to} if task.assigned_to else set())
                self._new_task("scout_tree", task.target, tree_id=task.tree_id, side=task.side,
                               meta={"tries": n, "excluded": ex})

    def _release(self, task: Task, belief=None) -> None:
        """Put an assigned (not started) task back to the open pool."""
        belief = belief if belief is not None else self._belief
        for q in self.queues.values():
            if task.id in q:
                q.remove(task.id)
        task.status = "open"
        task.assigned_to = None
        task.meta.pop("claimants", None)
        if task.kind.startswith("harvest") and belief is not None:
            ids = [i for i in task.fruit_ids if i < belief.m and belief.status[i] == BeliefStatus.ASSIGNED]
            if ids:
                belief.status[ids] = BeliefStatus.CONFIRMED
        if task.meta.get("robot"):  # robot-specific tasks are dropped instead
            self._finish(task, "failed", -1.0, belief, "released")

    def _harvest_key(self, belief, i: int):
        tree = int(belief.tree_id[i])
        p = belief.est_pos[i]
        if tree in self.trees:
            side = 1 if float((p[:2] - _xy(self.trees[tree]["pos"])) @ self.n) >= 0 else -1
        else:
            side = 1
        band = "high" if p[2] > self.height_split else "low"
        return tree, side, band

    def _generate_harvest(self, belief) -> None:
        m = belief.m
        if m == 0:
            return
        st = belief.status
        cand = np.nonzero(st == BeliefStatus.CONFIRMED)[0]
        for i in cand:
            i = int(i)
            if i in self._covered:
                continue
            excl = self._excluded.get(i, set())
            if self.granularity == "fruit":
                t = self._new_task("harvest_fruit", belief.est_pos[i].copy(),
                                   tree_id=int(belief.tree_id[i]), fruit_ids=[i],
                                   meta={"band": "high" if belief.est_pos[i][2] > self.height_split else "low",
                                         "excluded": set(excl)})
                t.side = self._harvest_key(belief, i)[1]
            else:
                tree, side, band = self._harvest_key(belief, i)
                key = (tree, side, band, frozenset(excl))
                tid = self._open_key.get(key)
                if tid is None or self.tasks[tid].status != "open":
                    ap = self._side_point(self.trees[tree], side) if tree in self.trees else None
                    t = self._new_task("harvest_tree_side", belief.est_pos[i].copy(), tree_id=tree,
                                       side=side, fruit_ids=[],
                                       meta={"band": band, "key": key, "excluded": set(excl),
                                             "approach": None if ap is None else ap.tolist()})
                    self._open_key[key] = t.id
                else:
                    t = self.tasks[tid]
                t.fruit_ids.append(i)
                t.target = belief.est_pos[t.fruit_ids].mean(axis=0)
            self._covered.add(i)

    def _nearest(self, items, p, key="pos"):
        if not items:
            return None
        d = [np.linalg.norm(_xy(it[key]) - p[:2]) for it in items]
        return items[int(np.argmin(d))]

    def _robot_task(self, kind, rid, target, t, **meta) -> Task:
        task = self._new_task(kind, target, meta=dict(meta, robot=rid), priority=10.0)
        # preempt: robot-specific tasks go to the head of the queue
        q = self.queues[rid]
        for tid in list(q):
            old = self.tasks[tid]
            if old.kind not in ("unload", "recharge"):
                self._release(old)
        q.insert(0, task.id)
        task.status = "active"
        task.assigned_to = rid
        task.meta["t_assigned"] = t
        self.events.append({"t": t, "type": "task_assigned", "task_id": task.id,
                            "kind": kind, "robot_id": rid})
        return task

    def _has_kind(self, rid, kind) -> bool:
        return any(self.tasks[tid].kind == kind for tid in self.queues[rid])

    # ------------------------------------------------------------ cost
    def _lane_dist(self, a_xy, b_xy) -> float:
        sa, la = float(a_xy @ self.u), float(a_xy @ self.n)
        sb, lb = float(b_xy @ self.u), float(b_xy @ self.n)
        dl = abs(la - lb)
        inside = (self.s_min < sa < self.s_max) or (self.s_min < sb < self.s_max)
        if dl < 0.5 * self.row_spacing or not inside:
            return abs(sa - sb) + dl
        return min(abs(sa - h) + abs(sb - h) for h in (self.s_min - 1.0, self.s_max + 1.0)) + dl

    def cost(self, robot: dict, task: Task) -> float:
        caps = robot.get("capabilities", frozenset())
        excl = task.meta.get("excluded")
        if excl and robot["id"] in excl:
            return np.inf
        own = task.meta.get("robot")
        if own is not None:
            return 0.0 if own == robot["id"] else np.inf
        if robot.get("battery", 1.0) < self.recharge_soc:
            return np.inf
        fly = "fly" in caps
        pen = 0.0
        k = task.kind
        if k == "scout_tree":
            if "scout" not in caps:
                if "harvest" not in caps:
                    return np.inf
                pen += self.scout_harvester_penalty
            elif "harvest" in caps:
                pen += 0.5 * self.scout_harvester_penalty
        elif k.startswith("harvest"):
            if "harvest" not in caps:
                return np.inf
            z = float(task.target[2])
            if fly:
                pen += self.height_weight * max(0.0, self.height_split - z)
            else:
                if z > robot.get("max_pick_z", 2.2):
                    return np.inf
                pen += self.height_weight * max(0.0, z - self.height_split)
        elif k == "transport":
            if "transport" not in caps or "harvest" in caps:
                return np.inf
        p = robot["end_pos"]
        tgt = task.target
        if fly:
            d = float(np.linalg.norm(_xyz(tgt) - p))
        else:
            ap = task.meta.get("approach")
            txy = np.asarray(ap, float) if ap is not None else _xy(tgt)
            d = self._lane_dist(p[:2], txy)
        v = max(float(robot.get("max_speed", 1.0)), 0.1)
        return d / v + pen - self.priority_weight * (task.priority - 1.0)

    # ------------------------------------------------------------ update
    def update(self, t, belief, robot_status, events):
        self._belief = belief
        # 1. brain events
        for ev in events:
            kind = ev.get("kind") if isinstance(ev, dict) else getattr(ev, "kind", None)
            if kind is None:
                continue
            tid = ev.get("task_id", -1) if isinstance(ev, dict) else ev.task_id
            rid = ev.get("robot_id") if isinstance(ev, dict) else ev.robot_id
            task = self.tasks.get(tid) if tid is not None and tid >= 0 else None
            if kind == "task_done" and task is not None:
                self._finish(task, "done", t, belief)
            elif kind == "task_failed" and task is not None:
                data = ev.get("data", {}) if isinstance(ev, dict) else ev.data
                self._finish(task, "failed", t, belief, str((data or {}).get("reason", "")))
            elif kind == "need_unload" and rid in self.queues and not self._has_kind(rid, "unload"):
                self._make_unload(rid, robot_status.get(rid), t)
            elif kind == "low_battery" and rid in self.queues and not self._has_kind(rid, "recharge"):
                self._make_recharge(rid, robot_status.get(rid), t)

        # 2. maintenance of in-flight tasks
        for rid, q in self.queues.items():
            rs = robot_status.get(rid, {})
            for tid in list(q):
                task = self.tasks[tid]
                if task.kind.startswith("harvest") and belief is not None:
                    ids = [i for i in task.fruit_ids if i < belief.m]
                    if ids and np.all(np.isin(belief.status[ids],
                                              (BeliefStatus.PICKED, BeliefStatus.REJECTED))):
                        self._finish(task, "done", t, belief, "all_fruit_resolved")
                        continue
                if task.kind == "unload" and rs.get("payload", 1) == 0 \
                        and t - task.meta.get("t_assigned", t) > 0.5:
                    self._finish(task, "done", t, belief)
                    continue
                if task.kind == "recharge" and rs.get("battery", 0.0) >= self.recharge_done_soc:
                    self._finish(task, "done", t, belief)
                    continue
                if q and q[0] == tid and t - task.meta.get("t_assigned", t) > self.task_timeout:
                    self._finish(task, "failed", t, belief, "timeout")
        for tid in [k for k, v in self.tasks.items() if v.status in _FINAL]:
            del self.tasks[tid]

        # 3. robot-specific tasks
        for rid, rs in robot_status.items():
            if rid not in self.queues:
                continue
            cap = rs.get("payload_capacity", 0) or 0
            if cap > 0 and rs.get("payload", 0) >= self.unload_frac * cap \
                    and not self._has_kind(rid, "unload"):
                self._make_unload(rid, rs, t)
            if rs.get("battery", 1.0) < self.recharge_soc and not self._has_kind(rid, "recharge"):
                self._make_recharge(rid, rs, t)
        self._make_transport(robot_status, t)

        # 4. harvest tasks from belief
        if belief is not None:
            self._generate_harvest(belief)

        # 5. allocation (fill free slots; full reshuffle every replan_period)
        reshuffle = t + 1e-9 >= self._next_replan
        if reshuffle:
            self._next_replan = t + self.replan_period
        self._allocate(t, belief, robot_status, reshuffle)
        return {rid: [self.tasks[i] for i in q] for rid, q in self.queues.items()}

    def _make_unload(self, rid, rs, t):
        if rs is None:
            return
        p = _xyz(rs["pose"])
        b = self._nearest(self.prior_map.get("bins") or [], p)
        tgt = _xyz(b["pos"]) if b else np.array([*self._origin_headland(), 0.0])
        self._robot_task("unload", rid, tgt, t, bin_id=None if b is None else b.get("id"))

    def _make_recharge(self, rid, rs, t):
        if rs is None:
            return
        p = _xyz(rs["pose"])
        st = self._nearest(self.prior_map.get("charging") or [], p)
        tgt = _xyz(st["pos"]) if st else np.asarray(rs.get("home", [*self._origin_headland(), 0]), float)
        self._robot_task("recharge", rid, tgt, t, station_id=None if st is None else st.get("id"))

    def _make_transport(self, robot_status, t):
        carts = [rid for rid, r in self.robots.items()
                 if "transport" in r.get("capabilities", ()) and "harvest" not in r.get("capabilities", ())]
        if not carts:
            return
        pending = {tk.meta.get("for") for tk in self.tasks.values() if tk.kind == "transport"}
        for rid, rs in robot_status.items():
            r = self.robots.get(rid, {})
            cap = rs.get("payload_capacity", 0) or 0
            if "harvest" not in r.get("capabilities", ()) or "fly" in r.get("capabilities", ()):
                continue
            if cap > 0 and rs.get("payload", 0) >= self.transport_frac * cap and rid not in pending:
                self._new_task("transport", _xyz(rs["pose"]), meta={"for": rid}, priority=2.0)

    def _reachable(self, rs) -> bool:
        if self.decentralized:
            return True
        return self.comm.in_range(self.base_pos, _xyz(rs["pose"])) and (
            self.comm.drop_prob <= 0 or self.comm.rng.random() >= self.comm.drop_prob)

    def _allocate(self, t, belief, robot_status, reshuffle):
        reach = {rid: self._reachable(rs) for rid, rs in robot_status.items() if rid in self.queues}
        if reshuffle:
            for rid, q in self.queues.items():
                if not reach.get(rid, False):
                    continue
                for tid in q[1:]:
                    task = self.tasks[tid]
                    if not task.meta.get("robot"):
                        self._release(task, belief)
        robots = []
        for rid, q in self.queues.items():
            rs = robot_status.get(rid)
            slots = self.queue_len - len(q)
            if rs is None or slots <= 0 or not reach.get(rid, False):
                continue
            info = self.robots.get(rid, {})
            pos = _xyz(rs["pose"])
            end = _xyz(self.tasks[q[-1]].target) if q else pos
            robots.append({"id": rid, "slots": slots, "pos": pos, "end_pos": end,
                           "capabilities": rs.get("capabilities", info.get("capabilities", frozenset())),
                           "kind": rs.get("kind", info.get("kind")),
                           "battery": rs.get("battery", 1.0),
                           "max_speed": rs.get("max_speed", info.get("max_speed", 1.0)),
                           "max_pick_z": rs.get("max_pick_z", info.get(
                               "max_pick_z", _DEFAULT_MAX_PICK_Z.get(rs.get("kind"), 2.2)))})
        open_tasks = [tk for tk in self.tasks.values() if tk.status == "open"]
        if not robots or not open_tasks:
            return
        # candidate pruning: each robot's K cheapest feasible tasks
        if len(open_tasks) > self.candidate_k:
            keep = set()
            for r in robots:
                cs = np.array([self.cost(r, tk) for tk in open_tasks])
                fin = np.nonzero(np.isfinite(cs))[0]
                for j in fin[np.argsort(cs[fin], kind="stable")[: self.candidate_k]]:
                    keep.add(int(j))
            open_tasks = [open_tasks[j] for j in sorted(keep)]
            if not open_tasks:
                return
        import time as _time
        w0 = _time.perf_counter()
        result = self.allocator.assign(robots, open_tasks, self.cost)
        self.stats["alloc_time_s"] += _time.perf_counter() - w0
        self.stats["allocations"] += 1
        for rid, tasks in result.items():
            for task in tasks:
                claim = task.status != "open"
                if claim:  # duplicate claim (disconnected auction)
                    task.meta.setdefault("claimants", [task.assigned_to]).append(rid)
                    self.stats["duplicate_claims"] += 1
                else:
                    task.status = "assigned"
                    task.assigned_to = rid
                    task.meta["t_assigned"] = t
                self.queues[rid].append(task.id)
                if task.kind.startswith("harvest") and belief is not None:
                    ids = [i for i in task.fruit_ids if i < belief.m
                           and belief.status[i] == BeliefStatus.CONFIRMED]
                    if ids:
                        belief.status[ids] = BeliefStatus.ASSIGNED
                self.events.append({"t": t, "type": "task_assigned", "task_id": task.id,
                                    "kind": task.kind, "robot_id": rid})
        for rid, q in self.queues.items():
            if q:
                head = self.tasks[q[0]]
                if head.status == "assigned":
                    head.status = "active"
                    head.meta["t_assigned"] = t

    # ------------------------------------------------------------ views
    def drain_events(self) -> list[dict]:
        ev, self.events = self.events, []
        return ev

    def task_list(self) -> list[dict]:
        """Non-final tasks for the GUI snapshot."""
        return [{"id": tk.id, "kind": tk.kind, "assigned_to": tk.assigned_to,
                 "status": tk.status, "target": tk.target}
                for tk in self.tasks.values() if tk.status not in _FINAL]

    def queue_of(self, rid: str) -> list[Task]:
        return [self.tasks[i] for i in self.queues.get(rid, [])]


@register("coordinator", "decentralized")
class DecentralizedCoordinator(MarketCoordinator):
    """CBBA-lite auction over the inter-robot comm graph (no base station)."""

    decentralized = True

    def _allocate(self, t, belief, robot_status, reshuffle):
        # drop duplicate claims once the claimants can talk to each other again
        for task in list(self.tasks.values()):
            cl = task.meta.get("claimants")
            if not cl or task.status in _FINAL:
                continue
            ps = [robot_status[r]["pose"] for r in cl if r in robot_status]
            if len(ps) == len(cl) and all(self.comm.in_range(_xyz(ps[0]), _xyz(p)) for p in ps[1:]):
                keep = cl[0]
                for r in cl[1:]:
                    if task.id in self.queues.get(r, []):
                        self.queues[r].remove(task.id)
                task.meta.pop("claimants")
                task.assigned_to = keep
        super()._allocate(t, belief, robot_status, reshuffle)
