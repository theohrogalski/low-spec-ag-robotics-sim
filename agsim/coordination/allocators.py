"""Task allocation algorithms (pure: robots x tasks x cost -> assignment).  OWNER: runtime.

All allocators implement ``Allocator.assign(robots, tasks, cost_fn)``:

* ``robots``: list of dicts with at least ``'id'``; optional ``'slots'``
  (int >= 0, how many tasks the robot may receive this round, default 1) and
  ``'pos'`` ((3,) world position, used by ``auction`` for the comm graph).
* ``tasks``: list of ``agsim.core.types.Task``.
* ``cost_fn(robot_dict, task) -> float``: cost (lower is better, e.g. seconds
  of travel). ``inf`` / NaN = infeasible pair (never assigned).
* returns ``{robot_id: [Task, ...]}`` for every robot (possibly empty lists),
  each task at most once overall (``auction`` with ``resolve_conflicts=False``
  may duplicate a task across disconnected comm components – see below).

Objective of the exact allocator (``hungarian``): lexicographically
(1) maximise the number of feasible (robot-slot, task) pairs, then
(2) minimise the total cost. Robots with ``slots = k`` are expanded into k
identical rows; slot j gets an extra ``slot_penalty * j`` (cfg, default 0) so
that earlier slots are preferred.

* ``greedy``  – repeatedly take the globally cheapest remaining feasible pair
  (O(RT log RT)). For max-weight matching this is a 1/2-approximation
  (utility of greedy >= 1/2 optimal utility); its cost is >= the optimum.
* ``hungarian`` – exact min-cost assignment (scipy ``linear_sum_assignment``,
  Jonker-Volgenant), rectangular instances allowed.
* ``auction`` – CBBA-lite / CBAA (Choi, Brunet & How, "Consensus-Based
  Decentralized Auctions for Robust Task Allocation", IEEE T-RO 2009) with
  fixed bids ``-cost``: each robot greedily bids on the best task it can still
  outbid until its slots are full; then neighbours (edges of the
  ``CommModel`` graph from robot positions; each link dropped with
  ``drop_prob`` per round) exchange winning-bid tables and keep the max bid
  (ties -> lower robot index). Robots that are outbid release the task and
  re-bid. Converges (no changes for ``n_robots`` rounds) to a conflict-free
  assignment on every connected component. ``last_stats`` reports rounds,
  messages, conflicts and consensus time = rounds * (latency + round_period).
* ``llm`` – provided by the agentic team in ``agsim.coordination.llm_allocator``.
"""
from __future__ import annotations

import numpy as np

from agsim.core.registry import register
from agsim.coordination.base import Allocator
from agsim.coordination.comm import CommModel

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:  # pragma: no cover
    linear_sum_assignment = None

_BIG = 1e9


def expand_slots(robots: list[dict]) -> list[tuple[int, int]]:
    """[(robot_index, slot_index)] rows of the expanded cost matrix."""
    rows = []
    for i, r in enumerate(robots):
        for s in range(int(r.get("slots", 1))):
            rows.append((i, s))
    return rows


def cost_matrix(robots: list[dict], tasks: list, cost_fn, slot_penalty: float = 0.0):
    """Expanded (rows, C) where C[row, task] = cost (inf for infeasible)."""
    rows = expand_slots(robots)
    base = np.full((len(robots), len(tasks)), np.inf)
    for i, r in enumerate(robots):
        if int(r.get("slots", 1)) <= 0:
            continue
        for j, t in enumerate(tasks):
            c = cost_fn(r, t)
            if c is not None and np.isfinite(c):
                base[i, j] = float(c)
    if not rows:
        return rows, np.zeros((0, len(tasks)))
    idx = np.array([ri for ri, _ in rows])
    C = base[idx]
    if slot_penalty:
        C = C + slot_penalty * np.array([s for _, s in rows])[:, None]
    return rows, C


def _empty(robots):
    return {r["id"]: [] for r in robots}


def assignment_cost(assignment: dict, robots: list[dict], cost_fn) -> float:
    by_id = {r["id"]: r for r in robots}
    return float(sum(cost_fn(by_id[rid], t) for rid, ts in assignment.items() for t in ts))


@register("allocator", "greedy")
class GreedyAllocator(Allocator):
    def __init__(self, cfg: dict | None = None):
        super().__init__(dict(cfg or {}))
        self.slot_penalty = float(self.cfg.get("slot_penalty", 0.0))
        self.last_stats: dict = {}

    def assign(self, robots, tasks, cost_fn):
        out = _empty(robots)
        rows, C = cost_matrix(robots, tasks, cost_fn, self.slot_penalty)
        if C.size == 0:
            return out
        fin = np.isfinite(C)
        flat = np.nonzero(fin.ravel())[0]
        order = flat[np.argsort(C.ravel()[flat], kind="stable")]
        used_r = np.zeros(C.shape[0], bool)
        used_t = np.zeros(C.shape[1], bool)
        nT = C.shape[1]
        total = 0.0
        for f in order:
            r, t = divmod(int(f), nT)
            if used_r[r] or used_t[t]:
                continue
            used_r[r] = used_t[t] = True
            out[robots[rows[r][0]]["id"]].append(tasks[t])
            total += C[r, t]
        self.last_stats = {"cost": total, "n_assigned": int(used_t.sum())}
        return out


@register("allocator", "hungarian")
class HungarianAllocator(Allocator):
    def __init__(self, cfg: dict | None = None):
        super().__init__(dict(cfg or {}))
        self.slot_penalty = float(self.cfg.get("slot_penalty", 0.0))
        self.last_stats: dict = {}

    def assign(self, robots, tasks, cost_fn):
        out = _empty(robots)
        rows, C = cost_matrix(robots, tasks, cost_fn, self.slot_penalty)
        if C.size == 0:
            return out
        fin = np.isfinite(C)
        if not fin.any():
            return out
        # BIG must dominate any feasible total so that cardinality comes first.
        big = max(_BIG, 10.0 * (np.abs(C[fin]).sum() + 1.0))
        Cb = np.where(fin, C, big)
        ri, ti = linear_sum_assignment(Cb)
        total = 0.0
        n = 0
        # keep slot order: sort by slot index so queue order follows slot rank
        for r, t in sorted(zip(ri, ti), key=lambda p: rows[p[0]][1]):
            if fin[r, t]:
                out[robots[rows[r][0]]["id"]].append(tasks[t])
                total += C[r, t]
                n += 1
        self.last_stats = {"cost": total, "n_assigned": n}
        return out


@register("allocator", "auction")
class AuctionAllocator(Allocator):
    """CBBA-lite consensus auction (see module docstring).

    cfg: comm {range, latency, drop_prob} (default: unlimited, ideal),
    max_rounds (500), round_period (0.05 s), resolve_conflicts (True),
    seed (0).
    """

    def __init__(self, cfg: dict | None = None):
        super().__init__(dict(cfg or {}))
        self.comm = CommModel(self.cfg.get("comm"), np.random.default_rng(int(self.cfg.get("seed", 0))))
        self.max_rounds = int(self.cfg.get("max_rounds", 500))
        self.round_period = float(self.cfg.get("round_period", 0.05))
        self.resolve_conflicts = bool(self.cfg.get("resolve_conflicts", True))
        self.last_stats: dict = {}

    def assign(self, robots, tasks, cost_fn):
        out = _empty(robots)
        nR, nT = len(robots), len(tasks)
        if nR == 0 or nT == 0:
            self.last_stats = {"rounds": 0, "conflicts": 0, "messages": 0, "converged": True}
            return out
        _, C = cost_matrix([dict(r, slots=1) for r in robots], tasks, cost_fn)
        score = -C                                     # -inf where infeasible
        slots = np.array([int(r.get("slots", 1)) for r in robots])
        if all("pos" in r for r in robots):
            P = np.array([np.asarray(r["pos"], float)[:3] for r in robots])
        else:
            P = np.zeros((nR, 3))
        # local tables: bids[i, t], winner[i, t]
        bids = np.full((nR, nT), -np.inf)
        winner = np.full((nR, nT), -1, np.int64)
        stable, rounds, msgs = 0, 0, 0
        idx = np.arange(nR)
        converged = False
        while rounds < self.max_rounds:
            rounds += 1
            changed = False
            # ---- bundle construction (each robot, local info only)
            for i in range(nR):
                held = int((winner[i] == i).sum())
                while held < slots[i]:
                    s = score[i]
                    better = (s > bids[i]) | ((s == bids[i]) & (winner[i] > i))
                    better &= np.isfinite(s) & (winner[i] != i)
                    if not better.any():
                        break
                    cand = np.where(better, s, -np.inf)
                    t = int(np.argmax(cand))
                    bids[i, t] = s[t]
                    winner[i, t] = i
                    held += 1
                    changed = True
            # ---- consensus (synchronous exchange along comm links)
            A = self.comm.adjacency(P, sample_drops=True)
            msgs += int(A.sum())
            nb, nw = bids.copy(), winner.copy()
            for i in range(nR):
                for j in idx[A[i]]:
                    bj, wj = bids[j], winner[j]
                    take = (bj > nb[i]) | ((bj == nb[i]) & (wj >= 0) & ((nw[i] < 0) | (wj < nw[i])))
                    if take.any():
                        nb[i, take] = bj[take]
                        nw[i, take] = wj[take]
            if not (np.array_equal(nw, winner) and np.array_equal(nb, bids)):
                changed = True
            bids, winner = nb, nw
            stable = 0 if changed else stable + 1
            if stable >= max(2, nR):
                converged = True
                break
        # ---- bundles from each robot's own view
        claims: dict[int, list[int]] = {}
        for i in range(nR):
            for t in np.nonzero(winner[i] == i)[0]:
                claims.setdefault(int(t), []).append(i)
        conflicts = sum(1 for v in claims.values() if len(v) > 1)
        per_robot: dict[int, list[int]] = {i: [] for i in range(nR)}
        for t, rs in claims.items():
            if self.resolve_conflicts and len(rs) > 1:
                rs = [max(rs, key=lambda i: (score[i, t], -i))]
            for i in rs:
                per_robot[i].append(t)
        for i, ts in per_robot.items():  # cheapest first
            ts.sort(key=lambda t: (C[i, t], t))
            out[robots[i]["id"]] = [tasks[t] for t in ts]
        self.last_stats = {
            "rounds": rounds, "messages": msgs, "conflicts": conflicts,
            "converged": converged,
            "consensus_time": rounds * (self.comm.latency + self.round_period),
        }
        return out

