"""Allocator verification: Hungarian vs brute-force oracle, greedy bounds, auction consensus."""
import itertools

import numpy as np
import pytest

from agsim.core.types import Task
from agsim.coordination.allocators import (AuctionAllocator, GreedyAllocator, HungarianAllocator,
                                           assignment_cost)


def _instance(rng, nr, nt, p_inf=0.0, slots=1):
    C = rng.uniform(0, 100, (nr, nt))
    C[rng.random((nr, nt)) < p_inf] = np.inf
    robots = [{"id": f"r{i}", "slots": slots, "pos": rng.uniform(0, 50, 3)} for i in range(nr)]
    tasks = [Task(id=j, kind="x") for j in range(nt)]
    idx = {r["id"]: i for i, r in enumerate(robots)}
    return robots, tasks, (lambda r, t: C[idx[r["id"]], t.id]), C


def _brute(C, slots=1):
    """Lexicographic optimum (max #feasible pairs, then min cost) by enumeration."""
    nr, nt = C.shape
    rows = [i for i in range(nr) for _ in range(slots)]
    best = (-1, np.inf)
    for k in range(min(len(rows), nt), -1, -1):
        for rsub in itertools.combinations(range(len(rows)), k):
            for tperm in itertools.permutations(range(nt), k):
                c = sum(C[rows[a], b] for a, b in zip(rsub, tperm))
                if np.isfinite(c) and c < best[1] - 1e-12:
                    best = (k, c)
        if best[0] >= 0:
            return best
    return best


@pytest.mark.parametrize("seed", range(40))
def test_hungarian_matches_bruteforce(seed):
    rng = np.random.default_rng(seed)
    nr, nt = int(rng.integers(1, 5)), int(rng.integers(1, 6))
    robots, tasks, cost, C = _instance(rng, nr, nt, p_inf=0.25 if seed % 2 else 0.0)
    out = HungarianAllocator({}).assign(robots, tasks, cost)
    n = sum(len(v) for v in out.values())
    k, c_opt = _brute(C)
    assert n == k
    assert abs(assignment_cost(out, robots, cost) - (c_opt if k else 0.0)) < 1e-9
    ids = [t.id for v in out.values() for t in v]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("seed", range(10))
def test_hungarian_multislot_matches_bruteforce(seed):
    rng = np.random.default_rng(100 + seed)
    robots, tasks, cost, C = _instance(rng, 2, 4, slots=2)
    out = HungarianAllocator({}).assign(robots, tasks, cost)
    k, c_opt = _brute(C, slots=2)
    assert sum(len(v) for v in out.values()) == k == 4
    assert abs(assignment_cost(out, robots, cost) - c_opt) < 1e-9
    assert all(len(v) <= 2 for v in out.values())


@pytest.mark.parametrize("seed", range(40))
def test_greedy_bounds(seed):
    rng = np.random.default_rng(1000 + seed)
    n = int(rng.integers(2, 6))
    robots, tasks, cost, C = _instance(rng, n, n)
    g = GreedyAllocator({}).assign(robots, tasks, cost)
    h = HungarianAllocator({}).assign(robots, tasks, cost)
    cg, ch = assignment_cost(g, robots, cost), assignment_cost(h, robots, cost)
    assert cg >= ch - 1e-9                       # optimum is a lower bound
    U = 100.0                                    # utility form: greedy is a 1/2-approximation
    ug = sum(U - cost({"id": r}, t) for r, ts in g.items() for t in ts)
    uopt = max(sum(U - C[i, p[i]] for i in range(n)) for p in itertools.permutations(range(n)))
    assert ug >= 0.5 * uopt - 1e-9


def _check_conflict_free(out):
    ids = [t.id for v in out.values() for t in v]
    return len(ids) == len(set(ids))


@pytest.mark.parametrize("seed", range(15))
def test_auction_converges_conflict_free_full_comm(seed):
    rng = np.random.default_rng(2000 + seed)
    nr, nt = int(rng.integers(2, 7)), int(rng.integers(2, 10))
    robots, tasks, cost, C = _instance(rng, nr, nt, slots=int(rng.integers(1, 3)))
    a = AuctionAllocator({"seed": seed, "resolve_conflicts": False})
    out = a.assign(robots, tasks, cost)
    assert a.last_stats["converged"] and a.last_stats["conflicts"] == 0
    assert _check_conflict_free(out)
    slots = robots[0]["slots"]
    assert all(len(v) <= slots for v in out.values())
    # no robot with a free slot leaves a task unassigned that it could take
    n_assigned = sum(len(v) for v in out.values())
    assert n_assigned == min(nt, nr * slots)


@pytest.mark.parametrize("seed", range(10))
def test_auction_with_drops_and_limited_range(seed):
    rng = np.random.default_rng(3000 + seed)
    robots, tasks, cost, C = _instance(rng, 5, 8)
    for i, r in enumerate(robots):                # a chain: connected but multi-hop
        r["pos"] = np.array([i * 10.0, 0, 0])
    a = AuctionAllocator({"seed": seed, "resolve_conflicts": False,
                          "comm": {"range": 12.0, "drop_prob": 0.3, "latency": 0.1}})
    out = a.assign(robots, tasks, cost)
    assert a.last_stats["converged"] and a.last_stats["conflicts"] == 0
    assert _check_conflict_free(out)
    assert a.last_stats["consensus_time"] > 0


def test_auction_disconnected_components_may_conflict_and_resolve():
    robots = [{"id": "a", "pos": np.zeros(3)}, {"id": "b", "pos": np.array([1000.0, 0, 0])}]
    tasks = [Task(id=0, kind="x"), Task(id=1, kind="x")]
    C = np.array([[1.0, 5.0], [2.0, 9.0]])
    cost = lambda r, t: C[0 if r["id"] == "a" else 1, t.id]  # noqa: E731
    a = AuctionAllocator({"comm": {"range": 10.0}, "resolve_conflicts": False})
    out = a.assign(robots, tasks, cost)
    assert a.last_stats["conflicts"] == 1        # both grab task 0, nobody can tell
    assert [t.id for t in out["a"]] == [0] and [t.id for t in out["b"]] == [0]
    a2 = AuctionAllocator({"comm": {"range": 10.0}, "resolve_conflicts": True})
    out2 = a2.assign(robots, tasks, cost)
    assert _check_conflict_free(out2)


def test_auction_quality_vs_optimum():
    """Statistical: fixed-bid CBAA is greedy-like; mean cost within 25% of optimum."""
    ratios = []
    for s in range(30):
        rng = np.random.default_rng(4000 + s)
        robots, tasks, cost, C = _instance(rng, 4, 6)
        oa = AuctionAllocator({"seed": s}).assign(robots, tasks, cost)
        oh = HungarianAllocator({}).assign(robots, tasks, cost)
        ratios.append(assignment_cost(oa, robots, cost) / assignment_cost(oh, robots, cost))
    assert min(ratios) >= 1 - 1e-9 and np.mean(ratios) < 1.25


def test_infeasible_never_assigned():
    robots = [{"id": "a"}, {"id": "b"}]
    tasks = [Task(id=0, kind="x"), Task(id=1, kind="x")]
    cost = lambda r, t: np.inf if r["id"] == "b" else float(t.id)  # noqa: E731
    for A in (GreedyAllocator, HungarianAllocator, AuctionAllocator):
        out = A({}).assign(robots, tasks, cost)
        assert out["b"] == [] and len(out["a"]) == 1 and out["a"][0].id == 0
