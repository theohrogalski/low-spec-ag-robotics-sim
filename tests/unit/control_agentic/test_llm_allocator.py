"""LLM fleet-manager allocator: contract compliance, cost vs greedy /
Hungarian oracles on random instances, validation of scripted (bad)
decisions, greedy completion and fallback."""
import math
import random

import numpy as np
import pytest

from agsim.control.llm.backends.mock import ScriptedBackend
from agsim.coordination.allocators import GreedyAllocator, HungarianAllocator, assignment_cost
from agsim.coordination.llm_allocator import LLMAllocator
from agsim.core.types import Task


def instance(seed, nr=4, nt=6, p_inf=0.1, slots=None):
    rng = random.Random(seed)
    robots = [{"id": f"r{i}", "kind": "small_4w", "slots": (slots or [1] * nr)[i],
               "pos": np.array([rng.uniform(0, 30), rng.uniform(0, 30), 0.0])} for i in range(nr)]
    tasks = [Task(id=100 + j, kind="harvest_tree_side", target=np.array([rng.uniform(0, 30), rng.uniform(0, 30), 0]),
                  tree_id=j) for j in range(nt)]
    infeasible = {(i, j) for i in range(nr) for j in range(nt) if rng.random() < p_inf}

    def cost_fn(r, t):
        i, j = int(r["id"][1:]), t.id - 100
        if (i, j) in infeasible:
            return math.inf
        return float(np.linalg.norm(r["pos"][:2] - t.target[:2]))
    return robots, tasks, cost_fn


def check_contract(out, robots, tasks, cost_fn):
    assert set(out) == {r["id"] for r in robots}
    seen = [t.id for ts in out.values() for t in ts]
    assert len(seen) == len(set(seen))
    by = {r["id"]: r for r in robots}
    for rid, ts in out.items():
        assert len(ts) <= int(by[rid].get("slots", 1))
        for t in ts:
            assert math.isfinite(cost_fn(by[rid], t))


@pytest.mark.parametrize("seed", range(25))
def test_mock_llm_matches_greedy_and_bounded_by_hungarian(seed):
    robots, tasks, cost_fn = instance(seed, nr=random.Random(seed).randrange(2, 6),
                                      nt=random.Random(seed + 1).randrange(1, 9))
    out = LLMAllocator({"backend": "mock"}).assign(robots, tasks, cost_fn)
    check_contract(out, robots, tasks, cost_fn)
    g = GreedyAllocator({}).assign(robots, tasks, cost_fn)
    h = HungarianAllocator({}).assign(robots, tasks, cost_fn)
    n = lambda a: sum(len(v) for v in a.values())  # noqa: E731
    assert n(out) == n(g)
    c_llm, c_g = assignment_cost(out, robots, cost_fn), assignment_cost(g, robots, cost_fn)
    assert c_llm == pytest.approx(c_g)                  # mock fleet manager = greedy rule
    if n(h) == n(out):                                  # same cardinality: optimum is a lower bound
        assert c_llm >= assignment_cost(h, robots, cost_fn) - 1e-9


def test_slots_respected():
    robots, tasks, cost_fn = instance(3, nr=2, nt=5, p_inf=0.0, slots=[3, 1])
    alloc = LLMAllocator({"backend": "mock"})
    out = alloc.assign(robots, tasks, cost_fn)
    check_contract(out, robots, tasks, cost_fn)
    assert sum(len(v) for v in out.values()) == 4
    assert alloc.last_stats["llm_assigned"] == 4 and alloc.last_stats["greedy_completed"] == 0


def test_scripted_bad_decisions_rejected_then_completed_greedily():
    robots, tasks, cost_fn = instance(7, nr=3, nt=4, p_inf=0.0)
    be = ScriptedBackend({"script": [
        {"tool_calls": [{"name": "assign_task", "input": {"robot_id": "ghost", "task_id": 100}},
                        {"name": "assign_task", "input": {"robot_id": "r0", "task_id": 999}},
                        {"name": "assign_task", "input": {"robot_id": "r0", "task_id": 100}},
                        {"name": "assign_task", "input": {"robot_id": "r1", "task_id": 100}},
                        {"name": "assign_task", "input": {"robot_id": "r0", "task_id": 101}},
                        {"name": "assign_task", "input": {"robot_id": "r0", "task_ids": [1]}},
                        {"name": "query_fleet", "input": {}}]},
        {"text": "done"}]})
    alloc = LLMAllocator({"backend": "scripted"}, backend=be)
    out = alloc.assign(robots, tasks, cost_fn)
    check_contract(out, robots, tasks, cost_fn)
    calls = alloc.trace[-1]["calls"]
    oks = [c["ok"] for c in calls]
    assert oks == [False, False, True, False, False, False, True]
    assert "unknown robot_id" in calls[0]["result"] and "unknown task_id" in calls[1]["result"]
    assert "already assigned" in calls[3]["result"] and "no free slots" in calls[4]["result"]
    assert [t.id for t in out["r0"]] == [100]
    assert alloc.last_stats["rejections"] == 5 and alloc.last_stats["llm_assigned"] == 1
    assert alloc.last_stats["greedy_completed"] == 2              # 3 robots x 1 slot
    # the model received the rejections as is_error tool_results in one user message
    res = be.requests[1]["messages"][-1]["content"]
    assert [b.get("is_error", False) for b in res] == [not o for o in oks]


def test_infeasible_pair_rejected():
    robots, tasks, cost_fn = instance(1, nr=2, nt=2, p_inf=0.0)
    cf = lambda r, t: math.inf if (r["id"], t.id) == ("r0", 100) else cost_fn(r, t)  # noqa: E731
    be = ScriptedBackend({"script": [{"tool_calls": [{"name": "assign_task", "input": {"robot_id": "r0", "task_id": 100}}]}]})
    alloc = LLMAllocator({}, backend=be)
    out = alloc.assign(robots, tasks, cf)
    check_contract(out, robots, tasks, cf)
    assert "infeasible" in alloc.trace[-1]["calls"][0]["result"]


def test_backend_failure_falls_back_to_greedy():
    robots, tasks, cost_fn = instance(5)
    be = ScriptedBackend({"script": [{"raise": "rate_limit"}]})
    alloc = LLMAllocator({}, backend=be)
    out = alloc.assign(robots, tasks, cost_fn)
    g = GreedyAllocator({}).assign(robots, tasks, cost_fn)
    assert {k: [t.id for t in v] for k, v in out.items()} == {k: [t.id for t in v] for k, v in g.items()}
    assert alloc.last_stats["fallback"] == "rate_limit"


def test_reuse_if_unchanged_skips_llm():
    robots, tasks, cost_fn = instance(2)
    be = ScriptedBackend({"script": []})
    alloc = LLMAllocator({}, backend=be)
    a1 = alloc.assign(robots, tasks, cost_fn)
    n = len(be.requests)
    a2 = alloc.assign(robots, tasks, cost_fn)
    assert len(be.requests) == n and alloc.last_stats["reused"]
    assert {k: [t.id for t in v] for k, v in a1.items()} == {k: [t.id for t in v] for k, v in a2.items()}


def test_registry_and_empty():
    from agsim.core.registry import build
    a = build("allocator", {"type": "llm", "backend": "mock"})
    assert isinstance(a, LLMAllocator)
    assert a.assign([{"id": "r0"}], [], lambda r, t: 1.0) == {"r0": []}
