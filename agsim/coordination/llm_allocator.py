"""Agentic fleet manager: an LLM assigns tasks to robots through tool calls.

    coordination: {allocator: llm}            # or {allocator: {type: llm, backend: anthropic, ...}}

Implements ``Allocator.assign(robots, tasks, cost_fn)`` with the runtime
contract (``agsim.coordination.allocators``): robots are dicts with ``id``
and optional ``slots`` (default 1); ``cost_fn(robot, task)`` -> float,
inf/NaN = infeasible; result ``{robot_id: [Task, ...]}`` for every robot,
each task at most once, at most ``slots`` tasks per robot, never an
infeasible pair.

Per call: one agentic conversation (fresh each round; no cross-round
history). The user turn carries ``<state>{robots, tasks, cost}</state>``
(cost matrix rows = robots, cols = tasks, null = infeasible; large
instances are truncated to ``max_tasks_in_prompt`` cheapest-per-robot
tasks). Tools: assign_task, unassign_task, get_cost, query_fleet,
query_tasks. Every call is validated: unknown robot/task ids, a task already
assigned, a robot with no free slots or an infeasible pair -> ``is_error``
tool_result with the reason (the model may correct itself).

Fallbacks: backend failure -> the whole round is solved by the runtime
``greedy`` allocator; tasks the model left unassigned (but feasible, with
free slots) are completed greedily when ``complete_with_greedy`` (default
True). ``last_stats`` reports cost, counts, rejections, fallback reason,
latency and tokens; ``trace`` keeps the last rounds.

cfg: backend (mock), llm {}, model/effort/... (flat, as for the brain),
max_inner_steps (6), complete_with_greedy (True), reuse_if_unchanged (True),
max_tasks_in_prompt (60), trace_len (50).
"""
from __future__ import annotations

import json
import math
import time

from agsim.control.llm.agent import AgentSession, ToolOutcome
from agsim.control.llm.prompts import FLEET_SYSTEM_PROMPT, FLEET_TOOLS, state_message
from agsim.control.llm.schema import strictify, validate
from agsim.control.llm.types import ToolCall
from agsim.coordination.base import Allocator
from agsim.core.registry import build, register

_FLAT = ("model", "effort", "host", "base_url", "mode", "api_key", "max_tokens", "timeout_s",
         "refusal_fallback", "options", "noise", "script", "max_new_tokens")


def _finite(c) -> bool:
    return c is not None and isinstance(c, (int, float)) and math.isfinite(c)


def _xyz(r: dict):
    p = r.get("pos")
    if p is None and r.get("pose") is not None:
        p = [getattr(r["pose"], "x", 0.0), getattr(r["pose"], "y", 0.0), getattr(r["pose"], "z", 0.0)]
    try:
        return [round(float(v), 1) for v in list(p)[:3]] if p is not None else None
    except (TypeError, ValueError):
        return None


@register("allocator", "llm")
class LLMAllocator(Allocator):
    def __init__(self, cfg: dict | None = None, backend=None):
        super().__init__(dict(cfg or {}))
        c = self.cfg
        b = c.get("backend", "mock")
        b = {"type": b} if isinstance(b, str) else dict(b)
        b = {**(c.get("llm") or {}), **b}
        for k in _FLAT:
            if k in c and k not in b:
                b[k] = c[k]
        self.backend = backend if backend is not None else build("llm_backend", b)
        self.tools = [{"name": t["name"], "description": t["description"],
                       "input_schema": strictify(t["input_schema"]), "strict": True} for t in FLEET_TOOLS]
        self.backend.tool_schemas_original = {t["name"]: t["input_schema"] for t in FLEET_TOOLS}
        self.max_inner_steps = int(c.get("max_inner_steps", 6))
        self.complete_with_greedy = bool(c.get("complete_with_greedy", True))
        self.reuse_if_unchanged = bool(c.get("reuse_if_unchanged", True))
        self.max_tasks_in_prompt = int(c.get("max_tasks_in_prompt", 60))
        self.trace_len = int(c.get("trace_len", 50))
        self.trace: list[dict] = []
        self.last_stats: dict = {}
        self._last_key = None
        self._last_result: dict | None = None

    # ------------------------------------------------------------ API
    def assign(self, robots, tasks, cost_fn):
        from agsim.coordination.allocators import GreedyAllocator
        out = {r["id"]: [] for r in robots}
        if not robots or not tasks:
            self.last_stats = {"cost": 0.0, "n_assigned": 0}
            return out
        C = [[cost_fn(r, t) if int(r.get("slots", 1)) > 0 else math.inf for t in tasks] for r in robots]
        C = [[float(c) if _finite(c) else None for c in row] for row in C]
        key = (tuple(r["id"] for r in robots), tuple(int(r.get("slots", 1)) for r in robots),
               tuple(t.id for t in tasks), tuple(tuple(row) for row in C))
        if self.reuse_if_unchanged and key == self._last_key and self._last_result is not None:
            by_id = {t.id: t for t in tasks}
            self.last_stats = dict(self.last_stats, reused=True)
            return {rid: [by_id[i] for i in ids] for rid, ids in self._last_result.items()}

        rid_idx = {str(r["id"]): i for i, r in enumerate(robots)}
        tid_idx = {int(t.id): j for j, t in enumerate(tasks)}
        slots = [int(r.get("slots", 1)) for r in robots]
        owner: dict[int, int] = {}                   # task index -> robot index
        stats = {"rejections": 0, "llm_assigned": 0, "greedy_completed": 0, "fallback": ""}

        def execute(call: ToolCall) -> ToolOutcome:
            schema = next((t["input_schema"] for t in FLEET_TOOLS if t["name"] == call.name), None)
            if schema is None:
                stats["rejections"] += 1
                return ToolOutcome(f"unknown tool '{call.name}'", is_error=True)
            errs = validate(call.input, schema)
            if errs:
                stats["rejections"] += 1
                return ToolOutcome("invalid arguments: " + "; ".join(errs), is_error=True)
            p = call.input
            if call.name in ("assign_task", "get_cost"):
                rid, tid = str(p["robot_id"]), int(p["task_id"])
                if rid not in rid_idx:
                    stats["rejections"] += 1
                    return ToolOutcome(f"unknown robot_id '{rid}'. Valid: {sorted(rid_idx)}", is_error=True)
                if tid not in tid_idx:
                    stats["rejections"] += 1
                    return ToolOutcome(f"unknown task_id {tid}. Valid: {sorted(tid_idx)[:50]}", is_error=True)
                i, j = rid_idx[rid], tid_idx[tid]
                if call.name == "get_cost":
                    return ToolOutcome(json.dumps({"cost": C[i][j]}))
                if C[i][j] is None:
                    stats["rejections"] += 1
                    return ToolOutcome(f"robot {rid} cannot do task {tid} (infeasible)", is_error=True)
                if j in owner:
                    stats["rejections"] += 1
                    return ToolOutcome(f"task {tid} already assigned to {robots[owner[j]]['id']}", is_error=True)
                used = sum(1 for v in owner.values() if v == i)
                if used >= slots[i]:
                    stats["rejections"] += 1
                    return ToolOutcome(f"robot {rid} has no free slots ({slots[i]} per round)", is_error=True)
                owner[j] = i
                return ToolOutcome(json.dumps({"assigned": tid, "to": rid, "cost": C[i][j]}))
            if call.name == "unassign_task":
                tid = int(p["task_id"])
                j = tid_idx.get(tid)
                if j is None or j not in owner:
                    stats["rejections"] += 1
                    return ToolOutcome(f"task {tid} is not assigned", is_error=True)
                del owner[j]
                return ToolOutcome(json.dumps({"unassigned": tid}))
            if call.name == "query_fleet":
                return ToolOutcome(json.dumps({"robots": self._robot_rows(robots, slots, owner, tasks)}))
            if call.name == "query_tasks":
                return ToolOutcome(json.dumps({"tasks": self._task_rows(tasks, owner, robots)}))
            return ToolOutcome(f"no handler for '{call.name}'", is_error=True)

        state = self._state(robots, tasks, C, slots)
        session = AgentSession(self.backend, FLEET_SYSTEM_PROMPT, self.tools,
                               max_inner_steps=self.max_inner_steps, max_history_messages=10 ** 6)
        w0 = time.perf_counter()
        rec = session.run_decision(state_message(state), execute)
        if rec.error or rec.aborted:
            stats["fallback"] = rec.error_kind or rec.aborted
            owner.clear()
        stats["llm_assigned"] = len(owner)
        if (self.complete_with_greedy or stats["fallback"]) and len(owner) < len(tasks):
            rem_t = [j for j in range(len(tasks)) if j not in owner]
            rem_r = []
            for i, r in enumerate(robots):
                free = slots[i] - sum(1 for v in owner.values() if v == i)
                rem_r.append(dict(r, slots=max(0, free)))
            sub = GreedyAllocator({}).assign(rem_r, [tasks[j] for j in rem_t],
                                             lambda r, t: C[rid_idx[str(r["id"])]][tid_idx[int(t.id)]]
                                             if C[rid_idx[str(r["id"])]][tid_idx[int(t.id)]] is not None
                                             else math.inf)
            for rid, ts in sub.items():
                for t in ts:
                    owner[tid_idx[int(t.id)]] = rid_idx[str(rid)]
                    stats["greedy_completed"] += 1
        for j in sorted(owner, key=lambda j: (owner[j], j)):
            out[robots[owner[j]]["id"]].append(tasks[j])
        total = sum(C[i][j] for j, i in owner.items())
        self.last_stats = {"cost": float(total), "n_assigned": len(owner), **stats,
                           "latency_s": time.perf_counter() - w0, "llm_calls": rec.llm_calls,
                           "malformed": rec.malformed, "tokens": dict(rec.usage), "reused": False}
        self.trace.append({"kind": "allocation", "state": state, "calls": rec.calls, "text": rec.text,
                           "stats": dict(self.last_stats), "error": rec.error[:300]})
        del self.trace[:-self.trace_len]
        self._last_key = key
        self._last_result = {rid: [t.id for t in ts] for rid, ts in out.items()}
        return out

    # ------------------------------------------------------------ prompt helpers
    def _state(self, robots, tasks, C, slots) -> dict:
        n = len(tasks)
        cols = list(range(n))
        if n > self.max_tasks_in_prompt:
            keep = set()
            per = max(1, self.max_tasks_in_prompt // max(1, len(robots)))
            for row in C:
                fin = sorted((c, j) for j, c in enumerate(row) if c is not None)
                keep.update(j for _, j in fin[:per])
            cols = sorted(keep)[: self.max_tasks_in_prompt]
        return {"role": "fleet_manager",
                "robots": [{"id": str(r["id"]), "kind": r.get("kind"), "slots": slots[i],
                            "battery": round(float(r.get("battery", 1.0)), 2), "pos": _xyz(r)}
                           for i, r in enumerate(robots)],
                "tasks": [{"id": int(tasks[j].id), "kind": tasks[j].kind, "priority": float(tasks[j].priority),
                           "tree_id": int(tasks[j].tree_id)} for j in cols],
                "cost": [[None if C[i][j] is None else round(C[i][j], 2) for j in cols] for i in range(len(robots))],
                "n_tasks_total": n}

    @staticmethod
    def _robot_rows(robots, slots, owner, tasks):
        return [{"id": str(r["id"]), "kind": r.get("kind"), "slots": slots[i], "battery": r.get("battery"),
                 "pos": _xyz(r), "assigned": [int(tasks[j].id) for j, v in owner.items() if v == i]}
                for i, r in enumerate(robots)]

    @staticmethod
    def _task_rows(tasks, owner, robots):
        return [{"id": int(t.id), "kind": t.kind, "priority": float(t.priority),
                 "target": [round(float(v), 1) for v in list(t.target)[:3]],
                 "assigned_to": robots[owner[j]]["id"] if j in owner else None}
                for j, t in enumerate(tasks)]
