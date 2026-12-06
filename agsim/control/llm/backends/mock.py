"""Deterministic offline "LLM" backends.

``mock``      rule-based policy that reads the ``<state>{json}</state>``
              block the agent puts in every user turn and answers with the
              same tool-call structures a real model would. Produces
              sensible harvesting behaviour (task-driven; recharge / unload
              when needed; opportunistic picking via ``query_belief``), and
              acts as an agentic fleet manager for the ``llm`` allocator.
              Optional ``noise.malformed_rate`` injects malformed calls
              (deterministic, seeded) to exercise the retry path.
``scripted``  replays a fixed list of turns (tests / property tests).

Never touches the network; zero cost; used in tests, CI, and as the
automatic fallback when a real backend fails.
"""
from __future__ import annotations

import json
import random
import re

from agsim.control.llm.backends.base import LLMBackend
from agsim.control.llm.normalize import IdGen
from agsim.control.llm.types import AssistantTurn, ToolCall, block_get, message_blocks
from agsim.core.registry import register

_STATE_RE = re.compile(r"<state>(.*?)</state>", re.S)


def extract_state(messages: list[dict]) -> dict | None:
    """Most recent ``<state>`` JSON in a user message (None if absent)."""
    for m in reversed(messages):
        if m.get("role") != "user":
            continue
        for b in reversed(message_blocks(m)):
            if block_get(b, "type") == "text":
                mt = _STATE_RE.search(block_get(b, "text", "") or "")
                if mt:
                    try:
                        return json.loads(mt.group(1))
                    except ValueError:
                        return None
    return None


def _fit(schema: dict, desired: dict) -> dict | None:
    """Keep only keys the tool's schema knows; None if a required key is missing."""
    props = (schema or {}).get("properties", {}) or {}
    out = {k: v for k, v in desired.items() if k in props and v is not None}
    for r in (schema or {}).get("required", []) or []:
        if r not in out:
            return None
    return out


TERMINAL_SKILL = {"goto": "goto", "scout_tree": "scan_tree", "harvest_tree_side": "pick_visible",
                  "harvest_fruit": "pick_fruit", "transport": "unload", "unload": "unload",
                  "recharge": "recharge"}


def robot_policy(st: dict, tools: dict[str, dict], cfg: dict) -> tuple[list[tuple[str, dict]], str]:
    """Pure function: state -> [(tool, input)], text. See module doc."""
    low_batt = float(cfg.get("low_battery", 0.2))
    max_attempts = int(cfg.get("max_task_attempts", 8))
    calls: list[tuple[str, dict]] = []

    def add(name: str, desired: dict) -> bool:
        if name not in tools:
            return False
        inp = _fit(tools[name].get("input_schema", {}), desired)
        if inp is None:
            return False
        calls.append((name, inp))
        return True

    if st.get("active_skill"):
        return [], f"Continuing {st['active_skill'].get('name')}."
    tasks = list(st.get("tasks") or [])
    ls = st.get("last_skill") or None
    cur = tasks[0] if tasks else None
    if cur is not None:
        finished, outcome = False, "success"
        if ls and ls.get("task_id") == cur["id"]:
            term = TERMINAL_SKILL.get(cur.get("kind"))
            if ls.get("name") == term and ls.get("status") != "preempted":
                finished = True
                outcome = "success" if ls.get("status") == "success" else "failure"
                if cur.get("kind") == "harvest_fruit" and cur.get("remaining_fruit"):
                    finished = False
                if (cur.get("kind") == "scout_tree" and int(cur.get("side") or 0) == 0
                        and int((ls.get("params") or {}).get("side", 0)) == 1):
                    finished = False              # side 0 = both sides: scan side -1 next
                if cur.get("kind") == "harvest_tree_side" and ls.get("status") == "success":
                    picked = (ls.get("result") or {}).get("picked")
                    asked = (ls.get("params") or {}).get("max_fruits")
                    if isinstance(picked, int) and isinstance(asked, int) and picked >= asked:
                        finished = False          # capacity-limited pass: unload / pick again
        if not finished and int(cur.get("skills_started", 0)) >= max_attempts:
            finished, outcome = True, "failure"
        if finished:
            add("done_with_task", {"task_id": int(cur["id"]), "outcome": outcome})
            tasks = tasks[1:]
            cur = tasks[0] if tasks else None

    batt = float(st.get("battery", 1.0))
    payload, cap = int(st.get("payload", 0)), int(st.get("capacity", 0))
    pose = st.get("pose") or [0, 0, 0, 0]
    is_drone = (st.get("robot") or {}).get("kind") == "drone"
    if batt < low_batt and add("recharge", {}):
        return calls, "Battery low: recharging."
    if cap > 0 and payload >= cap and add("unload", {}):
        return calls, "Payload full: unloading."
    if cur is not None:
        k = cur.get("kind")
        tgt = cur.get("target") or [pose[0], pose[1], pose[2]]
        side = int(cur.get("side") or 1) or 1
        ok = False
        if k == "goto":
            d = {"x": float(tgt[0]), "y": float(tgt[1])}
            if is_drone:
                d["z"] = float(tgt[2])
            ok = add("goto", d)
        elif k == "scout_tree":
            if int(cur.get("side") or 0) == 0 and ls and ls.get("task_id") == cur["id"] \
                    and ls.get("name") == "scan_tree" and int((ls.get("params") or {}).get("side", 0)) == 1:
                side = -1                         # second half of a both-sides scout task
            ok = add("scan_tree", {"tree_id": int(cur.get("tree_id", -1)), "side": side})
        elif k == "harvest_tree_side":
            room = (cap - payload) if cap > 0 else 10
            ok = add("pick_visible", {"tree_id": int(cur.get("tree_id", -1)), "side": side,
                                      "max_fruits": int(max(1, min(10, room)))})
        elif k == "harvest_fruit":
            rem = cur.get("remaining_fruit") or []
            ok = bool(rem) and add("pick_fruit", {"belief_id": int(rem[0])})
        elif k in ("transport", "unload"):
            ok = add("unload", {})
        elif k == "recharge":
            ok = add("recharge", {})
        if ok:
            return calls, f"Working on task {cur['id']} ({k})."
        add("done_with_task", {"task_id": int(cur["id"]), "outcome": "failure"})
        return calls, f"Cannot execute task {cur['id']} ({k}) with my skills."
    nf = st.get("nearby_fruit") or {}
    if (nf.get("count", 0) > 0 and "pick_fruit" in tools and (cap == 0 or payload < cap)
            and "query_belief" in tools):
        add("query_belief", {"radius": float(nf.get("radius", 8.0)), "max_results": 5})
        return calls, "No task; looking for nearby fruit."
    add("hover_or_wait", {"seconds": float(cfg.get("idle_wait", 2.0))})
    return calls, "Idle; waiting for tasks."


def followup_policy(messages: list[dict], tools: dict[str, dict]) -> tuple[list[tuple[str, dict]], str]:
    """Mid-turn: react to the tool results of our previous call(s)."""
    last_asst = messages[-2] if len(messages) >= 2 else {"content": []}
    names = {block_get(b, "id"): block_get(b, "name") for b in message_blocks(last_asst)
             if block_get(b, "type") == "tool_use"}
    for b in message_blocks(messages[-1]):
        if block_get(b, "type") != "tool_result" or block_get(b, "is_error"):
            continue
        if names.get(block_get(b, "tool_use_id")) == "query_belief":
            try:
                res = json.loads(block_get(b, "content", "") or "{}")
            except ValueError:
                continue
            rank = {"confirmed": 0, "candidate": 1, "failed": 2}      # prefer confirmed tracks
            fruits = sorted((f for f in res.get("fruits", []) if f.get("status") in rank),
                            key=lambda f: rank[f["status"]])
            for f in fruits:
                if "pick_fruit" in tools:
                    inp = _fit(tools["pick_fruit"].get("input_schema", {}), {"belief_id": int(f["id"])})
                    if inp is not None:
                        return [("pick_fruit", inp)], f"Picking nearest fruit {f['id']}."
    return [], "Done for now."


def fleet_policy(st: dict, tools: dict[str, dict]) -> tuple[list[tuple[str, dict]], str]:
    """Greedy assignment from the cost matrix in the state: repeatedly take
    the globally cheapest feasible (robot with free slots, task) pair --
    the same rule as the runtime ``greedy`` allocator."""
    robots, tasks, cost = st.get("robots", []), st.get("tasks", []), st.get("cost", [])
    if "assign_task" not in tools or not robots or not tasks:
        return [], "Nothing to assign."
    slots = [int(r.get("slots", 1)) if isinstance(r, dict) else 1 for r in robots]
    pairs = []
    for i in range(len(robots)):
        for j in range(len(tasks)):
            c = cost[i][j] if i < len(cost) and j < len(cost[i]) else None
            if c is not None:
                pairs.append((float(c), i * len(tasks) + j, i, j))
    pairs.sort()
    used_t = set()
    calls = []
    for c, _, i, j in pairs:
        if slots[i] <= 0 or j in used_t:
            continue
        slots[i] -= 1
        used_t.add(j)
        rid = robots[i]["id"] if isinstance(robots[i], dict) else robots[i]
        tid = tasks[j]["id"] if isinstance(tasks[j], dict) else tasks[j]
        calls.append(("assign_task", {"robot_id": str(rid), "task_id": int(tid)}))
    return calls, f"Assigned {len(calls)} tasks (cheapest feasible pair first)."


@register("llm_backend", "mock")
class MockBackend(LLMBackend):
    """cfg: low_battery (0.2), idle_wait (2.0 s), max_task_attempts (8),
    noise: {malformed_rate: 0.0, seed: 0}."""
    name = "mock"

    def __init__(self, cfg: dict | None = None):
        super().__init__(cfg)
        self._ids = IdGen("mock")
        noise = self.cfg.get("noise") or {}
        self._malformed_rate = float(noise.get("malformed_rate", 0.0))
        self._rng = random.Random(int(noise.get("seed", 0)))

    @property
    def model(self) -> str:
        return "mock-policy-v1"

    def _chat(self, system, messages, tools) -> AssistantTurn:
        tools_by = {t["name"]: t for t in tools}
        last = messages[-1] if messages else {"content": []}
        has_text_state = any(block_get(b, "type") == "text" and "<state>" in (block_get(b, "text", "") or "")
                             for b in message_blocks(last))
        if has_text_state:
            st = extract_state(messages) or {}
            if st.get("role") == "fleet_manager":
                calls, text = fleet_policy(st, tools_by)
            else:
                calls, text = robot_policy(st, tools_by, self.cfg)
        else:
            st = extract_state(messages) or {}
            if st.get("role") == "fleet_manager":
                calls, text = [], "Assignments complete."
            else:
                calls, text = followup_policy(messages, tools_by)
        tcs = []
        malformed = []
        for name, inp in calls:
            tc = ToolCall(id=self._ids(), name=name, input=dict(inp))
            if self._malformed_rate > 0 and self._rng.random() < self._malformed_rate:
                tc.input = {"_garbage": True}
                tc.malformed = "arguments do not match schema (injected noise)"
                malformed.append(f"{name}: {tc.malformed}")
            tcs.append(tc)
        raw = ([{"type": "text", "text": text}] if text else []) + [
            {"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in tcs]
        n_in = sum(len(json.dumps(block_get(b, "text", "") or "")) for m in messages
                   for b in message_blocks(m)) // 4
        return AssistantTurn(text=text, tool_calls=tcs, stop_reason="tool_use" if tcs else "end_turn",
                             usage={"input_tokens": n_in, "output_tokens": 20 + 15 * len(tcs)},
                             raw_content=raw, malformed=malformed, model=self.model)


@register("llm_backend", "scripted")
class ScriptedBackend(LLMBackend):
    """Replays ``cfg['script']``: list of turns, each either an AssistantTurn
    or a dict {text, tool_calls: [{name, input, id?}], stop_reason?}. An
    entry ``{"raise": "kind"}`` raises BackendError. After the script is
    exhausted returns plain end_turn text. Records every request in
    ``self.requests`` (deep-copied message lists) for assertions."""
    name = "scripted"

    def __init__(self, cfg: dict | None = None):
        super().__init__(cfg)
        self.script = list(self.cfg.get("script", []))
        self.requests: list[dict] = []
        self._ids = IdGen("scr")

    def _chat(self, system, messages, tools) -> AssistantTurn:
        import copy as _copy

        from agsim.control.llm.types import BackendError
        self.requests.append({"system": system, "messages": _copy.deepcopy(messages),
                              "tools": [t["name"] for t in tools]})
        if not self.script:
            return AssistantTurn(text="(script exhausted)", stop_reason="end_turn",
                                 raw_content=[{"type": "text", "text": "(script exhausted)"}])
        item = self.script.pop(0)
        if isinstance(item, AssistantTurn):
            return item
        if "raise" in item:
            raise BackendError(f"scripted failure: {item['raise']}", kind=item["raise"])
        tcs = [ToolCall(id=c.get("id") or self._ids(), name=c["name"], input=dict(c.get("input", {})),
                        malformed=c.get("malformed", "")) for c in item.get("tool_calls", [])]
        text = item.get("text", "")
        raw = ([{"type": "text", "text": text}] if text else []) + [
            {"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in tcs]
        return AssistantTurn(text=text, tool_calls=tcs,
                             stop_reason=item.get("stop_reason", "tool_use" if tcs else "end_turn"),
                             usage=item.get("usage", {"input_tokens": 10, "output_tokens": 5}),
                             raw_content=raw, malformed=[c.malformed for c in tcs if c.malformed],
                             model="scripted")
