"""LLM (and VLA) planners as deciders for the classical skill executive.

    brain: {type: hybrid, decider: {type: llm, backend: mock | anthropic | ollama | openai_compat | hf_local,
                                    model: ..., decision_period: 2.0, ...}}
    brain: {type: hybrid, decider: {type: vla, checkpoint: vla_tiny.pt, instruction: "..."}}
    brain: {type: rl, decider: llm}          # learned pick controller + LLM task planner

Difference to ``brain: {type: llm}`` (the stand-alone agentic brain): here the
LLM only chooses *which skill runs next*; the shared
:class:`agsim.control.executive.SkillBrain` executes it with the same
monitors, pre-emption protection (never drop a held fruit), drone idle hover,
fruit events and task bookkeeping as fsm/bt/mpc. That makes the comparison
"LLM vs FSM as the decision layer" apples-to-apples, and lets a learned
low-level controller (rl / diffusion) be combined with an LLM planner.

* The LLM engine is an :class:`agsim.control.brains.llm.LLMBrain` (same prompt,
  tools, validator, backends, fallback-to-mock, async worker thread, trace and
  ``llm_metrics()``) that never runs skills itself.
* Latched: the LLM is asked only when no skill is running (``choose``); while
  an asynchronous backend is thinking the robot holds (``choose`` -> None).
* Task bookkeeping: a call that belongs to an open task (see
  ``task_for_call``) is tagged ``task`` and counted by the executive; the LLM's
  own ``done_with_task`` closes a task too (it is added to ``mem.finished`` and
  emitted). Other calls are tagged unload / recharge / scout / idle.
* Events the executive does not produce (thought, tool_call, help, LLM-closed
  tasks) are queued in ``pending_events``; SkillBrain drains them into its outbox.
"""
from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor

from agsim.control.brains.hybrid import register_decider
from agsim.control.executive import LatchedDecider, SkillCall

_TAGS = {"unload": "unload", "recharge": "recharge", "return_home": "home", "scan_tree": "scout"}
_STRIP = ("type", "decider", "control_hz")


@register_decider("llm")
class LLMDecider(LatchedDecider):
    name = "llm"

    def __init__(self, cfg: dict | None = None):
        super().__init__(cfg)
        c = {k: v for k, v in self.cfg.items() if k not in _STRIP}
        c.setdefault("replan_while_running", False)
        self.llm_cfg = c
        self.engine = None
        self.pending_events: list[tuple] = []
        self._pool: ThreadPoolExecutor | None = None
        self.last_call: SkillCall | None = None

    # ------------------------------------------------------------ lifecycle
    def _make_engine(self, obs):
        from agsim.control.brains.llm import LLMBrain
        if self.engine is not None:
            self.engine.close()
        self.engine = LLMBrain(self.llm_cfg, obs.robot_id, obs.spec)

    def reset(self, obs, mem) -> None:
        if self.engine is None or self.engine.robot_id != obs.robot_id:
            self._make_engine(obs)
        self.engine.reset(obs)
        self._latched = None
        self.pending_events.clear()

    def close(self) -> None:
        if self.engine is not None:
            self.engine.close()

    @property
    def trace(self) -> list:
        return self.engine.trace if self.engine is not None else []

    def llm_metrics(self) -> dict:
        return self.engine.llm_metrics() if self.engine is not None else {}

    # ------------------------------------------------------------ deciding
    def choose(self, obs, mem):
        e = self.engine
        if e is None:
            self.reset(obs, mem)
            e = self.engine
        e._done_tasks |= {int(t) for t in mem.finished}
        if e._future is not None:
            if not e._future.done():
                self.status_text = "llm: thinking"
                return None
            fut, e._future = e._future, None
            return self._to_call(obs, mem, fut.result())
        if obs.t - e._last_decision_t < e.decision_period - 1e-9:
            return None
        view, state = e._snapshot(obs)
        e._last_decision_t = obs.t
        if e.sync:
            return self._to_call(obs, mem, e._decide(view, state))
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"llm-dec-{obs.robot_id}")
        e._future = self._pool.submit(e._decide, view, state)
        self.status_text = "llm: thinking"
        return None

    def _to_call(self, obs, mem, dec):
        e = self.engine
        n0 = len(e.outbox)
        e._account(obs, dec)
        for ev in e.outbox[n0:]:
            if ev.kind in ("task_done", "task_failed"):
                mem.finished.add(int(ev.task_id))
            self.pending_events.append((ev.kind, int(ev.task_id), dict(ev.data)))
        del e.outbox[n0:]
        if dec.skill is None:
            self.status_text = f"llm/{e.backend_name}: idle"
            return None
        name, params, task_id = dec.skill
        tag = "task" if task_id >= 0 else _TAGS.get(name, "idle")
        if tag == "scout" and not {"tree_id", "side"} <= set(params):
            tag = "idle"
        e._skill_meta = {"name": name, "params": params, "task_id": task_id, "t0": obs.t}
        if task_id >= 0:
            e._task_skills[task_id] += 1
            if name == "pick_fruit" and "belief_id" in params:
                e._attempted_fruit.setdefault(task_id, set()).add(int(params["belief_id"]))
        call = SkillCall.make(name, params, task_id, tag)
        self.last_call = call
        self.status_text = f"llm/{e.backend_name}:"
        return call

    def on_result(self, call, status, result, obs, mem) -> None:
        super().on_result(call, status, result, obs, mem)
        e = self.engine
        if e is None:
            return
        from agsim.control.brains.llm import _jsonable
        e._last_skill = {"name": call.name, "params": call.kw, "task_id": call.task_id, "status": status,
                         "result": _jsonable(dict(result or {})), "t_end": round(float(obs.t), 1)}
        e._skill_meta = None
        e.stats["skills_" + status] += 1
        if status == "failure" and (result or {}).get("reason") == "invalid":
            e._notes.append(f"skill {call.name} rejected: {(result or {}).get('detail', '')}")


@register_decider("vla")
class VLAPlannerDecider(LatchedDecider):
    """TinyVLA skill head as the hybrid decider (``agsim.control.brains.vla.VLADecider``
    without the VLA brain): instruction + camera image -> skill call; no instruction ->
    classical FSM on the coordinator's tasks."""
    name = "vla"

    def __init__(self, cfg: dict | None = None):
        super().__init__(cfg)
        from agsim.control.brains.vla import VLADecider, _load_builtin
        c = self.cfg
        self.camera = c.get("camera")
        self.fixed_instruction = c.get("instruction")
        self.trace: list = []
        self.model, self.loaded = None, False
        try:
            self.model, self.loaded = _load_builtin(c.get("checkpoint", "vla_tiny.pt"))
        except Exception as ex:  # noqa: BLE001
            warnings.warn(f"[vla decider] builtin model unavailable: {ex!r}")
        self.inner = VLADecider(c, self)

    def instruction(self, obs) -> str:
        return self.fixed_instruction if self.fixed_instruction is not None else (obs.instruction or "")

    def reset(self, obs, mem):
        self.inner.reset(obs, mem)

    def decide(self, obs, mem):
        call = self.inner.decide(obs, mem)
        self.status_text = self.inner.status_text or self.inner.classical.status_text
        return call

    def on_result(self, call, status, result, obs, mem):
        self.inner.on_result(call, status, result, obs, mem)
