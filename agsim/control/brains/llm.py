"""Agentic LLM brain: the robot's decision-maker is an LLM choosing skills via tool calls.

    brain: {type: llm, backend: anthropic | ollama | openai_compat | hf_local | mock, ...}

Architecture
------------
* **Two rates.** The selected skill (``agsim.control.skills``) runs closed-loop
  at ``control_hz`` inside ``act``. Decisions (one LLM tool-use exchange, see
  ``agsim.control.llm.agent``) happen at most every ``decision_period``
  sim-seconds -- when idle, and also while a skill runs if
  ``replan_while_running`` (the model may then preempt it).
* **Async.** Real backends are slow, so decisions run in a single worker
  thread on an immutable ``WorldView`` snapshot; the sim keeps stepping and
  the running skill keeps executing. With ``sync: true`` (default for the
  mock / scripted backends) ``act`` blocks until the decision is made:
  deterministic, used for benchmarks and tests.
* **Safety.** Every tool call passes ``ActionValidator`` before anything
  executes; rejections go back to the model as ``is_error`` tool_results.
* **Fallback.** Backend failure (network, rate limit, refusal, max_tokens,
  missing server/dependency) -> the decision is taken by the deterministic
  mock policy instead (logged in the trace as ``fallback``), and after
  ``max_consecutive_failures`` the LLM is skipped for ``failure_cooldown_s``.
* **Observability.** ``brain.trace``: one entry per decision with the state
  prompt, tool calls + results, text, latency, tokens, stop reasons,
  malformed-call count, fallback reason. ``brain.llm_metrics()`` aggregates
  (decision latency, malformed-call rate, tokens, fallbacks, rejections).
  Events: ``tool_call`` per call, ``thought`` per decision, ``task_done`` /
  ``task_failed`` (done_with_task), ``help`` (report_to_fleet level=help),
  ``fruit_picked`` / ``fruit_lost`` (skill results), ``low_battery``,
  ``need_unload``.

Config (defaults)::

    backend: mock               # registry llm_backend name, or a dict {type: ..., ...}
    llm: {}                     # extra backend cfg (model, effort, host, base_url, mode, ...)
    model / effort / host / base_url / mode / api_key / max_tokens / timeout_s /
      refusal_fallback / options / noise   # also accepted flat, copied into backend cfg
    decision_period: 2.0        # s (sim)
    sync: <true for mock/scripted, else false>
    replan_while_running: true
    max_inner_steps: 4          # model calls per decision
    max_format_retries: 1       # retry-with-feedback for malformed tool calls
    max_history_messages: 40
    keep_recent: 16
    nearby_radius: 8.0          # m, fruit summary in state
    max_tasks_in_state: 5
    fallback: mock              # mock | none   (per decision, on backend errors)
    if_unavailable: mock        # mock: probe the backend at construction (credentials / server /
                                #   dependency; no model call) and switch to the mock policy with a
                                #   log line if it cannot work here | keep | error
    max_consecutive_failures: 3
    failure_cooldown_s: 20.0
    low_battery: 0.2
    trace_len: 300
    validator: {}               # ActionValidator cfg
"""
from __future__ import annotations

import json
import logging
import threading
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from agsim.control.base import Brain, Observation, SkillStatus
from agsim.control.llm.agent import AgentSession, DecisionRecord, ToolOutcome
from agsim.control.llm.backends.mock import robot_policy
from agsim.control.llm.prompts import robot_system_prompt, state_message
from agsim.control.llm.tools import QUERY_NAMES, build_tools, load_skills
from agsim.control.llm.types import ToolCall
from agsim.control.llm.validator import ActionValidator
from agsim.control.llm.world import WorldView
from agsim.core.registry import build, register
from agsim.robots.base import Command

log = logging.getLogger(__name__)

_FLAT_BACKEND_KEYS = ("model", "effort", "host", "base_url", "mode", "api_key", "max_tokens", "timeout_s",
                      "refusal_fallback", "options", "noise", "max_new_tokens", "gpu", "cache_history",
                      "grammar", "extra", "keep_alive", "script")


@dataclass
class _Decision:
    record: DecisionRecord
    t_request: float
    state_text: str
    skill: tuple | None = None                 # (name, params, task_id)
    events: list = field(default_factory=list)  # (kind, task_id, data)
    rejections: int = 0
    fallback: str = ""


def _r(v, n=2):
    return round(float(v), n)


@register("brain", "llm")
class LLMBrain(Brain):
    control_hz = 20.0

    def __init__(self, cfg: dict, robot_id: str = "", spec=None, skills: dict | None = None, backend=None):
        super().__init__(cfg, robot_id, spec)
        c = self.cfg
        bcfg = c.get("backend", "mock")
        bcfg = {"type": bcfg} if isinstance(bcfg, str) else dict(bcfg)
        bcfg = {**(c.get("llm") or {}), **bcfg}
        for k in _FLAT_BACKEND_KEYS:
            if k in c and k not in bcfg:
                bcfg[k] = c[k]
        self.backend_cfg = bcfg
        self.backend = backend if backend is not None else build("llm_backend", bcfg)
        self.requested_backend = f"{getattr(self.backend, 'name', bcfg.get('type', '?'))}:" \
                                 f"{getattr(self.backend, 'model', '')}"
        self.unavailable_reason = ""
        if backend is None and str(c.get("if_unavailable", "mock")) != "keep" and \
                getattr(self.backend, "name", "") not in ("mock", "scripted"):
            self._probe_or_fallback(bcfg)
        self.backend_name = getattr(self.backend, "name", bcfg.get("type", "?"))
        self.decision_period = float(c.get("decision_period", 2.0))
        self.sync = bool(c.get("sync", self.backend_name in ("mock", "scripted")))
        self.replan_while_running = bool(c.get("replan_while_running", True))
        self.nearby_radius = float(c.get("nearby_radius", 8.0))
        self.max_tasks_in_state = int(c.get("max_tasks_in_state", 5))
        self.low_battery = float(c.get("low_battery", 0.2))
        self.trace_len = int(c.get("trace_len", 300))
        self.fallback_mode = str(c.get("fallback", "mock"))
        self.max_consecutive_failures = int(c.get("max_consecutive_failures", 3))
        self.failure_cooldown_s = float(c.get("failure_cooldown_s", 20.0))
        self._skills_override = skills if skills is not None else c.get("skills")
        self.skills: dict = {}
        self.session: AgentSession | None = None
        self.validator: ActionValidator | None = None
        self.system_prompt = ""
        self.tools: list[dict] = []
        self._skill_names: set[str] = set()
        self._executor: ThreadPoolExecutor | None = None
        self._future: Future | None = None
        self._lock = threading.Lock()
        self._reset_state()

    def _probe_or_fallback(self, bcfg: dict) -> None:
        """Backend can't work here (no credentials / server / dependency) -> mock policy,
        with one clear log line. ``if_unavailable: keep`` disables this (per-decision
        fallback still applies); ``if_unavailable: error`` raises instead."""
        try:
            ok, why = self.backend.probe()
        except Exception as e:  # noqa: BLE001
            ok, why = False, f"probe failed: {type(e).__name__}: {e}"
        if ok:
            return
        self.unavailable_reason = why
        msg = (f"[agsim.llm] robot {self.robot_id or '?'}: LLM backend '{self.requested_backend}' unavailable "
               f"-> using offline MOCK policy instead. Reason: {why}")
        if str(self.cfg.get("if_unavailable", "mock")) == "error":
            raise RuntimeError(msg)
        log.warning(msg)
        try:
            self.backend.close()
        except Exception:  # noqa: BLE001
            pass
        self.backend = build("llm_backend", {"type": "mock"})

    # ------------------------------------------------------------ lifecycle
    def _reset_state(self) -> None:
        self._skill = None
        self._skill_meta: dict | None = None
        self._last_skill: dict | None = None
        self._last_decision_t = -1e18
        self._done_tasks: set[int] = set()
        self._task_skills: Counter = Counter()
        self._attempted_fruit: dict[int, set] = {}
        self._notes: list[str] = []
        self._consecutive_failures = 0
        self._cooldown_until = -1e18
        self._flags = {"low_battery": False, "need_unload": False}
        self.stats = Counter()
        self._latencies: list[float] = []
        self._sim_latencies: list[float] = []
        self._usage = Counter()

    def _ensure_init(self, obs: Observation) -> None:
        if self.session is not None:
            return
        self._home = obs.pose_est.copy() if obs.pose_est is not None else None
        spec = obs.spec or self.spec
        kind = spec.kind if spec else "?"
        caps = tuple(sorted(spec.capabilities)) if spec else ()
        self.skills = dict(self._skills_override) if self._skills_override is not None else load_skills()
        self.tools, originals, self._skill_names = build_tools(kind, caps, self.skills)
        self.backend.tool_schemas_original = originals
        self.validator = ActionValidator(self.cfg.get("validator"), self.skills, originals)
        self.system_prompt = robot_system_prompt(self.robot_id, kind, caps, self._skill_names,
                                                 str(self.cfg.get("system_extra", "")))
        c = self.cfg
        self.session = AgentSession(self.backend, self.system_prompt, self.tools,
                                    max_inner_steps=int(c.get("max_inner_steps", 4)),
                                    max_format_retries=int(c.get("max_format_retries", 1)),
                                    max_history_messages=int(c.get("max_history_messages", 40)),
                                    keep_recent=int(c.get("keep_recent", 16)))

    def reset(self, obs: Observation) -> None:
        self._join_pending()
        self._reset_state()
        self.session = None
        self.trace.clear()
        self._ensure_init(obs)

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
        self._future = None
        try:
            self.backend.close()
        except Exception:  # noqa: BLE001
            pass

    def _join_pending(self) -> None:
        if self._future is not None:
            try:
                self._future.result(timeout=0)
            except Exception:  # noqa: BLE001
                pass
            self._future = None

    # ------------------------------------------------------------ main loop
    def act(self, obs: Observation) -> Command:
        self._ensure_init(obs)
        cmd = None
        if self._skill is not None:
            cmd = self._tick_skill(obs)
        if self._future is not None and self._future.done():
            fut, self._future = self._future, None
            started = self._apply(obs, fut.result())
            if started:
                cmd = self._tick_skill(obs)
        if self._future is None and self._decision_due(obs.t):
            view, state = self._snapshot(obs)
            self._last_decision_t = obs.t
            if self.sync:
                started = self._apply(obs, self._decide(view, state))
                if started:
                    cmd = self._tick_skill(obs)
            else:
                if self._executor is None:
                    self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"llm-{self.robot_id}")
                self._future = self._executor.submit(self._decide, view, state)
        self._state_events(obs)
        self._update_status()
        return cmd if cmd is not None else Command()

    def _decision_due(self, t: float) -> bool:
        if t - self._last_decision_t < self.decision_period - 1e-9:
            return False
        return self._skill is None or self.replan_while_running

    # ------------------------------------------------------------ skills
    def _tick_skill(self, obs: Observation):
        sk = self._skill
        try:
            cmd = sk.tick(obs)
        except Exception as e:  # noqa: BLE001 - a crashing skill must not kill the sim
            log.exception("skill %s crashed", self._skill_meta.get("name") if self._skill_meta else "?")
            sk.status = SkillStatus.FAILURE
            sk.result = {"reason": f"exception: {type(e).__name__}: {e}"}
            cmd = None
        self._drain_fruit_results(obs)
        if sk.status != SkillStatus.RUNNING:
            self._finish_skill(obs, sk.status)
        return cmd

    def _drain_fruit_results(self, obs: Observation) -> None:
        """Composite skills (pick_visible) expose each finished pick in ``fruit_results``:
        report it at once (same as the classical executive) so events are timely and
        survive pre-emption."""
        sk = self._skill
        fr = getattr(sk, "fruit_results", None) if sk is not None else None
        if fr:
            meta = self._skill_meta or {}
            for res in fr:
                self._fruit_event(obs, meta.get("task_id", -1), meta.get("name", "?"), dict(res), "")
            fr.clear()
            sk._fruit_events_drained = True

    def _finish_skill(self, obs: Observation, status: str) -> None:
        meta, sk = self._skill_meta or {}, self._skill
        res = dict(getattr(sk, "result", {}) or {})
        self._last_skill = {"name": meta.get("name"), "params": meta.get("params"), "task_id": meta.get("task_id", -1),
                            "status": status, "result": _jsonable(res), "t_end": _r(obs.t, 1)}
        name = meta.get("name")
        tid = meta.get("task_id", -1)
        # per-fruit events with belief ids (same contract as the classical executive), so the
        # BeliefManager marks fruit picked / lost and the coordinator stops re-assigning them
        if name == "pick_fruit":
            self._fruit_event(obs, tid, name, res, status)
        elif name == "pick_visible" and not getattr(sk, "_fruit_events_drained", False):
            details = res.get("details") or []
            for d in details:
                try:
                    bid, reason = d
                except (TypeError, ValueError):
                    continue
                self._fruit_event(obs, tid, name, {"picked": reason == "ok", "belief_id": bid, "reason": reason},
                                  status)
            picked = res.get("picked")
            n = int(picked) if isinstance(picked, (int, np.integer)) and not isinstance(picked, bool) else 0
            n_ev = sum(1 for d in details if isinstance(d, (list, tuple)) and len(d) == 2 and d[1] == "ok")
            if n > n_ev:                    # picks the skill could not attribute to a belief id
                self.emit(obs, "fruit_picked", tid, n=n - n_ev, skill=name, belief_id=-1)
        self.stats["skills_" + status] += 1
        self._skill, self._skill_meta = None, None

    def _fruit_event(self, obs: Observation, tid: int, skill: str, res: dict, status: str) -> None:
        bid = res.get("belief_id", -1)
        bid = int(bid) if isinstance(bid, (int, np.integer, float)) else -1
        picked = res.get("picked")
        ok = bool(picked) if picked is not None else (status == SkillStatus.SUCCESS
                                                      and res.get("reason", "ok") == "ok")
        if ok:
            self.emit(obs, "fruit_picked", tid, n=1, skill=skill, belief_id=bid,
                      fruit_id=int(res.get("fruit_id", -1) if isinstance(res.get("fruit_id", -1),
                                                                         (int, np.integer)) else -1))
        elif res.get("reason") in ("slipped", "knocked_off", "missing"):
            self.emit(obs, "fruit_lost", tid, skill=skill, belief_id=bid, reason=res.get("reason"))

    def skill_ctx(self) -> dict:
        ctx = dict(self.cfg.get("skill_ctx", {}) or {})
        ctx["home"] = self._home
        ctx.setdefault("recharge_soc", float(self.cfg.get("recharge_soc", 0.95)))
        return ctx

    def _start_skill(self, obs: Observation, name: str, params: dict, task_id: int) -> bool:
        if self._skill is not None:
            self._drain_fruit_results(obs)
            halt = getattr(self._skill, "halt", None)
            if halt is not None:
                try:
                    halt(obs)
                except Exception:  # noqa: BLE001
                    log.exception("halt failed")
            self._last_skill = {"name": self._skill_meta["name"], "params": self._skill_meta["params"],
                                "task_id": self._skill_meta["task_id"], "status": "preempted",
                                "result": {}, "t_end": _r(obs.t, 1)}
            self._skill = None
        try:
            cls = self.skills[name]
            if hasattr(cls, "supports"):          # agsim.control.skills.BaseSkill: takes ctx
                from agsim.control.skills import make_skill
                sk = make_skill(name, params, spec=obs.spec or self.spec, ctx=self.skill_ctx(), skills=self.skills)
            else:
                sk = cls(**params)
            sk.start(obs)
        except Exception as e:  # noqa: BLE001
            self._notes.append(f"skill {name} failed to start: {type(e).__name__}: {e}")
            self._last_skill = {"name": name, "params": params, "task_id": task_id, "status": "failure",
                                "result": {"reason": "failed to start"}, "t_end": _r(obs.t, 1)}
            return False
        self._skill = sk
        self._skill_meta = {"name": name, "params": params, "task_id": task_id, "t0": obs.t}
        if task_id >= 0:
            self._task_skills[task_id] += 1
            if name == "pick_fruit" and "belief_id" in params:
                self._attempted_fruit.setdefault(task_id, set()).add(int(params["belief_id"]))
        self.stats["skills_started"] += 1
        return True

    # ------------------------------------------------------------ state
    def _open_tasks(self, obs: Observation) -> list:
        return [t for t in (obs.tasks or []) if int(t.id) not in self._done_tasks
                and str(getattr(t, "status", "open")) not in ("done", "failed")]

    def _snapshot(self, obs: Observation) -> tuple[WorldView, dict]:
        view = WorldView.from_observation(obs)
        open_ids = {int(t.id) for t in self._open_tasks(obs)}
        view.tasks = [d for d in view.tasks if d["id"] in open_ids]
        tasks = []
        for d in view.tasks[:self.max_tasks_in_state]:
            d = dict(d)
            if d["kind"] == "harvest_fruit":
                tried = self._attempted_fruit.get(d["id"], set())
                d["remaining_fruit"] = [f for f in d["fruit_ids"] if f not in tried]
            d["skills_started"] = int(self._task_skills.get(d["id"], 0))
            if len(d["fruit_ids"]) > 12:
                d["fruit_ids"] = d["fruit_ids"][:12] + ["..."]
            tasks.append(d)
        near = view.query_belief(radius=self.nearby_radius, max_results=3)
        active = None
        if self._skill_meta:
            active = {"name": self._skill_meta["name"], "params": self._skill_meta["params"],
                      "task_id": self._skill_meta["task_id"], "elapsed": _r(obs.t - self._skill_meta["t0"], 1)}
        p = view.pose
        state = {"role": "robot", "t": _r(obs.t, 1), "robot": {"id": self.robot_id, "kind": view.kind},
                 "pose": [_r(p[0]), _r(p[1]), _r(p[2]), _r(p[3])], "battery": _r(view.battery, 3),
                 "payload": view.payload, "capacity": view.capacity, "tool_state": str(obs.tool_state),
                 "active_skill": active, "last_skill": self._last_skill, "tasks": tasks,
                 "n_tasks": len(view.tasks),
                 "nearby_fruit": {"radius": self.nearby_radius, "count": near["count"], "nearest": near["fruits"]},
                 "peers": len(view.peers)}
        if self._notes:
            state["notes"] = self._notes[-5:]
            self._notes = []
        if view.instruction:
            state["instruction"] = view.instruction
        return view, state

    # ------------------------------------------------------------ decision (worker thread)
    def _decide(self, view: WorldView, state: dict) -> _Decision:
        text = state_message(state)
        dec = _Decision(record=DecisionRecord(), t_request=view.t, state_text=text)
        if view.t < self._cooldown_until and self.fallback_mode == "mock":
            dec.fallback = "cooldown"
            self._fallback_decision(dec, view, state)
            return dec
        dec.record = self.session.run_decision(text, lambda call: self._execute(call, view, state, dec))
        rec = dec.record
        if rec.error or rec.aborted:
            self._consecutive_failures += 1
            reason = rec.error_kind or rec.aborted
            if self._consecutive_failures >= self.max_consecutive_failures:
                self._cooldown_until = view.t + self.failure_cooldown_s
            if self.fallback_mode == "mock" and dec.skill is None:
                dec.fallback = reason
                self._fallback_decision(dec, view, state)
        else:
            self._consecutive_failures = 0
        return dec

    def _fallback_decision(self, dec: _Decision, view: WorldView, state: dict) -> None:
        tools = {t["name"]: t for t in self.tools}
        calls, text = robot_policy(state, tools, {"low_battery": self.low_battery})
        for i, (name, inp) in enumerate(calls):
            out = self._execute(ToolCall(id=f"fb_{i}", name=name, input=inp), view, state, dec)
            dec.record.calls.append({"id": f"fb_{i}", "name": name, "input": inp, "ok": not out.is_error,
                                     "result": out.content[:400], "malformed": "", "fallback": True})
        dec.record.text = (dec.record.text + f" [autopilot: {text}]").strip()

    def _execute(self, call: ToolCall, view: WorldView, state: dict, dec: _Decision) -> ToolOutcome:
        ok, why = self.validator.check(call.name, call.input, view)
        if not ok:
            dec.rejections += 1
            return ToolOutcome(f"REJECTED by safety validator: {why}", is_error=True)
        name, p = call.name, call.input
        if name in self._skill_names:
            if dec.skill is not None:
                dec.rejections += 1
                return ToolOutcome(f"only one action skill per turn; '{dec.skill[0]}' was already accepted",
                                   is_error=True)
            task_id = task_for_call(name, p, view.tasks)
            dec.skill = (name, dict(p), task_id)
            return ToolOutcome(json.dumps({"accepted": True, "skill": name, "task_id": task_id,
                                           "note": "starts now; outcome will be reported as last_skill"}),
                               ends_turn=True)
        if name == "get_status":
            keys = ("t", "pose", "battery", "payload", "capacity", "tool_state", "active_skill", "last_skill")
            return ToolOutcome(json.dumps({k: state.get(k) for k in keys}))
        if name == "get_tasks":
            return ToolOutcome(json.dumps({"tasks": view.tasks}))
        if name == "query_belief":
            r = p.get("radius")
            if p.get("tree_id") is None and r is None:
                r = self.nearby_radius
            return ToolOutcome(json.dumps(view.query_belief(p.get("tree_id"), r, int(p.get("max_results", 10)))))
        if name == "get_peers":
            return ToolOutcome(json.dumps({"peers": view.peers}))
        if name == "report_to_fleet":
            kind = "help" if p.get("level") == "help" else "thought"
            dec.events.append((kind, -1, {"message": p.get("message", ""), "to": "fleet"}))
            return ToolOutcome(json.dumps({"delivered": True}))
        if name == "done_with_task":
            tid = int(p["task_id"])
            if any(e[1] == tid and e[0] in ("task_done", "task_failed") for e in dec.events):
                return ToolOutcome(f"task {tid} already closed in this turn", is_error=True)
            kind = "task_done" if p.get("outcome") == "success" else "task_failed"
            dec.events.append((kind, tid, {"note": p.get("note", ""), "by": "llm"}))
            view.tasks = [t for t in view.tasks if t["id"] != tid]
            return ToolOutcome(json.dumps({"closed": tid, "outcome": p.get("outcome")}))
        return ToolOutcome(f"tool '{name}' has no handler", is_error=True)

    # ------------------------------------------------------------ apply (main thread)
    def _apply(self, obs: Observation, dec: _Decision) -> bool:
        self._account(obs, dec)
        if dec.skill is not None:
            name, params, task_id = dec.skill
            return self._start_skill(obs, name, params, task_id)
        return False

    def _account(self, obs: Observation, dec: _Decision) -> None:
        """Stats, events (tool_call, thought, task_done/failed, help) and trace of one decision."""
        rec = dec.record
        self.stats["decisions"] += 1
        self.stats["llm_calls"] += rec.llm_calls
        self.stats["malformed_calls"] += rec.malformed
        self.stats["tool_calls"] += rec.tool_calls_total
        self.stats["format_retries"] += rec.format_retries
        self.stats["validator_rejections"] += dec.rejections
        if dec.fallback:
            self.stats["fallbacks"] += 1
            self.stats["fallback_" + dec.fallback] += 1
        if rec.error:
            self.stats["backend_errors"] += 1
        for k, v in rec.usage.items():
            self._usage[k] += v
        if rec.llm_calls:
            self._latencies.append(rec.latency_s)
        self._sim_latencies.append(obs.t - dec.t_request)
        for c in rec.calls:
            self.emit(obs, "tool_call", -1, name=c["name"], input=c["input"], ok=c["ok"],
                      fallback=bool(c.get("fallback")))
        for kind, tid, data in dec.events:
            if kind in ("task_done", "task_failed"):
                self._done_tasks.add(int(tid))
            self.emit(obs, kind, tid, **data)
        if dec.fallback:
            self._notes.append(f"LLM unavailable ({dec.fallback}); autopilot decided instead")
        self.emit(obs, "thought", -1, text=rec.text[:300], latency_s=round(rec.latency_s, 3),
                  tokens=dict(rec.usage), fallback=dec.fallback, backend=self.backend_name)
        self.trace.append({"t": _r(dec.t_request, 2), "t_applied": _r(obs.t, 2), "kind": "decision",
                           "backend": self.backend_name, "model": rec.model, "prompt": dec.state_text,
                           "calls": rec.calls, "text": rec.text, "latency_s": round(rec.latency_s, 4),
                           "usage": dict(rec.usage), "llm_calls": rec.llm_calls,
                           "stop_reasons": rec.stop_reasons, "malformed": rec.malformed,
                           "format_retries": rec.format_retries, "rejections": dec.rejections,
                           "fallback": dec.fallback, "error": rec.error[:300], "trimmed": rec.trimmed})
        if len(self.trace) > self.trace_len:
            del self.trace[:len(self.trace) - self.trace_len]

    # ------------------------------------------------------------ misc
    def _state_events(self, obs: Observation) -> None:
        low = obs.battery < self.low_battery
        if low and not self._flags["low_battery"]:
            self.emit(obs, "low_battery", -1, battery=float(obs.battery))
        if obs.battery > self.low_battery + 0.1:
            self._flags["low_battery"] = False
        elif low:
            self._flags["low_battery"] = True
        full = obs.payload_capacity > 0 and obs.payload >= obs.payload_capacity
        if full and not self._flags["need_unload"]:
            self.emit(obs, "need_unload", -1, payload=int(obs.payload))
        self._flags["need_unload"] = full

    def _update_status(self) -> None:
        s = self._skill_meta["name"] if self._skill_meta else "idle"
        think = " (thinking)" if self._future is not None else ""
        last = self.trace[-1] if self.trace else None
        fb = " [autopilot]" if last and last.get("fallback") else ""
        req = f" (fallback from {self.requested_backend})" if self.unavailable_reason else ""
        self.status_text = f"llm/{self.backend_name}{req}: {s}{think}{fb}"

    def llm_metrics(self) -> dict:
        """Aggregates for benchmarking / sweeps (see agsim.control.llm.bench)."""
        s = self.stats
        lat = np.asarray(self._latencies) if self._latencies else np.zeros(0)
        return {"backend": self.backend_name, "model": getattr(self.backend, "model", ""),
                "requested": self.requested_backend, "unavailable_reason": self.unavailable_reason,
                "decisions": int(s["decisions"]), "llm_calls": int(s["llm_calls"]),
                "tool_calls": int(s["tool_calls"]), "malformed_calls": int(s["malformed_calls"]),
                "malformed_rate": float(s["malformed_calls"] / max(1, s["tool_calls"] + s["malformed_calls"]))
                if s["tool_calls"] + s["malformed_calls"] else 0.0,
                "format_retries": int(s["format_retries"]),
                "validator_rejections": int(s["validator_rejections"]),
                "fallbacks": int(s["fallbacks"]), "backend_errors": int(s["backend_errors"]),
                "latency_mean_s": float(lat.mean()) if lat.size else 0.0,
                "latency_p95_s": float(np.percentile(lat, 95)) if lat.size else 0.0,
                "sim_latency_mean_s": float(np.mean(self._sim_latencies)) if self._sim_latencies else 0.0,
                "skills_started": int(s["skills_started"]),
                "tokens": {k: int(v) for k, v in self._usage.items()}}


_TASK_SKILLS = {"goto": ("goto", "transport"), "scan_tree": ("scout_tree",),
                "pick_visible": ("harvest_tree_side",), "pick_fruit": ("harvest_fruit",),
                "unload": ("unload", "transport"), "recharge": ("recharge",)}


def task_for_call(name: str, params: dict, tasks: list[dict]) -> int:
    """Which open task (dicts from ``task_to_dict``, priority order) a skill call works on:
    pick_fruit -> the task listing that belief id; scan_tree / pick_visible -> the task on
    that tree (and side); other skills -> the first task of a matching kind; -1 if none
    (e.g. an opportunistic unload / recharge / pick, which must not count against a task)."""
    kinds = _TASK_SKILLS.get(name, ())
    cands = [t for t in tasks or [] if t.get("kind") in kinds]
    if not cands:
        return -1
    if name == "pick_fruit":
        b = params.get("belief_id")
        for t in cands:
            if b in (t.get("fruit_ids") or []):
                return int(t["id"])
        return -1
    if name in ("scan_tree", "pick_visible"):
        for t in cands:
            if int(t.get("tree_id", -2)) == int(params.get("tree_id", -1)) and \
                    int(t.get("side", 0)) in (0, int(params.get("side", 0))):
                return int(t["id"])
        return -1
    return int(cands[0]["id"])


def _jsonable(x):
    try:
        json.dumps(x)
        return x
    except TypeError:
        if isinstance(x, dict):
            return {str(k): _jsonable(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_jsonable(v) for v in x]
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        return repr(x)


# QUERY_NAMES re-exported for GUI tooltips
__all__ = ["LLMBrain", "QUERY_NAMES", "task_for_call"]

# registers the hybrid deciders 'llm' and 'vla' (brain: {type: hybrid, decider: llm})
from agsim.control.llm import decider as _decider  # noqa: E402,F401
