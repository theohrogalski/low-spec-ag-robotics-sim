"""Skill executive shared by the classical brains (fsm, bt, mpc, hybrid).
OWNER: control-classical.

Split of responsibilities::

    Decider.decide(obs, mem) -> SkillCall | None      "what should run now"
    SkillBrain.act(obs)                               runs it: starts / ticks / pre-empts skills,
                                                      turns results into BrainEvents, keeps memory

* The decider is called **every control tick** and returns the SkillCall that
  should be running.  Returning a call equal (name + params + task_id) to the
  running one keeps it running; a different call pre-empts it (unless the
  running skill holds a fruit -> it finishes first); ``None`` means idle
  (hold position).
* Shared monitors (identical for every decider) emit ``low_battery`` and
  ``need_unload`` once per episode (latched with hysteresis).
* Task bookkeeping: ``plan_for_task`` expands a coordinator Task into a list of
  SkillCalls; ``mem.progress[task_id]`` counts finished steps; when all steps
  finished the executive emits ``task_done`` (or ``task_failed`` when the task
  could not be done) and records the id in ``mem.finished``.

Events: task_done | task_failed (data: reason, results) | fruit_picked
(belief_id, fruit_id) | fruit_lost (belief_id, reason) | need_unload | low_battery.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from agsim.control.base import Brain, Observation, SkillStatus
from agsim.control.skills import SKILLS, SkillParamError, SkillUnavailable, is_drone, make_skill
from agsim.core.types import Pose, Task, Twist
from agsim.robots.base import Command

DONE_STATUSES = ("done", "failed", "cancelled")


@dataclass(frozen=True)
class SkillCall:
    name: str
    params: tuple = ()           # sorted (key, value) pairs (hashable); use .kw for a dict
    task_id: int = -1
    tag: str = "task"            # task | unload | recharge | home | idle | scout

    @staticmethod
    def make(name: str, params: dict | None = None, task_id: int = -1, tag: str = "task") -> "SkillCall":
        p = tuple(sorted((k, _plain(v)) for k, v in (params or {}).items()))
        return SkillCall(name, p, int(task_id), tag)

    @property
    def kw(self) -> dict:
        return dict(self.params)

    def __str__(self) -> str:
        return f"{self.name}({', '.join(f'{k}={v}' for k, v in self.params)})"


def _plain(v):
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


@dataclass
class BrainMemory:
    home: Pose | None = None
    finished: set = field(default_factory=set)          # task ids done/failed by us
    progress: dict = field(default_factory=dict)        # task id -> steps finished
    results: dict = field(default_factory=dict)         # task id -> list of results
    low_battery: bool = False
    need_unload: bool = False
    unload_fail_t: float = -1e9
    recharge_fail_t: float = -1e9
    idle_since: float = 0.0
    scouted: set = field(default_factory=set)           # (tree_id, side) auto-scouted
    last: dict | None = None                            # last finished call info
    t: float = 0.0


# ------------------------------------------------------------------ task expansion
def plan_for_task(task: Task, spec) -> list[SkillCall]:
    """Coordinator task -> ordered skill calls (shared by every decider).

    scout_tree        scan_tree(tree, side) for side in (task.side,) or (+1, -1) if side == 0
    harvest_fruit     pick_fruit(b) for b in task.fruit_ids (belief ids)
    harvest_tree_side pick_visible(tree, side, max_fruits = meta.max_fruits | len(fruit_ids) | 20)
    goto              goto(target x, y[, z for drones])
    recharge          recharge(station_id = meta.station_id?)
    unload            unload(bin_id = meta.bin_id?)
    transport         goto(target) then unload(bin_id?)
    """
    k, tid = task.kind, task.id
    tgt = np.asarray(task.target, float).ravel()
    drone = is_drone(spec)
    meta = task.meta or {}

    def goto_call():
        p = {"x": float(tgt[0]), "y": float(tgt[1])}
        if drone and tgt.size > 2 and tgt[2] > 0.3:
            p["z"] = float(tgt[2])
        return SkillCall.make("goto", p, tid)

    if k == "scout_tree":
        sides = (int(task.side),) if task.side in (1, -1) else (1, -1)
        return [SkillCall.make("scan_tree", {"tree_id": int(task.tree_id), "side": s}, tid) for s in sides]
    if k == "harvest_fruit":
        return [SkillCall.make("pick_fruit", {"belief_id": int(b)}, tid) for b in task.fruit_ids]
    if k == "harvest_tree_side":
        n = int(meta.get("max_fruits", len(task.fruit_ids) or 20))
        side = int(task.side) if task.side in (1, -1) else 1
        return [SkillCall.make("pick_visible", {"tree_id": int(task.tree_id), "side": side,
                                                "max_fruits": max(1, min(n, 100))}, tid)]
    if k == "goto":
        return [goto_call()]
    if k == "recharge":
        p = {"station_id": int(meta["station_id"])} if "station_id" in meta else {}
        return [SkillCall.make("recharge", p, tid)]
    if k == "unload":
        p = {"bin_id": int(meta["bin_id"])} if "bin_id" in meta else {}
        return [SkillCall.make("unload", p, tid)]
    if k == "transport":
        p = {"bin_id": int(meta["bin_id"])} if "bin_id" in meta else {}
        return [goto_call(), SkillCall.make("unload", p, tid)]
    return []


# ------------------------------------------------------------------ shared conditions
def active_task(obs: Observation, mem: BrainMemory) -> Task | None:
    for t in obs.tasks or []:
        if t.id in mem.finished or t.status in DONE_STATUSES:
            continue
        if t.assigned_to not in (None, obs.robot_id):
            continue
        return t
    return None


def next_task_call(obs: Observation, mem: BrainMemory) -> SkillCall | None:
    t = active_task(obs, mem)
    if t is None:
        return None
    steps = plan_for_task(t, obs.spec)
    i = mem.progress.get(t.id, 0)
    return steps[i] if i < len(steps) else None


def has_stations(obs) -> bool:
    return bool((obs.prior_map or {}).get("charging"))


def has_bins(obs) -> bool:
    return bool((obs.prior_map or {}).get("bins"))


def payload_full(obs) -> bool:
    cap = int(obs.payload_capacity)
    return cap > 0 and int(obs.payload) >= cap


def can_unload(obs, mem, cooldown: float = 30.0) -> bool:
    return has_bins(obs) and obs.t - mem.unload_fail_t > cooldown and "unload" in SKILLS


def can_recharge(obs, mem, cooldown: float = 30.0) -> bool:
    return has_stations(obs) and obs.t - mem.recharge_fail_t > cooldown


def auto_scout_call(obs: Observation, mem: BrainMemory, cfg: dict) -> SkillCall | None:
    """Self-generated scouting for pure scouts (capability 'scout', no 'harvest')
    when the coordinator gave nothing for ``auto_scout_delay`` s: visit tree
    sides in prior-map order (serpentine per row)."""
    spec = obs.spec
    if not cfg.get("auto_scout", True) or spec is None:
        return None
    caps = spec.capabilities or ()
    if "scout" not in caps or "harvest" in caps:
        return None
    if obs.t - mem.idle_since < float(cfg.get("auto_scout_delay", 5.0)):
        return None
    trees = (obs.prior_map or {}).get("trees") or []
    for tr in trees:
        tid = int(tr["id"] if isinstance(tr, dict) else tr.id)
        for side in (1, -1):
            if (tid, side) not in mem.scouted:
                return SkillCall.make("scan_tree", {"tree_id": tid, "side": side}, -1, "scout")
    return None


def idle_call(obs) -> SkillCall:
    return SkillCall.make("hover_or_wait", {"seconds": 1.0}, -1, "idle")


# ------------------------------------------------------------------ decider protocol
class Decider(Protocol):
    def reset(self, obs: Observation, mem: BrainMemory) -> None: ...

    def decide(self, obs: Observation, mem: BrainMemory) -> SkillCall | None: ...

    def on_result(self, call: SkillCall, status: str, result: dict, obs: Observation, mem: BrainMemory) -> None: ...


class BaseDecider:
    name = "base"
    status_text = ""

    def __init__(self, cfg: dict | None = None):
        self.cfg = dict(cfg or {})

    def reset(self, obs, mem) -> None:
        pass

    def decide(self, obs, mem):            # pragma: no cover
        raise NotImplementedError

    def on_result(self, call, status, result, obs, mem) -> None:
        pass


class LatchedDecider(BaseDecider):
    """Helper for slow / asynchronous deciders (LLM, VLA planners):
    ``choose(obs, mem)`` is called only when nothing is running (or after a
    result); its answer is latched until that skill finishes.  ``choose`` may
    return None while still thinking (robot holds)."""

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self._latched: SkillCall | None = None

    def choose(self, obs, mem) -> SkillCall | None:      # pragma: no cover
        raise NotImplementedError

    def decide(self, obs, mem):
        if self._latched is None:
            self._latched = self.choose(obs, mem)
        return self._latched

    def on_result(self, call, status, result, obs, mem):
        if call == self._latched:
            self._latched = None


# ------------------------------------------------------------------ the shell
class SkillBrain(Brain):
    """Brain shell: decider + skill executor (see module docstring).

    cfg keys: control_hz, low_battery (0.2), recharge_soc (0.95),
    auto_scout (True), auto_scout_delay (5 s), skill_ctx (dict merged into
    each skill's ctx, e.g. {'tracker': 'mppi'}).
    Extra constructor args: ``skills`` (override library, used by tests),
    ``decider`` (object implementing :class:`Decider`).
    """

    def __init__(self, cfg: dict, robot_id: str = "", spec=None, skills: dict | None = None,
                 decider=None):
        super().__init__(cfg, robot_id, spec)
        self.skills = dict(skills) if skills is not None else dict(SKILLS)
        self.decider = decider if decider is not None else self.make_decider()
        self.mem = BrainMemory()
        self.current = None              # running skill instance
        self.current_call: SkillCall | None = None
        self.started_log: list[tuple] = []   # (t, str(call)) for tests / GUI
        self._reset_done = False
        self.low_soc = float(cfg.get("low_battery", 0.2))
        self.ok_soc = float(cfg.get("recharge_soc", 0.95))

    def make_decider(self):                 # overridden by subclasses
        from agsim.control.brains.fsm import FSMDecider
        return FSMDecider(self.cfg)

    # ---------------------------------------------------------------- lifecycle
    def reset(self, obs: Observation) -> None:
        self.mem = BrainMemory(home=obs.pose_est.copy(), idle_since=obs.t, t=obs.t)
        self.current = None
        self.current_call = None
        self.decider.reset(obs, self.mem)
        self._reset_done = True

    def close(self) -> None:
        c = getattr(self.decider, "close", None)          # e.g. LLM decider worker thread / backend
        if c is not None:
            c()

    def skill_ctx(self) -> dict:
        ctx = dict(self.cfg.get("skill_ctx", {}) or {})
        ctx["home"] = self.mem.home
        ctx.setdefault("recharge_soc", self.ok_soc)
        return ctx

    def _monitors(self, obs):
        m = self.mem
        if not m.low_battery and obs.battery < self.low_soc:
            m.low_battery = True
            self.emit(obs, "low_battery", soc=float(obs.battery))
        elif m.low_battery and obs.battery >= self.ok_soc - 1e-6:
            m.low_battery = False
        full = payload_full(obs)
        if full and not m.need_unload:
            m.need_unload = True
            self.emit(obs, "need_unload", payload=int(obs.payload))
        elif not full and int(obs.payload) == 0:
            m.need_unload = False

    def _non_preemptible(self, obs) -> bool:
        sk = self.current
        if sk is None:
            return False
        if getattr(sk, "holding_fruit_phase", False):
            return True
        return obs.tool_state == "holding" and self.current_call.name in ("pick_fruit", "pick_visible")

    def act(self, obs: Observation) -> Command:
        if not self._reset_done:
            self.reset(obs)
        self.mem.t = obs.t
        self._monitors(obs)
        want = self.decider.decide(obs, self.mem)
        pend = getattr(self.decider, "pending_events", None)   # planner events (LLM thoughts, tool calls)
        if pend:
            for kind, tid, data in pend:
                self.emit(obs, kind, tid, **data)
            pend.clear()
        if self.current is not None and want != self.current_call and not self._non_preemptible(obs):
            self._halt(obs)
        if self.current is None and want is not None:
            self._start(obs, want)
        if self.current is None:
            self.status_text = "idle"
            return self._idle_cmd(obs)
        try:
            cmd = self.current.tick(obs)
        except Exception as e:  # noqa: BLE001 - a crashing skill must not kill the sim
            self.current.status = SkillStatus.FAILURE
            self.current.result = {"reason": f"exception: {type(e).__name__}: {e}"}
            cmd = self._idle_cmd(obs)
        self.status_text = f"{self.decider.status_text} {self.current_call} [{getattr(self.current, 'phase', '')}]"
        self._drain_fruit_results(obs)
        if self.current.status != SkillStatus.RUNNING:
            self._finish(obs)
        return cmd

    def _idle_cmd(self, obs):
        if is_drone(obs.spec):
            from agsim.control.skills import HoverOrWaitSkill
            if not hasattr(self, "_idle_hold") or self._idle_hold is None:
                self._idle_hold = HoverOrWaitSkill(seconds=1e3)
            return self._idle_hold.hold(obs)
        return Command(twist=Twist())

    def _start(self, obs, call: SkillCall):
        self._idle_hold = None
        try:
            sk = make_skill(call.name, call.kw, spec=obs.spec, ctx=self.skill_ctx(), skills=self.skills)
        except (KeyError, SkillParamError, SkillUnavailable) as e:
            self._record(obs, call, SkillStatus.FAILURE, {"reason": "invalid", "detail": str(e)})
            return
        self.current, self.current_call = sk, call
        self.started_log.append((round(float(obs.t), 3), str(call), call.task_id, call.tag))
        self.trace.append({"t": obs.t, "start": str(call), "task": call.task_id})
        if len(self.trace) > 200:
            del self.trace[:100]
        sk.start(obs)
        if sk.status != SkillStatus.RUNNING:
            self._finish(obs)

    def _drain_fruit_results(self, obs):
        """Composite skills (pick_visible) report each finished pick at once, so
        fruit_picked / fruit_lost events are timely and survive pre-emption/timeouts."""
        sk = self.current
        fr = getattr(sk, "fruit_results", None) if sk is not None else None
        if fr:
            for res in fr:
                self._fruit_event(obs, self.current_call.task_id, res)
            fr.clear()
            sk._fruit_events_drained = True

    def _halt(self, obs):
        self._drain_fruit_results(obs)
        sk, call = self.current, self.current_call
        try:
            sk.halt(obs)
        except Exception:  # noqa: BLE001
            pass
        self.trace.append({"t": obs.t, "halt": str(call)})
        self.current, self.current_call = None, None
        self.decider.on_result(call, "preempted", {"reason": "preempted"}, obs, self.mem)

    def _finish(self, obs):
        sk, call = self.current, self.current_call
        self.current, self.current_call = None, None
        self._last_drained = bool(getattr(sk, "_fruit_events_drained", False))
        self._record(obs, call, sk.status, dict(sk.result))
        self._last_drained = False

    # ---------------------------------------------------------------- results -> events
    def _record(self, obs, call: SkillCall, status: str, res: dict):
        m = self.mem
        m.last = {"call": str(call), "status": status, "result": res, "t": obs.t}
        m.idle_since = obs.t
        self.trace.append({"t": obs.t, "end": str(call), "status": status, "reason": res.get("reason")})
        ok = status == SkillStatus.SUCCESS
        # fruit events
        if call.name == "pick_fruit":
            self._fruit_event(obs, call.task_id, res)
        elif call.name == "pick_visible" and not getattr(self, "_last_drained", False):
            for bid, reason in res.get("details", []):
                self._fruit_event(obs, call.task_id, {"picked": reason == "ok", "belief_id": bid, "reason": reason})
        if call.tag == "unload" and not ok:
            m.unload_fail_t = obs.t
        if call.tag == "recharge" and not ok:
            m.recharge_fail_t = obs.t
        if call.tag == "scout":
            p = call.kw
            m.scouted.add((p["tree_id"], p["side"]))
        if call.tag == "task" and call.task_id >= 0:
            tid = call.task_id
            m.results.setdefault(tid, []).append({"skill": call.name, "status": status, **_jsonable(res)})
            task = next((t for t in obs.tasks or [] if t.id == tid), None)
            n_steps = len(plan_for_task(task, obs.spec)) if task is not None else 0
            m.progress[tid] = m.progress.get(tid, 0) + 1
            step_is_pick = call.name in ("pick_fruit",)
            if not ok and not step_is_pick:
                m.finished.add(tid)
                self.emit(obs, "task_failed", tid, reason=res.get("reason", "failure"), results=m.results[tid])
            elif m.progress[tid] >= n_steps:
                m.finished.add(tid)
                rs = m.results[tid]
                if call.name == "pick_fruit" and not any(r.get("picked") for r in rs):
                    self.emit(obs, "task_failed", tid, reason=res.get("reason", "failure"), results=rs)
                else:
                    self.emit(obs, "task_done", tid, results=rs)
        self.decider.on_result(call, status, res, obs, m)

    def _fruit_event(self, obs, tid, res):
        if res.get("picked"):
            self.emit(obs, "fruit_picked", tid, belief_id=int(res.get("belief_id", -1)),
                      fruit_id=int(res.get("fruit_id", -1)))
        elif res.get("reason") in ("slipped", "knocked_off", "missing"):
            self.emit(obs, "fruit_lost", tid, belief_id=int(res.get("belief_id", -1)), reason=res.get("reason"))


def _jsonable(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            v = v.tolist()
        elif isinstance(v, (np.floating, np.integer)):
            v = v.item()
        elif isinstance(v, Pose):
            v = [v.x, v.y, v.z]
        try:
            json.dumps(v)
        except TypeError:
            v = str(v)
        out[k] = v
    return out
