"""Finite-state-machine brain (``brain: {type: fsm}``). OWNER: control-classical.

Task-driven: the coordinator's task queue (``obs.tasks``) is executed in order
through the skill library; scout tasks -> scan_tree, harvest tasks ->
pick_fruit / pick_visible, goto/unload/recharge/transport tasks -> the
matching skills.  Explicit states and guarded transitions (checked every
tick, top to bottom)::

    any        --low_battery & station known & no recent recharge failure--> RECHARGE
    RECHARGE   --soc >= recharge_soc (latch released) or recharge failed----> IDLE
    IDLE/TASK/SCOUT --payload full & bin known & no recent unload failure---> UNLOAD
    UNLOAD     --payload no longer full or unload failed-------------------> IDLE
    IDLE       --task queued------------------------------------------------> TASK
    TASK       --task finished / withdrawn by coordinator-------------------> IDLE
    IDLE       --pure scout, no task for auto_scout_delay s----------------> SCOUT (auto scan of next tree side)
    IDLE       --idle_home_after s without work (cfg, default off)----------> HOME (return_home)

A running pick that already holds a fruit is never pre-empted (it stows
first).  Events (task_done, task_failed, fruit_picked, fruit_lost,
need_unload, low_battery) are emitted by the shared executive
(:mod:`agsim.control.executive`).
"""
from __future__ import annotations

from agsim.control.executive import (
    BaseDecider, SkillBrain, SkillCall, auto_scout_call, can_recharge, can_unload, next_task_call,
    payload_full,
)
from agsim.core.registry import register

IDLE, TASK, UNLOAD, RECHARGE, SCOUT, HOME = "IDLE", "TASK", "UNLOAD", "RECHARGE", "SCOUT", "HOME"


class FSMDecider(BaseDecider):
    name = "fsm"

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.state = IDLE
        self.idle_home_after = self.cfg.get("idle_home_after", None)
        self.history: list = []          # (t, from, to)

    def reset(self, obs, mem):
        self.state = IDLE

    def _go(self, obs, s):
        if s != self.state:
            self.history.append((obs.t, self.state, s))
            self.state = s

    def decide(self, obs, mem):
        s = self.state
        # ---- global / priority transitions
        if s != RECHARGE and mem.low_battery and can_recharge(obs, mem):
            self._go(obs, RECHARGE)
        elif s == RECHARGE and (not mem.low_battery or not can_recharge(obs, mem)):
            self._go(obs, IDLE)
        if self.state in (IDLE, TASK, SCOUT, HOME) and payload_full(obs) and can_unload(obs, mem):
            self._go(obs, UNLOAD)
        elif self.state == UNLOAD and (not payload_full(obs) or not can_unload(obs, mem)):
            self._go(obs, IDLE)
        # ---- work selection
        task_call = next_task_call(obs, mem)
        if self.state in (TASK, SCOUT, HOME, IDLE):
            if task_call is not None:
                self._go(obs, TASK)
            elif self.state == TASK:
                self._go(obs, IDLE)
        if self.state in (IDLE, SCOUT):
            sc = auto_scout_call(obs, mem, self.cfg)
            self._go(obs, SCOUT if sc is not None else IDLE)
        if self.state in (IDLE, HOME) and self.idle_home_after is not None and mem.home is not None:
            if mem.last is not None and str(mem.last["call"]).startswith("return_home") and \
                    mem.last["status"] == "success" and self.state == HOME:
                pass
            elif obs.t - mem.idle_since > float(self.idle_home_after):
                self._go(obs, HOME)
        # ---- output
        self.status_text = self.state
        s = self.state
        if s == RECHARGE:
            return SkillCall.make("recharge", {}, -1, "recharge")
        if s == UNLOAD:
            return SkillCall.make("unload", {}, -1, "unload")
        if s == TASK:
            return task_call
        if s == SCOUT:
            return auto_scout_call(obs, mem, self.cfg)
        if s == HOME:
            return SkillCall.make("return_home", {}, -1, "home")
        return None

    def on_result(self, call, status, result, obs, mem):
        if call is not None and call.tag == "home":
            self._go(obs, IDLE)
            mem.idle_since = float("inf")      # stay parked until new work arrives


@register("brain", "fsm")
class FSMBrain(SkillBrain):
    """Classical task-driven FSM over the skill library (see module docstring)."""

    def make_decider(self):
        return FSMDecider(self.cfg)
