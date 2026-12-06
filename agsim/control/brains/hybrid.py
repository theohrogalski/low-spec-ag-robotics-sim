"""Hybrid brain: pluggable high-level decider + classical skills. OWNER: control-classical.

``brain: {type: hybrid, decider: fsm}`` (default) or ``decider: bt`` or
``decider: {type: <name>, ...cfg}`` or ``decider: "my.module:MyDecider"``.

How to plug in a planner (LLM / VLA / learned):

1. Implement the :class:`agsim.control.executive.Decider` protocol::

       class MyDecider(LatchedDecider):          # LatchedDecider: choose() only when idle
           def choose(self, obs, mem):            # -> SkillCall | None (None = still thinking / idle)
               return SkillCall.make("pick_fruit", {"belief_id": 7}, task_id=obs.tasks[0].id)

   ``decide(obs, mem)`` (BaseDecider) is called every control tick and must
   return the call that should run; returning a different call pre-empts
   the running skill (except while it holds a fruit). ``on_result(call,
   status, result, obs, mem)`` reports completion ('success' | 'failure' |
   'preempted') with the skill's result dict.
2. Register it: ``@register_decider("my_planner")`` (or give a dotted path).
3. Skill names / params / JSON schemas: ``agsim.control.skills.tool_specs(spec)``.
   Task bookkeeping (task_done / task_failed / fruit_picked events) is done by
   the executive for calls carrying a ``task_id >= 0`` and ``tag='task'``; the
   decider can use ``executive.next_task_call(obs, mem)`` to get the
   classical default for the current task.
"""
from __future__ import annotations

import importlib

from agsim.control.executive import SkillBrain
from agsim.core.registry import register

DECIDERS: dict = {}


def register_decider(name):
    def deco(cls):
        DECIDERS[name] = cls
        return cls
    return deco


def _builtin():
    from agsim.control.brains.bt import BTDecider
    from agsim.control.brains.fsm import FSMDecider
    DECIDERS.setdefault("fsm", FSMDecider)
    DECIDERS.setdefault("bt", BTDecider)


def build_decider(spec, base_cfg: dict | None = None):
    _builtin()
    if spec is None:
        spec = "fsm"
    if not isinstance(spec, (str, dict)):
        return spec                       # already an instance
    cfg = dict(base_cfg or {})
    if isinstance(spec, dict):
        cfg.update({k: v for k, v in spec.items() if k != "type"})
        name = spec["type"]
    else:
        name = spec
    if name in DECIDERS:
        cls = DECIDERS[name]
    elif ":" in name:
        mod, attr = name.split(":", 1)
        cls = getattr(importlib.import_module(mod), attr)
    else:
        raise KeyError(f"unknown decider {name!r}; known: {sorted(DECIDERS)} or 'module:Class'")
    return cls(cfg)


@register("brain", "hybrid")
class HybridBrain(SkillBrain):
    """Planner-agnostic shell: ``cfg['decider']`` chooses skills, skills act."""

    def make_decider(self):
        return build_decider(self.cfg.get("decider", "fsm"), self.cfg)

    def set_decider(self, decider) -> None:
        """Hot-swap the high-level decider (keeps memory & running skill)."""
        self.decider = build_decider(decider, self.cfg)
