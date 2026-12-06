"""Behaviour-tree brain (``brain: {type: bt, tree: <spec>}``). OWNER: control-classical.

A small reactive BT library:

* ``Sequence``  ticks children left->right; FAILURE/RUNNING of a child stops it.
* ``Fallback``  (selector) ticks children until one returns SUCCESS/RUNNING.
* ``Inverter``  decorator.
* ``Condition`` leaf: named predicate ``f(obs, mem) -> bool`` from ``CONDITIONS``.
* ``Action``    leaf: named skill-call builder ``f(obs, mem) -> SkillCall | None``
  from ``ACTIONS``. When it yields a call the leaf *requests* that skill
  (blackboard ``want``) and returns RUNNING (the executive runs the skill and
  advances task progress on completion); when it yields None it returns
  FAILURE (nothing to do). ``idle`` returns SUCCESS with no request.

The tree is re-ticked from the root every control step (reactive), so higher
priority branches pre-empt lower ones exactly like the FSM's guarded
transitions.  Trees are plain dicts / YAML::

    fallback:
      - sequence: [{condition: battery_low}, {condition: can_recharge}, {action: recharge}]
      - sequence: [{condition: payload_full}, {condition: can_unload}, {action: unload}]
      - action: do_task
      - action: auto_scout
      - action: idle

Custom leaves: ``register_condition(name)(fn)`` / ``register_action(name)(fn)``.
"""
from __future__ import annotations

from agsim.control.executive import (
    BaseDecider, SkillBrain, SkillCall, auto_scout_call, can_recharge, can_unload, next_task_call,
    payload_full,
)
from agsim.core.registry import register

SUCCESS, FAILURE, RUNNING = "success", "failure", "running"

CONDITIONS: dict = {}
ACTIONS: dict = {}


def register_condition(name):
    def deco(fn):
        CONDITIONS[name] = fn
        return fn
    return deco


def register_action(name):
    def deco(fn):
        ACTIONS[name] = fn
        return fn
    return deco


register_condition("battery_low")(lambda obs, mem: bool(mem.low_battery))
register_condition("can_recharge")(lambda obs, mem: can_recharge(obs, mem))
register_condition("payload_full")(lambda obs, mem: payload_full(obs))
register_condition("can_unload")(lambda obs, mem: can_unload(obs, mem))
register_condition("has_task")(lambda obs, mem: next_task_call(obs, mem) is not None)
register_condition("holding")(lambda obs, mem: obs.tool_state == "holding" or int(obs.held_fruit) >= 0)

register_action("recharge")(lambda obs, mem: SkillCall.make("recharge", {}, -1, "recharge"))
register_action("unload")(lambda obs, mem: SkillCall.make("unload", {}, -1, "unload"))
register_action("do_task")(lambda obs, mem: next_task_call(obs, mem))
register_action("return_home")(lambda obs, mem: SkillCall.make("return_home", {}, -1, "home"))
register_action("hover")(lambda obs, mem: SkillCall.make("hover_or_wait", {"seconds": 1.0}, -1, "idle"))


class Blackboard:
    def __init__(self, obs, mem, cfg):
        self.obs, self.mem, self.cfg = obs, mem, cfg
        self.want: SkillCall | None = None
        self.path: list[str] = []


class Node:
    label = "node"

    def tick(self, bb: Blackboard) -> str:          # pragma: no cover
        raise NotImplementedError


class Sequence(Node):
    def __init__(self, children, label="sequence"):
        self.children, self.label = list(children), label

    def tick(self, bb):
        for c in self.children:
            s = c.tick(bb)
            if s != SUCCESS:
                return s
        return SUCCESS


class Fallback(Node):
    def __init__(self, children, label="fallback"):
        self.children, self.label = list(children), label

    def tick(self, bb):
        for c in self.children:
            s = c.tick(bb)
            if s != FAILURE:
                return s
        return FAILURE


class Inverter(Node):
    def __init__(self, child):
        self.child = child
        self.label = "not " + child.label

    def tick(self, bb):
        s = self.child.tick(bb)
        return {SUCCESS: FAILURE, FAILURE: SUCCESS}.get(s, s)


class Condition(Node):
    def __init__(self, name):
        if name not in CONDITIONS:
            raise KeyError(f"unknown BT condition {name!r}; known: {sorted(CONDITIONS)}")
        self.fn, self.label = CONDITIONS[name], name

    def tick(self, bb):
        return SUCCESS if self.fn(bb.obs, bb.mem) else FAILURE


class Action(Node):
    def __init__(self, name):
        if name not in ACTIONS and name not in ("idle", "auto_scout"):
            raise KeyError(f"unknown BT action {name!r}; known: {sorted(ACTIONS) + ['idle', 'auto_scout']}")
        self.name = self.label = name

    def tick(self, bb):
        if self.name == "idle":
            bb.path.append("idle")
            return SUCCESS
        if self.name == "auto_scout":
            call = auto_scout_call(bb.obs, bb.mem, bb.cfg)
        else:
            call = ACTIONS[self.name](bb.obs, bb.mem)
        if call is None:
            return FAILURE
        bb.want = call
        bb.path.append(self.name)
        return RUNNING


def build_tree(spec) -> Node:
    """Build a tree from a dict/list spec (see module docstring) or YAML string."""
    if isinstance(spec, str):
        import yaml
        spec = yaml.safe_load(spec)
    if isinstance(spec, Node):
        return spec
    if not isinstance(spec, dict) or len(spec) != 1:
        raise ValueError(f"BT node spec must be a single-key dict, got {spec!r}")
    (k, v), = spec.items()
    if k in ("sequence", "fallback", "selector"):
        kids = [build_tree(c) for c in v]
        return Sequence(kids) if k == "sequence" else Fallback(kids)
    if k == "not":
        return Inverter(build_tree(v))
    if k == "condition":
        return Condition(v)
    if k == "action":
        return Action(v)
    raise ValueError(f"unknown BT node type {k!r}")


DEFAULT_TREE = {"fallback": [
    {"sequence": [{"condition": "battery_low"}, {"condition": "can_recharge"}, {"action": "recharge"}]},
    {"sequence": [{"condition": "payload_full"}, {"condition": "can_unload"}, {"action": "unload"}]},
    {"action": "do_task"},
    {"action": "auto_scout"},
    {"action": "idle"},
]}


class BTDecider(BaseDecider):
    name = "bt"

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.root = build_tree(self.cfg.get("tree", DEFAULT_TREE))
        self.last_status = FAILURE

    def decide(self, obs, mem):
        bb = Blackboard(obs, mem, self.cfg)
        self.last_status = self.root.tick(bb)
        self.status_text = "BT:" + ">".join(bb.path)
        return bb.want


@register("brain", "bt")
class BTBrain(SkillBrain):
    """Behaviour-tree brain; cfg ``tree`` = dict/YAML spec (default DEFAULT_TREE)."""

    def make_decider(self):
        return BTDecider(self.cfg)
