"""Tool catalogue for the LLM brain: skill tools mirrored from
``agsim.control.skills.SKILLS`` plus query / reporting tools.

Each tool: ``{"name", "description", "input_schema", "strict": True}`` with a
strict-compatible schema (``schema.strictify``). The unstripped schemas are
returned separately for local validation. The list is sorted (skills by
name, then the fixed query tools) so it is byte-stable across calls and
prompt caching hits.

Skill eligibility for a robot: ``robot.kind in SkillCls.kinds`` and, if the
skill class declares ``requires`` (iterable of capability names such as
'harvest', 'scout', 'transport', 'fly'), all of them in
``spec.capabilities``.
"""
from __future__ import annotations

from typing import Any

from agsim.control.llm.schema import strictify

QUERY_TOOLS: list[dict] = [
    {"name": "get_status",
     "description": "Return this robot's current estimated pose, battery (0..1 state of charge), "
                    "payload/capacity, active skill and last skill result.",
     "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False}},
    {"name": "get_tasks",
     "description": "Return the full list of tasks the fleet coordinator assigned to this robot "
                    "(id, kind, tree_id, side, target [x,y,z] m, fruit_ids, remaining_fruit).",
     "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False}},
    {"name": "query_belief",
     "description": "Query the fleet-shared fruit belief map for not-yet-picked fruit, nearest first. "
                    "Filter by tree_id and/or radius (metres, horizontal distance from this robot). "
                    "Returns {count, fruits:[{id (belief_id for pick_fruit), pos, status, ripeness, "
                    "tree_id, dist}]}.",
     "input_schema": {"type": "object",
                      "properties": {"tree_id": {"type": "integer", "description": "Only fruit on this tree."},
                                     "radius": {"type": "number", "description": "Search radius in m."},
                                     "max_results": {"type": "integer", "description": "Default 10, max 50."}},
                      "required": [], "additionalProperties": False}},
    {"name": "get_peers",
     "description": "Return other robots this robot can currently communicate with: id, kind, "
                    "estimated position [x,y], status text.",
     "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False}},
    {"name": "report_to_fleet",
     "description": "Send a short message to the fleet coordinator. level 'help' requests assistance "
                    "(e.g. blocked, cannot reach fruit); 'info' is informational.",
     "input_schema": {"type": "object",
                      "properties": {"message": {"type": "string"},
                                     "level": {"type": "string", "enum": ["info", "help"]}},
                      "required": ["message", "level"], "additionalProperties": False}},
    {"name": "done_with_task",
     "description": "Declare an assigned task finished. outcome 'success' when its work is complete, "
                    "'failure' when it cannot be completed (the coordinator may reassign it).",
     "input_schema": {"type": "object",
                      "properties": {"task_id": {"type": "integer"},
                                     "outcome": {"type": "string", "enum": ["success", "failure"]},
                                     "note": {"type": "string"}},
                      "required": ["task_id", "outcome"], "additionalProperties": False}},
]
QUERY_NAMES = frozenset(t["name"] for t in QUERY_TOOLS)


def load_skills() -> dict:
    """``agsim.control.skills.SKILLS`` or {} if the module is unavailable."""
    try:
        from agsim.control.skills import SKILLS
        return dict(SKILLS)
    except ImportError:
        return {}


def skill_allowed(cls: Any, kind: str, capabilities) -> tuple[bool, str]:
    kinds = tuple(getattr(cls, "kinds", ()) or ())
    if kinds and kind not in kinds:
        return False, f"skill '{getattr(cls, 'name', '?')}' is not available for robot kind '{kind}' (allowed: {list(kinds)})"
    req = tuple(getattr(cls, "requires", ()) or ())
    missing = [r for r in req if r not in set(capabilities or ())]
    if missing:
        return False, f"skill '{getattr(cls, 'name', '?')}' requires capabilities {missing}"
    return True, ""


def build_tools(kind: str, capabilities, skills: dict | None = None,
                include_queries: bool = True) -> tuple[list[dict], dict[str, dict], set[str]]:
    """-> (tools for the API, original schemas by name, skill tool names)."""
    skills = load_skills() if skills is None else skills
    tools, originals, names = [], {}, set()
    for name in sorted(skills):
        cls = skills[name]
        ok, _ = skill_allowed(cls, kind, capabilities)
        if not ok or name in QUERY_NAMES:
            continue
        schema = dict(getattr(cls, "params_schema", None) or {"type": "object", "properties": {}})
        originals[name] = schema
        desc = (getattr(cls, "description", "") or "").strip() or f"Run the '{name}' skill."
        tools.append({"name": name, "description": "[ACTION SKILL] " + desc,
                      "input_schema": strictify(schema), "strict": True})
        names.add(name)
    if include_queries:
        for q in QUERY_TOOLS:
            originals[q["name"]] = q["input_schema"]
            tools.append({"name": q["name"], "description": q["description"],
                          "input_schema": strictify(q["input_schema"]), "strict": True})
    return tools, originals, names
