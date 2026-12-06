"""Skill catalog contract: names/params exactly per ARCHITECTURE.md, strict
JSON schemas (LLM tools), validation, capability filtering, info hygiene."""
import inspect

import jsonschema
import pytest

from fakes import make_spec
from agsim.control import skills as S
from agsim.control.skills import SKILLS, SkillParamError, SkillUnavailable, make_skill, tool_specs, validate_params

CATALOG = {
    "goto": ({"x", "y", "z", "yaw", "speed"}, {"x", "y"}),
    "scan_tree": ({"tree_id", "side"}, {"tree_id", "side"}),
    "pick_fruit": ({"belief_id"}, {"belief_id"}),
    "pick_visible": ({"tree_id", "side", "max_fruits"}, {"tree_id", "side", "max_fruits"}),
    "unload": ({"bin_id"}, set()),
    "recharge": ({"station_id"}, set()),
    "hover_or_wait": ({"seconds"}, {"seconds"}),
    "return_home": (set(), set()),
}


def test_catalog_exact():
    assert set(SKILLS) == set(CATALOG)
    for name, cls in SKILLS.items():
        props, req = CATALOG[name]
        sch = cls.params_schema
        assert cls.name == name
        jsonschema.Draft7Validator.check_schema(sch)
        assert sch["type"] == "object" and sch["additionalProperties"] is False
        assert set(sch["properties"]) == props and set(sch["required"]) == req
        assert len(cls.description) > 60
        assert set(cls.kinds) <= {"drone", "tank", "small_4w", "large_4w"}


def test_validate_params_agrees_with_jsonschema():
    cases = [("goto", {"x": 1, "y": 2.5}), ("goto", {"x": 1}), ("goto", {"x": 1, "y": 2, "w": 3}),
             ("goto", {"x": "1", "y": 2}), ("goto", {"x": 1, "y": 2, "speed": 0}), ("scan_tree", {"tree_id": 3, "side": 0}),
             ("scan_tree", {"tree_id": 3, "side": -1}), ("pick_fruit", {"belief_id": True}),
             ("pick_fruit", {"belief_id": 4}), ("hover_or_wait", {"seconds": -1}), ("return_home", {}),
             ("pick_visible", {"tree_id": 1, "side": 1, "max_fruits": 5}), ("unload", {"bin_id": 2})]
    for name, p in cases:
        ok_js = jsonschema.Draft7Validator(SKILLS[name].params_schema).is_valid(p)
        if name == "pick_fruit" and p.get("belief_id") is True:
            ok_js = False                              # JSON schema treats bool as non-integer only in strict mode
        try:
            validate_params(SKILLS[name].params_schema, p)
            ok = True
        except SkillParamError:
            ok = False
        assert ok == ok_js, (name, p)


def test_integral_float_accepted_for_integer():
    assert validate_params(SKILLS["pick_fruit"].params_schema, {"belief_id": 3.0}) == {"belief_id": 3}


def test_make_skill_errors():
    with pytest.raises(KeyError):
        make_skill("fly_to_moon", {})
    with pytest.raises(SkillParamError):
        make_skill("goto", {"x": 1})
    with pytest.raises(SkillUnavailable):
        make_skill("pick_fruit", {"belief_id": 0}, spec=make_spec("drone"))      # scout drone


def test_tool_specs_filter_by_capability():
    scout = {t["name"] for t in tool_specs(make_spec("drone"))}
    assert "pick_fruit" not in scout and {"goto", "scan_tree", "unload"} <= scout
    harv = {t["name"] for t in tool_specs(make_spec("small_4w"))}
    assert {"pick_fruit", "pick_visible", "unload"} <= harv
    nocarry = {t["name"] for t in tool_specs(make_spec("tank", payload_capacity=0))}
    assert "unload" not in nocarry
    for t in tool_specs():
        assert set(t) == {"name", "description", "input_schema"}


def test_skills_never_touch_env():
    """Information hygiene: skill/nav/planning code never references the environment."""
    import agsim.control.nav as N
    import agsim.control.planning as P
    for mod in (S, N, P):
        src = inspect.getsource(mod)
        assert "agsim.world" not in src and "env." not in src and "gt_id" not in src
