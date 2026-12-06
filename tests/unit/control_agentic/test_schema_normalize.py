"""Schema utilities + tool-call normalisation layer (all open-model dialects)."""
import json

import pytest

from agsim.control.llm.normalize import (IdGen, build_turn, envelope_schema, extract_calls_from_text,
                                         iter_json_values, make_call)
from agsim.control.llm.schema import strictify, validate

GOTO = {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"},
                                         "speed": {"type": "number", "exclusiveMinimum": 0, "maximum": 5}},
        "required": ["x", "y"], "additionalProperties": False}
PICK = {"type": "object", "properties": {"belief_id": {"type": "integer", "minimum": 0}},
        "required": ["belief_id"], "additionalProperties": False}
TOOLS = [{"name": "goto", "description": "go", "input_schema": strictify(GOTO)},
         {"name": "pick_fruit", "description": "pick", "input_schema": strictify(PICK)}]
ORIG = {"goto": GOTO, "pick_fruit": PICK}


@pytest.mark.parametrize("value,ok", [
    ({"x": 1, "y": 2}, True), ({"x": 1.5, "y": -2, "speed": 1}, True),
    ({"x": 1}, False), ({"x": "1", "y": 2}, False), ({"x": 1, "y": 2, "z": 3}, False),
    ({"x": 1, "y": 2, "speed": 0}, False), ({"x": 1, "y": 2, "speed": 9}, False),
    ({"x": True, "y": 2}, False), ([1, 2], False)])
def test_validate_table(value, ok):
    assert (validate(value, GOTO) == []) is ok


def test_integer_accepts_integral_float_only():
    assert validate({"belief_id": 3.0}, PICK) == []
    assert validate({"belief_id": 3.5}, PICK)
    assert validate({"belief_id": -1}, PICK)


def test_strictify_strips_unsupported_and_keeps_original():
    s = strictify(GOTO)
    assert s["additionalProperties"] is False and s["required"] == ["x", "y"]
    assert "maximum" not in s["properties"]["speed"] and "exclusiveMinimum" not in s["properties"]["speed"]
    assert "maximum=5" in s["properties"]["speed"]["description"]
    assert GOTO["properties"]["speed"]["maximum"] == 5          # original untouched
    nested = strictify({"type": "object", "properties": {"a": {"type": "object", "properties": {"b": {"type": "integer"}}}}})
    assert nested["properties"]["a"]["additionalProperties"] is False
    assert nested["properties"]["a"]["required"] == []


def test_iter_json_values_handles_braces_in_strings_and_garbage():
    t = 'blah {"a": "}{"} junk { not json } [1,2] {"b": {"c": 1}}'
    vals = [v for _, _, v in iter_json_values(t)]
    assert vals == [{"a": "}{"}, [1, 2], {"b": {"c": 1}}]


@pytest.mark.parametrize("text,expected", [
    ('<tool_call>\n{"name": "goto", "arguments": {"x": 1, "y": 2}}\n</tool_call>', [("goto", {"x": 1, "y": 2})]),
    ('Sure!\n```json\n{"name": "pick_fruit", "parameters": {"belief_id": 4}}\n```', [("pick_fruit", {"belief_id": 4})]),
    ('{"thought": "go", "tool_calls": [{"name": "goto", "arguments": {"x": 0, "y": 1}}, '
     '{"name": "pick_fruit", "arguments": {"belief_id": 2}}]}',
     [("goto", {"x": 0, "y": 1}), ("pick_fruit", {"belief_id": 2})]),
    ('[{"tool": "goto", "input": {"x": 3, "y": 4}}]', [("goto", {"x": 3, "y": 4})]),
    ('{"function": {"name": "goto", "arguments": "{\\"x\\": 5, \\"y\\": 6}"}}', [("goto", '{"x": 5, "y": 6}')]),
])
def test_extract_dialects(text, expected):
    calls, problems, _ = extract_calls_from_text(text)
    assert calls == expected and problems == []


def test_extract_reports_undecodable():
    calls, problems, _ = extract_calls_from_text('<tool_call>{"name": "goto", "arguments": {"x": 1,</tool_call>')
    assert calls == [] and problems
    calls, problems, _ = extract_calls_from_text('I will call {"name": "goto", "arguments": {x: 1}}')
    assert calls == [] and problems
    calls, problems, resid = extract_calls_from_text("Just waiting, nothing to do.")
    assert calls == [] and problems == [] and resid.startswith("Just")


@pytest.mark.parametrize("name,args,bad", [
    ("goto", {"x": 1, "y": 2}, ""), ("goto", '{"x": 1, "y": 2}', ""), ("goto", "", "schema"),
    ("goto", "{x: 1}", "not valid JSON"), ("goto", [1, 2], "JSON object"), ("fly_away", {}, "unknown tool"),
    ("pick_fruit", {"belief_id": "7"}, ""), ("goto", {"x": 1, "y": 2, "evil": 1}, "schema"),
    ("goto", {"x": 1, "y": 2, "speed": 50}, "schema")])
def test_make_call_table(name, args, bad):
    c = make_call(name, args, "id1", {t["name"]: t for t in TOOLS}, ORIG)
    if bad:
        assert bad in c.malformed
    else:
        assert c.malformed == "" and isinstance(c.input, dict)
    if name == "pick_fruit" and not bad:
        assert c.input == {"belief_id": 7}          # coerced to int


def test_build_turn_native_and_text_paths():
    ids = IdGen("t")
    turn = build_turn("", [(None, "goto", '{"x":1,"y":2}')], tools=TOOLS, ids=ids, stop_reason="end_turn",
                      usage={}, original_schemas=ORIG)
    assert turn.stop_reason == "tool_use" and turn.tool_calls[0].input == {"x": 1, "y": 2}
    assert [b["type"] for b in turn.raw_content] == ["tool_use"]
    turn = build_turn('ok <tool_call>{"name":"goto","arguments":{"x":1}}</tool_call>', [], tools=TOOLS, ids=ids,
                      stop_reason="end_turn", usage={}, original_schemas=ORIG)
    assert turn.tool_calls[0].malformed and turn.malformed
    assert turn.raw_content[0] == {"type": "text", "text": "ok"}


def test_envelope_schema_accepts_valid_and_rejects_wrong_tool():
    sch = envelope_schema([{"name": "goto", "input_schema": GOTO}])
    assert validate({"thought": "", "tool_calls": [{"name": "goto", "arguments": {"x": 1, "y": 2}}]}, sch) == []
    assert validate({"thought": "", "tool_calls": [{"name": "bad", "arguments": {}}]}, sch)
    json.dumps(sch)
