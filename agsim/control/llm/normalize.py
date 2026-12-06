"""Tool-call normalisation layer shared by all non-Anthropic backends.

Open-weight models emit tool calls in many dialects. Everything is reduced
to :class:`~agsim.control.llm.types.ToolCall` here:

  * native structured calls (OpenAI ``tool_calls`` with ``arguments`` as a
    JSON *string*; Ollama / HF with ``arguments`` as a dict)
  * Hermes / Qwen style ``<tool_call>{"name":..,"arguments":..}</tool_call>``
  * fenced ```json blocks, bare JSON objects / arrays in prose
  * our own constrained envelope ``{"thought": str, "tool_calls": [...]}``
  * key aliases: arguments | input | parameters | args ; name | tool | function

Nothing is ever string-matched for *values*: candidate JSON is located by
a brace-balancing scanner and decoded with ``json.loads``. Every call is
then checked against the tool's (original, non-strict) schema; problems are
recorded in ``ToolCall.malformed`` / ``AssistantTurn.malformed`` so the agent
can return an ``is_error`` tool_result and retry with feedback.
"""
from __future__ import annotations

import json
import re
from typing import Any, Iterable

from agsim.control.llm.schema import coerce_to_schema, validate
from agsim.control.llm.types import AssistantTurn, ToolCall

_NAME_KEYS = ("name", "tool", "tool_name", "function")
_ARG_KEYS = ("arguments", "input", "parameters", "args", "params")


class IdGen:
    """Deterministic tool-call ids for backends whose protocol has none."""

    def __init__(self, prefix: str = "call"):
        self.prefix = prefix
        self.n = 0

    def __call__(self) -> str:
        self.n += 1
        return f"{self.prefix}_{self.n:05d}"


def iter_json_values(text: str) -> Iterable[tuple[int, int, Any]]:
    """Yield (start, end, value) for every top-level JSON object/array in
    ``text`` that decodes, scanning left to right (string-aware)."""
    i, n = 0, len(text)
    while i < n:
        if text[i] not in "{[":
            i += 1
            continue
        depth, j, in_str, esc = 0, i, False, False
        open_c = text[i]
        close_c = "}" if open_c == "{" else "]"
        end = -1
        while j < n:
            c = text[j]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            else:
                if c == '"':
                    in_str = True
                elif c in "{[":
                    depth += 1
                elif c in "}]":
                    depth -= 1
                    if depth == 0:
                        end = j + 1
                        break
            j += 1
        if end < 0:
            i += 1
            continue
        try:
            val = json.loads(text[i:end])
        except ValueError:
            i += 1
            continue
        if text[end - 1] != close_c:
            i += 1
            continue
        yield i, end, val
        i = end


def _call_from_obj(obj: Any) -> tuple[str | None, Any, bool]:
    """(name, raw_args, looks_like_call)."""
    if not isinstance(obj, dict):
        return None, None, False
    if "function" in obj and isinstance(obj["function"], dict):   # OpenAI shape
        obj = obj["function"]
    name = None
    for k in _NAME_KEYS:
        if isinstance(obj.get(k), str):
            name = obj[k]
            break
    args: Any = None
    for k in _ARG_KEYS:
        if k in obj:
            args = obj[k]
            break
    if name is None:
        return None, None, False
    if args is None:
        rest = {k: v for k, v in obj.items() if k not in _NAME_KEYS and k not in ("id", "type")}
        args = rest
    return name, args, True


def extract_calls_from_text(text: str) -> tuple[list[tuple[str, Any]], list[str], str]:
    """Find tool calls written as text. Returns (calls, problems, residual_text).

    ``calls`` is a list of (name, raw_args). ``problems`` lists fragments that
    looked like a tool call but were not decodable.
    """
    calls: list[tuple[str, Any]] = []
    problems: list[str] = []
    spans: list[tuple[int, int]] = []
    thoughts: list[str] = []
    for s, e, val in iter_json_values(text):
        found = False
        items: list = []
        if isinstance(val, dict) and isinstance(val.get("tool_calls"), list):
            items = val["tool_calls"]
            if isinstance(val.get("thought"), str) and val["thought"].strip():
                thoughts.append(val["thought"].strip())
        elif isinstance(val, list):
            items = val
        else:
            items = [val]
        for it in items:
            name, args, ok = _call_from_obj(it)
            if ok:
                calls.append((name, args))
                found = True
        if found or (isinstance(val, dict) and "tool_calls" in val):
            spans.append((s, e))
    # tags that clearly announced a call but did not decode
    for m in re.finditer(r"<tool_call>(.*?)(</tool_call>|$)", text, flags=re.S):
        frag = m.group(1).strip()
        if frag and not any(s < m.end(1) and e > m.start(1) for s, e in spans):
            problems.append(f"undecodable <tool_call> payload: {frag[:120]!r}")
    if not calls and not problems:
        # something that looked like JSON with a name key but failed to decode
        if re.search(r'"(name|tool)"\s*:', text) and "{" in text:
            problems.append(f"text looks like a tool call but is not valid JSON: {text.strip()[:160]!r}")
    residual = text
    for s, e in reversed(spans):
        residual = residual[:s] + residual[e:]
    residual = re.sub(r"</?tool_call>|```(json)?", "", residual).strip()
    if thoughts:
        residual = (" ".join(thoughts) + (" " + residual if residual else "")).strip()
    return calls, problems, residual


def make_call(name: str, raw_args: Any, call_id: str, tools_by_name: dict[str, dict],
              original_schemas: dict[str, dict] | None = None) -> ToolCall:
    """Decode + check one call. Never raises."""
    problem = ""
    args = raw_args
    if isinstance(args, str):
        s = args.strip()
        if not s:
            args = {}
        else:
            try:
                args = json.loads(s)
            except ValueError as e:
                problem = f"arguments are not valid JSON ({e.msg}): {s[:120]!r}"
                args = {}
    if args is None:
        args = {}
    if not isinstance(args, dict) and not problem:
        problem = f"arguments must be a JSON object, got {type(args).__name__}"
        args = {}
    if not problem:
        if name not in tools_by_name:
            problem = f"unknown tool '{name}'"
        else:
            schema = (original_schemas or {}).get(name) or tools_by_name[name].get("input_schema", {})
            args = coerce_to_schema(args, schema)
            errs = validate(args, schema)
            if errs:
                problem = "arguments do not match schema: " + "; ".join(errs[:4])
    return ToolCall(id=call_id, name=str(name), input=args, malformed=problem)


def build_turn(text: str, native_calls: list[tuple[str | None, str, Any]], *,
               tools: list[dict], ids: IdGen, stop_reason: str, usage: dict,
               model: str = "", parse_text: bool = True,
               original_schemas: dict[str, dict] | None = None) -> AssistantTurn:
    """Assemble an AssistantTurn from a backend reply.

    native_calls: [(id or None, name, raw_args)] from the protocol's tool
    call field. If there are none and ``parse_text``, calls are extracted
    from the text. ``raw_content`` is rebuilt as Anthropic-shaped dict blocks.
    """
    tools_by_name = {t["name"]: t for t in tools}
    malformed: list[str] = []
    calls: list[ToolCall] = []
    residual = text or ""
    if native_calls:
        for cid, name, args in native_calls:
            calls.append(make_call(name, args, cid or ids(), tools_by_name, original_schemas))
    elif parse_text and residual:
        found, problems, residual = extract_calls_from_text(residual)
        malformed += problems
        for name, args in found:
            calls.append(make_call(name, args, ids(), tools_by_name, original_schemas))
    for c in calls:
        if c.malformed:
            malformed.append(f"{c.name}: {c.malformed}")
    raw: list = []
    if residual:
        raw.append({"type": "text", "text": residual})
    for c in calls:
        raw.append({"type": "tool_use", "id": c.id, "name": c.name, "input": c.input})
    if calls and stop_reason in ("end_turn", "stop"):
        stop_reason = "tool_use"
    return AssistantTurn(text=residual, tool_calls=calls, stop_reason=stop_reason,
                         usage=usage, raw_content=raw, malformed=malformed, model=model)


# ---------------------------------------------------------------- text-mode protocol
def envelope_schema(tools: list[dict]) -> dict:
    """JSON schema of the constrained-decoding envelope
    ``{"thought": str, "tool_calls": [{"name": <tool>, "arguments": {...}}]}``.
    Used with Ollama ``format``, llama.cpp ``json_schema`` / response_format,
    vLLM ``guided_json``."""
    alts = []
    for t in tools:
        alts.append({"type": "object",
                     "properties": {"name": {"type": "string", "enum": [t["name"]]},
                                    "arguments": t.get("input_schema", {"type": "object"})},
                     "required": ["name", "arguments"], "additionalProperties": False})
    return {"type": "object",
            "properties": {"thought": {"type": "string"},
                           "tool_calls": {"type": "array", "items": {"anyOf": alts}}},
            "required": ["thought", "tool_calls"], "additionalProperties": False}


def text_tool_instructions(tools: list[dict]) -> str:
    """System-prompt appendix describing tools for models without native
    tool calling (hf_local fallback, constrained-JSON mode)."""
    lines = ["You can call these tools. Each tool takes a JSON object of arguments:"]
    for t in tools:
        lines.append(f"- {t['name']}: {t.get('description','').strip()}\n  arguments schema: "
                     + json.dumps(t.get("input_schema", {}), separators=(",", ":")))
    lines.append(
        "Reply with ONE JSON object and nothing else, exactly of the form\n"
        '{"thought": "<one short sentence>", "tool_calls": [{"name": "<tool>", "arguments": {...}}]}\n'
        "Use an empty tool_calls list when no tool is needed. Tool results come back "
        "as messages starting with 'TOOL RESULT'.")
    return "\n".join(lines)


def envelope_text(text: str, calls: list[dict]) -> str:
    """Render an assistant turn as the text-mode envelope (for history replay)."""
    return json.dumps({"thought": text or "",
                       "tool_calls": [{"name": c["name"], "arguments": c["input"]} for c in calls]},
                      separators=(",", ":"))
