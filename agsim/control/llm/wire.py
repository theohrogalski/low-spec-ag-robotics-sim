"""Translate the neutral (Anthropic-shaped) history into other wire formats.

* :func:`to_openai_messages` - OpenAI chat/completions shape, also used by
  Ollama (/api/chat) and HF chat templates. ``args_as='str'`` encodes
  tool-call arguments as a JSON string (OpenAI, vLLM, llama.cpp);
  ``'dict'`` keeps a dict (Ollama, HF templates).
* :func:`to_text_messages` - for models driven in text mode (no native
  tool support, or constrained JSON envelope): assistant tool calls are
  rendered as the envelope JSON and tool results as ``TOOL RESULT`` user
  text; consecutive same-role messages are merged.
"""
from __future__ import annotations

import json
from typing import Any

from agsim.control.llm.normalize import envelope_text
from agsim.control.llm.types import block_get, message_blocks


def openai_tools(tools: list[dict]) -> list[dict]:
    return [{"type": "function",
             "function": {"name": t["name"], "description": t.get("description", ""),
                          "parameters": t.get("input_schema", {"type": "object", "properties": {}})}}
            for t in tools]


def _result_text(b: Any) -> str:
    c = block_get(b, "content", "")
    if isinstance(c, list):
        c = "".join(block_get(x, "text", "") or "" for x in c)
    prefix = "ERROR: " if block_get(b, "is_error", False) else ""
    return prefix + str(c)


def to_openai_messages(system: str, messages: list[dict], args_as: str = "str",
                       tool_name_field: str | None = None) -> list[dict]:
    out: list[dict] = [{"role": "system", "content": system}] if system else []
    id_to_name: dict[str, str] = {}
    for m in messages:
        blocks = message_blocks(m)
        if m["role"] == "assistant":
            texts, calls = [], []
            for b in blocks:
                t = block_get(b, "type")
                if t == "text":
                    texts.append(block_get(b, "text", ""))
                elif t == "tool_use":
                    inp = block_get(b, "input", {}) or {}
                    id_to_name[block_get(b, "id")] = block_get(b, "name")
                    calls.append({"id": block_get(b, "id"), "type": "function",
                                  "function": {"name": block_get(b, "name"),
                                               "arguments": json.dumps(inp) if args_as == "str" else inp}})
            msg: dict = {"role": "assistant", "content": "\n".join(texts)}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        else:
            texts = []
            for b in blocks:
                t = block_get(b, "type")
                if t == "tool_result":
                    tid = block_get(b, "tool_use_id")
                    tm = {"role": "tool", "tool_call_id": tid, "content": _result_text(b)}
                    if tool_name_field:
                        tm[tool_name_field] = id_to_name.get(tid, "")
                    out.append(tm)
                elif t == "text":
                    texts.append(block_get(b, "text", ""))
            if texts:
                out.append({"role": "user", "content": "\n".join(texts)})
    return out


def to_text_messages(system: str, messages: list[dict]) -> list[dict]:
    out: list[dict] = [{"role": "system", "content": system}] if system else []
    id_to_name: dict[str, str] = {}

    def push(role: str, text: str) -> None:
        if out and out[-1]["role"] == role and role != "system":
            out[-1]["content"] += "\n" + text
        else:
            out.append({"role": role, "content": text})

    for m in messages:
        blocks = message_blocks(m)
        if m["role"] == "assistant":
            texts, calls = [], []
            for b in blocks:
                t = block_get(b, "type")
                if t == "text":
                    texts.append(block_get(b, "text", ""))
                elif t == "tool_use":
                    id_to_name[block_get(b, "id")] = block_get(b, "name")
                    calls.append({"name": block_get(b, "name"), "input": block_get(b, "input", {})})
            push("assistant", envelope_text(" ".join(texts).strip(), calls))
        else:
            for b in blocks:
                t = block_get(b, "type")
                if t == "tool_result":
                    tid = block_get(b, "tool_use_id")
                    push("user", f"TOOL RESULT {id_to_name.get(tid, '?')}: {_result_text(b)}")
                elif t == "text":
                    push("user", block_get(b, "text", ""))
    return out
