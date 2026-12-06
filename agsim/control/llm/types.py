"""Backend-neutral LLM data types and message-history helpers.

History format (shared by every backend)
---------------------------------------
The agent keeps one conversation as a list of messages in the *Anthropic
Messages* shape, because it is the richest of the supported protocols:

    {"role": "user" | "assistant", "content": [block, ...]}

Blocks are either plain dicts (``{"type": "text", "text": ...}``,
``{"type": "tool_use", "id", "name", "input"}``,
``{"type": "tool_result", "tool_use_id", "content", "is_error"}``) or, for
the Anthropic backend, the SDK's response block objects (appended verbatim
as ``response.content`` so thinking / fallback blocks round-trip). Use
:func:`block_get` to read either form.

Non-Anthropic backends (ollama, openai_compat, hf_local) translate this
history into their own wire format on every call (see ``wire.py``).

Invariants (checked by :func:`check_history`, property-tested):
  * the first message is ``user``; roles strictly alternate;
  * every ``tool_use`` block in an assistant message has exactly one
    ``tool_result`` with the same id in the *next* user message, and those
    results come before any text block in that message;
  * no ``tool_result`` refers to an id that is not in the preceding
    assistant message.
The final assistant message may have unanswered tool_use blocks (their
results are owed and will be sent with the next user turn).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class BackendError(RuntimeError):
    """Raised by a backend when no usable assistant turn could be obtained
    (network down, HTTP error, rate-limit after SDK retries, missing optional
    dependency, ...). ``kind`` is a short machine-readable category:
    'rate_limit' | 'api_status' | 'connection' | 'timeout' | 'unavailable'
    | 'dependency' | 'bad_response'."""

    def __init__(self, message: str, kind: str = "unavailable", status: int | None = None):
        super().__init__(message)
        self.kind = kind
        self.status = status


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict
    malformed: str = ""        # non-empty: parse/shape problem detected by the normaliser

    def as_dict(self) -> dict:
        d = {"id": self.id, "name": self.name, "input": self.input}
        if self.malformed:
            d["malformed"] = self.malformed
        return d


@dataclass
class AssistantTurn:
    """What every backend returns from ``chat``.

    text         concatenated visible text (may be "")
    tool_calls   parsed tool calls, in order. ``input`` is always a dict.
    stop_reason  normalised: 'end_turn' | 'tool_use' | 'max_tokens' |
                 'refusal' | 'pause_turn' | 'error'
    usage        {'input_tokens','output_tokens','cache_read_input_tokens',
                  'cache_creation_input_tokens'} (missing -> 0)
    raw_content  assistant content to append to history verbatim (list of
                 blocks; SDK objects for Anthropic, dicts otherwise)
    malformed    list of human-readable problems found while parsing
                 (unparseable JSON, unknown tool, text that looked like a
                 tool call but could not be parsed, ...)
    model        model that actually served the turn (fallbacks may differ)
    """
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "end_turn"
    usage: dict = field(default_factory=dict)
    raw_content: list = field(default_factory=list)
    malformed: list[str] = field(default_factory=list)
    model: str = ""
    latency_s: float = 0.0


def block_get(block: Any, key: str, default=None):
    """Read a field from a dict block or an SDK block object."""
    if isinstance(block, dict):
        return block.get(key, default)
    return getattr(block, key, default)


def block_to_dict(block: Any) -> dict:
    """JSON-friendly copy of a block (for traces / recorder)."""
    if isinstance(block, dict):
        return dict(block)
    for meth in ("model_dump", "to_dict"):
        f = getattr(block, meth, None)
        if f is not None:
            try:
                return f()
            except TypeError:
                pass
    return {"type": block_get(block, "type", "unknown"), "repr": repr(block)}


def message_blocks(msg: dict) -> list:
    c = msg.get("content")
    if isinstance(c, str):
        return [{"type": "text", "text": c}]
    return list(c or [])


def tool_use_ids(msg: dict) -> list[str]:
    return [block_get(b, "id") for b in message_blocks(msg) if block_get(b, "type") == "tool_use"]


def tool_result_ids(msg: dict) -> list[str]:
    return [block_get(b, "tool_use_id") for b in message_blocks(msg)
            if block_get(b, "type") == "tool_result"]


def check_history(messages: list[dict]) -> list[str]:
    """Return a list of invariant violations (empty == valid). See module doc."""
    errs: list[str] = []
    if not messages:
        return errs
    if messages[0].get("role") != "user":
        errs.append("first message is not user")
    for i, m in enumerate(messages):
        if i and m.get("role") == messages[i - 1].get("role"):
            errs.append(f"messages {i-1},{i}: roles do not alternate ({m.get('role')})")
        if m.get("role") == "user":
            blocks = message_blocks(m)
            seen_text = False
            for b in blocks:
                t = block_get(b, "type")
                if t == "tool_result" and seen_text:
                    errs.append(f"message {i}: tool_result after text block")
                if t != "tool_result":
                    seen_text = True
            res = tool_result_ids(m)
            prev_uses = tool_use_ids(messages[i - 1]) if i else []
            if len(set(res)) != len(res):
                errs.append(f"message {i}: duplicate tool_result ids")
            for r in res:
                if r not in prev_uses:
                    errs.append(f"message {i}: orphan tool_result {r}")
        if m.get("role") == "assistant":
            uses = tool_use_ids(m)
            if len(set(uses)) != len(uses):
                errs.append(f"message {i}: duplicate tool_use ids")
            if i + 1 < len(messages):
                res = set(tool_result_ids(messages[i + 1]))
                for u in uses:
                    if u not in res:
                        errs.append(f"message {i}: tool_use {u} has no tool_result in next message")
    return errs


def text_block(text: str) -> dict:
    return {"type": "text", "text": text}


def tool_result_block(tool_use_id: str, content: str, is_error: bool = False) -> dict:
    b = {"type": "tool_result", "tool_use_id": tool_use_id, "content": content}
    if is_error:
        b["is_error"] = True
    return b


def usage_add(acc: dict, u: dict) -> dict:
    for k, v in (u or {}).items():
        if isinstance(v, (int, float)):
            acc[k] = acc.get(k, 0) + v
    return acc
