"""Backend-agnostic manual tool-use loop with history management.

``AgentSession.run_decision(state_text, executor)`` performs ONE decision:

  1. append a user message: [owed tool_results..., text(state)]
  2. loop (<= max_inner_steps model calls):
       turn = backend.chat(system, history, tools)       (BackendError -> rollback)
       append the assistant turn's full content verbatim
       stop_reason refusal / max_tokens -> its tool calls are NOT executed
                                            (is_error results owed); abort
       execute each tool call via ``executor(call) -> ToolOutcome``
         (malformed calls -> is_error result, never executed)
       no calls + unparseable tool-call text -> append a FORMAT ERROR user
         message and retry (<= max_format_retries)
       no calls -> done
       an outcome with ends_turn (an action skill was accepted), or step
         budget exhausted -> keep results as *owed* (sent with the next
         decision's state; saves one model call per decision) and return
       else (only queries) -> append all results in ONE user message, loop
  3. return a DecisionRecord (calls, results, text, usage, latency, errors)

Every tool_use gets exactly one tool_result in the next user message, all
results of one assistant turn travel in a single user message, roles
alternate (see ``types.check_history``).

Context management: when the history exceeds ``max_history_messages`` it
is trimmed at a user-message boundary to the last ``keep_recent`` messages.
Results whose tool_use was dropped are converted to text, a summary of the
dropped part is prepended, and thinking blocks are stripped from retained
assistant turns (keep-tail trimming would otherwise fail Claude's
history-binding check for those blocks). Trimming happens in chunks so the
cached prefix stays stable between trims.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

from agsim.control.llm.types import (AssistantTurn, BackendError, ToolCall, block_get, message_blocks,
                                     text_block, tool_result_block, usage_add)


@dataclass
class ToolOutcome:
    content: str
    is_error: bool = False
    ends_turn: bool = False        # True when an action skill was accepted


@dataclass
class DecisionRecord:
    t_wall: float = 0.0
    calls: list[dict] = field(default_factory=list)      # {id,name,input,ok,result,malformed}
    text: str = ""
    usage: dict = field(default_factory=dict)
    latency_s: float = 0.0
    llm_calls: int = 0
    stop_reasons: list[str] = field(default_factory=list)
    malformed: int = 0
    tool_calls_total: int = 0
    format_retries: int = 0
    error: str = ""
    error_kind: str = ""
    aborted: str = ""              # refusal | max_tokens
    model: str = ""
    trimmed: bool = False

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def _thinking(b) -> bool:
    return block_get(b, "type") in ("thinking", "redacted_thinking")


class AgentSession:
    def __init__(self, backend, system: str, tools: list[dict], *, max_inner_steps: int = 4,
                 max_format_retries: int = 1, max_history_messages: int = 40, keep_recent: int = 16):
        self.backend = backend
        self.system = system
        self.tools = tools
        self.max_inner_steps = int(max_inner_steps)
        self.max_format_retries = int(max_format_retries)
        self.max_history_messages = int(max_history_messages)
        self.keep_recent = int(keep_recent)
        self.history: list[dict] = []
        self.pending: list[dict] = []          # tool_result blocks owed for the last assistant turn
        self.summary_counts: Counter = Counter()
        self.n_trims = 0

    # ------------------------------------------------------------ public
    def reset(self) -> None:
        self.history.clear()
        self.pending.clear()
        self.summary_counts.clear()

    def run_decision(self, state_text: str, executor: Callable[[ToolCall], ToolOutcome]) -> DecisionRecord:
        rec = DecisionRecord(t_wall=time.time())
        t0 = time.perf_counter()
        rec.trimmed = self._maybe_trim()
        self.history.append({"role": "user", "content": self.pending + [text_block(state_text)]})
        self.pending = []
        retries = 0
        for step in range(self.max_inner_steps):
            try:
                turn: AssistantTurn = self.backend.chat(self.system, self.history, self.tools)
            except BackendError as e:
                self._rollback_failed_request()
                rec.error, rec.error_kind = str(e), e.kind
                break
            rec.llm_calls += 1
            rec.model = turn.model or rec.model
            usage_add(rec.usage, turn.usage)
            rec.stop_reasons.append(turn.stop_reason)
            if turn.text:
                rec.text = (rec.text + " " + turn.text).strip()
            content = list(turn.raw_content) or [text_block(turn.text or "(no content)")]
            self.history.append({"role": "assistant", "content": content})
            use_ids = [block_get(b, "id") for b in content if block_get(b, "type") == "tool_use"]
            calls_by_id = {c.id: c for c in turn.tool_calls}
            rec.malformed += len(turn.malformed)
            rec.tool_calls_total += len(turn.tool_calls)

            if turn.stop_reason in ("refusal", "max_tokens"):
                rec.aborted = turn.stop_reason
                self.pending = [tool_result_block(i, f"not executed: response ended with {turn.stop_reason}",
                                                  True) for i in use_ids]
                break

            results, ends = [], False
            for uid in use_ids:
                call = calls_by_id.get(uid)
                if call is None:
                    results.append(tool_result_block(uid, "not executed: call could not be parsed", True))
                    continue
                if call.malformed:
                    out = ToolOutcome(f"Malformed call ({call.malformed}). Fix the arguments and call again.",
                                      is_error=True)
                else:
                    try:
                        out = executor(call)
                    except Exception as e:  # noqa: BLE001 - tool failure must reach the model
                        out = ToolOutcome(f"tool execution failed: {type(e).__name__}: {e}", is_error=True)
                ends = ends or out.ends_turn
                results.append(tool_result_block(uid, out.content, out.is_error))
                rec.calls.append({"id": uid, "name": call.name, "input": call.input, "ok": not out.is_error,
                                  "result": out.content[:400], "malformed": call.malformed})

            if not use_ids:
                if turn.malformed and retries < self.max_format_retries and step + 1 < self.max_inner_steps:
                    retries += 1
                    rec.format_retries += 1
                    self.history.append({"role": "user", "content": [text_block(
                        "FORMAT ERROR: your reply contained a tool call that could not be parsed ("
                        + "; ".join(turn.malformed)[:300] + "). Reply again with a valid tool call.")]})
                    continue
                break
            any_bad = any(c.malformed for c in turn.tool_calls)
            if ends or step + 1 >= self.max_inner_steps:
                self.pending = results
                break
            if any_bad:
                if retries >= self.max_format_retries:
                    self.pending = results
                    break
                retries += 1
                rec.format_retries += 1
            self.history.append({"role": "user", "content": results})
        rec.latency_s = time.perf_counter() - t0
        return rec

    # ------------------------------------------------------------ internals
    def _rollback_failed_request(self) -> None:
        """Undo the trailing user message whose request failed; re-owe its results."""
        if self.history and self.history[-1]["role"] == "user":
            msg = self.history.pop()
            owed = [b for b in message_blocks(msg) if block_get(b, "type") == "tool_result"]
            if self.history:   # results answer the previous assistant turn: owe them again
                self.pending = owed

    def _maybe_trim(self) -> bool:
        if len(self.history) <= self.max_history_messages:
            return False
        start = max(1, len(self.history) - self.keep_recent)
        k = next((i for i in range(start, len(self.history)) if self.history[i]["role"] == "user"), None)
        if k is None:
            return False
        dropped, kept = self.history[:k], self.history[k:]
        for m in dropped:
            for b in message_blocks(m):
                if block_get(b, "type") == "tool_use":
                    self.summary_counts[block_get(b, "name")] += 1
        first = kept[0]
        converted = []
        for b in message_blocks(first):
            if block_get(b, "type") == "tool_result":
                c = block_get(b, "content", "")
                converted.append(text_block(f"(earlier tool result{' ERROR' if block_get(b, 'is_error') else ''}: "
                                            f"{str(c)[:200]})"))
            else:
                converted.append(b)
        summ = ("[Earlier conversation trimmed. Tool calls so far: "
                + json.dumps(dict(self.summary_counts), separators=(",", ":")) + "]")
        kept[0] = {"role": "user", "content": [text_block(summ)] + converted}
        for i, m in enumerate(kept):
            if m["role"] == "assistant":
                blocks = [b for b in message_blocks(m) if not _thinking(b)]
                kept[i] = {"role": "assistant", "content": blocks or [text_block("(…)")]}
        self.history = kept
        self.n_trims += 1
        return True
