"""LLM backend contract (registry category ``llm_backend``).

    backend = build("llm_backend", {"type": "mock" | "anthropic" | "ollama"
                                     | "openai_compat" | "hf_local" | "scripted", ...})
    turn = backend.chat(system, messages, tools)   # -> AssistantTurn

* ``system``   stable system prompt (str). Backends that support prompt
               caching cache it (plus the tool list).
* ``messages`` neutral history (see ``agsim.control.llm.types``). Backends
               must NOT mutate it.
* ``tools``    ``[{"name", "description", "input_schema", "strict": True}]``.
               ``input_schema`` is already strict-compatible (see
               ``schema.strictify``); ``tool_schemas_original`` (optional
               attribute set by the agent) maps name -> unstripped schema
               for local validation of open-model output.

``chat`` either returns an :class:`AssistantTurn` or raises
:class:`BackendError`. It must be thread-safe for one caller at a time
(the brain runs it in a worker thread).
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod

from agsim.control.llm.types import AssistantTurn


class LLMBackend(ABC):
    name: str = "base"
    #: True if the backend speaks a native tool protocol (False: text mode).
    native_tools: bool = True

    def __init__(self, cfg: dict | None = None):
        self.cfg = dict(cfg or {})
        self.tool_schemas_original: dict[str, dict] = {}
        self.calls = 0

    @property
    def model(self) -> str:
        return str(self.cfg.get("model", self.name))

    def chat(self, system: str, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        t0 = time.perf_counter()
        turn = self._chat(system, messages, tools)
        turn.latency_s = time.perf_counter() - t0
        self.calls += 1
        return turn

    @abstractmethod
    def _chat(self, system: str, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        ...

    def probe(self) -> tuple[bool, str]:
        """Cheap offline availability check (no model call): (ok, reason). Used by the
        brain to fall back to the mock policy up front when a backend cannot work here
        (no credentials / no server / missing dependency)."""
        return True, ""

    def describe(self) -> dict:
        return {"backend": self.name, "model": self.model}

    def close(self) -> None:
        pass
