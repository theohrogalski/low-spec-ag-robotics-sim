"""Agentic LLM control: backends, tool catalogue, safety validator, agent loop.

Importing this package registers every ``llm_backend``:
  anthropic      Claude via the official SDK (default model claude-opus-5-5)
  ollama         open-weight models via a local Ollama server (/api/chat + tools)
  openai_compat  open-weight models via vLLM / llama.cpp / LM Studio / TGI / SGLang
  hf_local       in-process Hugging Face transformers (optional dependency)
  mock           deterministic offline rule-based policy (tests, CI, fallback)
  scripted       replay of fixed turns (tests)

Users: ``agsim.control.brains.llm.LLMBrain`` (brain ``llm``) and
``agsim.coordination.llm_allocator.LLMAllocator`` (allocator ``llm``).
See docs/teams/control_agentic.md.
"""
from agsim.control.llm import backends  # noqa: F401  (registers llm_backend plugins)
from agsim.control.llm.agent import AgentSession, DecisionRecord, ToolOutcome  # noqa: F401
from agsim.control.llm.types import AssistantTurn, BackendError, ToolCall, check_history  # noqa: F401
