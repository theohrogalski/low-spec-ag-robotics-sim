"""LLM backends (registry category ``llm_backend``): mock, scripted, anthropic,
ollama, openai_compat, hf_local. Importing this package registers them all
(none imports a heavy/optional dependency at import time)."""
from agsim.control.llm.backends import anthropic_backend, hf_local, mock, ollama, openai_compat  # noqa: F401
from agsim.control.llm.backends.base import LLMBackend  # noqa: F401
