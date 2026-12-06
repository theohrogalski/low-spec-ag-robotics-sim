"""Claude via the official Anthropic Python SDK (Messages API, manual tool loop).

We host the tool loop ourselves (not the SDK tool runner) because tools
execute against the local simulation tick-by-tick, are validated by the
safety layer, and every step is traced/recorded.

Request shape (exactly; see tests/unit/control_agentic/test_anthropic_backend.py)::

    client.beta.messages.create(
        model=cfg.model,                         # default "claude-opus-5-5"
        max_tokens=cfg.max_tokens,               # default 16000
        system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
        tools=[{name, description, input_schema, "strict": True}, ...],
        messages=history,
        output_config={"effort": cfg.effort},    # default "low" (real-time control)
        cache_control={"type": "ephemeral"},     # auto-cache the growing history (cfg.cache_history)
        betas=["server-side-fallback-2026-07-01"],   # if cfg.refusal_fallback (default True)
        fallbacks="default",
    )

Never sent: ``thinking`` (adaptive is the default on Opus 5.5; disabled /
budget_tokens are 400s), ``temperature``/``top_p``/``top_k`` (400s),
``tool_choice`` (forced any/tool is a 400; the default ``auto`` is used and
the system prompt instructs the model to act through tools).

Credentials: ``anthropic.Anthropic()`` resolves ANTHROPIC_API_KEY,
ANTHROPIC_AUTH_TOKEN or an ``ant auth login`` profile. Keys are never
read, stored or logged by AgSim.

Errors: RateLimitError -> APIStatusError -> APIConnectionError (specific
first; APITimeoutError is a subclass of APIConnectionError) are caught,
logged and re-raised as :class:`BackendError`; the brain then falls back to
the mock policy for that decision.
"""
from __future__ import annotations

import logging

from agsim.control.llm.backends.base import LLMBackend
from agsim.control.llm.types import AssistantTurn, BackendError, ToolCall, block_get
from agsim.core.registry import register

log = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
_STOP = {"end_turn", "tool_use", "max_tokens", "refusal", "pause_turn", "stop_sequence"}


@register("llm_backend", "anthropic")
class AnthropicBackend(LLMBackend):
    """cfg keys: model ("claude-opus-5-5"), max_tokens (16000), effort ("low"),
    refusal_fallback (True), cache_history (True), timeout_s (60),
    max_retries (2), client (inject a fake client for tests)."""
    name = "anthropic"

    def __init__(self, cfg: dict | None = None, client=None):
        super().__init__(cfg)
        self._client = client or self.cfg.get("client")

    @property
    def model(self) -> str:
        return str(self.cfg.get("model", DEFAULT_MODEL))

    @property
    def client(self):
        if self._client is None:
            try:
                import anthropic
            except ImportError as e:  # pragma: no cover - SDK is installed in the venv
                raise BackendError("anthropic SDK not installed: pip install anthropic", "dependency") from e
            self._client = anthropic.Anthropic(timeout=float(self.cfg.get("timeout_s", 60.0)),
                                               max_retries=int(self.cfg.get("max_retries", 2)))
        return self._client

    def probe(self) -> tuple[bool, str]:
        """SDK importable and *some* credential resolved (API key, auth token or an
        ``ant auth login`` profile). No request is made; key values are never read."""
        if self._client is not None:
            return True, ""
        try:
            c = self.client
        except BackendError as e:
            return False, str(e)
        except Exception as e:  # noqa: BLE001
            return False, f"anthropic client: {type(e).__name__}: {e}"
        if any(getattr(c, a, None) is not None for a in ("api_key", "auth_token", "credentials")):
            return True, ""
        return False, "no Claude credentials (run `ant auth login` or set ANTHROPIC_API_KEY)"

    def build_request(self, system: str, messages: list[dict], tools: list[dict]) -> dict:
        """kwargs for ``client.beta.messages.create`` (pure; unit-tested)."""
        kw: dict = {
            "model": self.model,
            "max_tokens": int(self.cfg.get("max_tokens", 16000)),
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "tools": [{"name": t["name"], "description": t.get("description", ""),
                       "input_schema": t["input_schema"], "strict": True} for t in tools],
            "messages": messages,
            "output_config": {"effort": str(self.cfg.get("effort", "low"))},
        }
        if self.cfg.get("cache_history", True):
            kw["cache_control"] = {"type": "ephemeral"}
        if self.cfg.get("refusal_fallback", True):
            kw["betas"] = [FALLBACK_BETA]
            kw["fallbacks"] = "default"
        return kw

    def _chat(self, system, messages, tools) -> AssistantTurn:
        import anthropic
        kw = self.build_request(system, messages, tools)
        try:
            resp = self.client.beta.messages.create(**kw)
        except anthropic.RateLimitError as e:
            log.warning("anthropic rate limited after SDK retries: %s", e)
            raise BackendError(f"rate limited: {e}", "rate_limit", 429) from e
        except anthropic.APIStatusError as e:
            log.warning("anthropic API status %s: %s", getattr(e, "status_code", "?"), e)
            raise BackendError(f"API error {getattr(e, 'status_code', '?')}: {e}", "api_status",
                               getattr(e, "status_code", None)) from e
        except anthropic.APIConnectionError as e:
            log.warning("anthropic connection error: %s", e)
            raise BackendError(f"connection error: {e}", "connection") from e
        return self.parse_response(resp)

    @staticmethod
    def parse_response(resp) -> AssistantTurn:
        stop = block_get(resp, "stop_reason", None) or "end_turn"
        if stop not in _STOP:
            stop = str(stop)
        content = list(block_get(resp, "content", []) or [])
        texts, calls = [], []
        if stop != "refusal":
            for b in content:
                t = block_get(b, "type")
                if t == "text":
                    texts.append(block_get(b, "text", "") or "")
                elif t == "tool_use":
                    inp = block_get(b, "input", {})       # already a dict: never re-parse
                    calls.append(ToolCall(id=block_get(b, "id"), name=block_get(b, "name"),
                                          input=dict(inp) if isinstance(inp, dict) else {},
                                          malformed="" if isinstance(inp, dict) else "input not an object"))
        else:
            det = block_get(resp, "stop_details", None)
            cat = block_get(det, "category", None) if det is not None else None
            texts.append(f"[refusal category={cat}]")
        u = block_get(resp, "usage", None)
        usage = {}
        for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
            v = block_get(u, k, 0) if u is not None else 0
            usage[k] = int(v or 0)
        return AssistantTurn(text="\n".join(texts), tool_calls=calls, stop_reason=stop, usage=usage,
                             raw_content=content, model=str(block_get(resp, "model", "") or ""),
                             malformed=[f"{c.name}: {c.malformed}" for c in calls if c.malformed])
