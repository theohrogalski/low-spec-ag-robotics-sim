"""Self-hosted open-weight model servers speaking the OpenAI-compatible
``/v1/chat/completions`` protocol: vLLM, llama.cpp ``llama-server``,
LM Studio, TGI, SGLang.

This backend is ONLY for open-weight local servers. Claude always goes
through the ``anthropic`` backend (official SDK); construction refuses
``claude*`` model names and anthropic.com URLs.

cfg::

    backend: openai_compat
    base_url: http://localhost:8000/v1      # vLLM default; llama-server: http://localhost:8080/v1
    model: Qwen/Qwen2.5-7B-Instruct
    api_key: none                           # sent as "Authorization: Bearer <api_key>"
    mode: native                            # see below
    max_tokens: 512
    temperature: 0
    timeout_s: 120
    grammar: null                           # GBNF string for mode=grammar
    extra: {}                               # merged verbatim into the request body

mode:
  native           ``tools`` + ``tool_choice: "auto"``; reads ``message.tool_calls``
                   (arguments are a JSON *string*), falls back to parsing the text.
  response_format  text-mode envelope, ``response_format: {type: json_schema,
                   json_schema: {name, schema, strict}}`` (llama.cpp, LM Studio,
                   vLLM >= 0.6, SGLang).
  guided_json      text-mode envelope, vLLM ``guided_json: <schema>``.
  json_schema      text-mode envelope, llama.cpp top-level ``json_schema``.
  grammar          text-mode envelope, llama.cpp ``grammar: <GBNF>`` (cfg.grammar).
"""
from __future__ import annotations

from agsim.control.llm.backends.base import LLMBackend
from agsim.control.llm.backends.http_util import http_json
from agsim.control.llm.normalize import IdGen, build_turn, envelope_schema, text_tool_instructions
from agsim.control.llm.types import AssistantTurn, BackendError
from agsim.control.llm.wire import openai_tools, to_openai_messages, to_text_messages
from agsim.core.registry import register

MODES = ("native", "response_format", "guided_json", "json_schema", "grammar")


@register("llm_backend", "openai_compat")
class OpenAICompatBackend(LLMBackend):
    name = "openai_compat"

    def __init__(self, cfg: dict | None = None):
        super().__init__(cfg)
        m = self.model.lower()
        url = str(self.cfg.get("base_url", "")).lower()
        if m.startswith("claude") or "anthropic.com" in url:
            raise ValueError("openai_compat is for open-weight local servers only; "
                             "use `backend: anthropic` for Claude.")
        if self.cfg.get("mode", "native") not in MODES:
            raise ValueError(f"openai_compat mode must be one of {MODES}")
        self._ids = IdGen("oai")

    @property
    def model(self) -> str:
        return str(self.cfg.get("model", "Qwen/Qwen2.5-7B-Instruct"))

    @property
    def native_tools(self) -> bool:  # type: ignore[override]
        return self.cfg.get("mode", "native") == "native"

    @property
    def base_url(self) -> str:
        return str(self.cfg.get("base_url", "http://localhost:8000/v1")).rstrip("/")

    def probe(self) -> tuple[bool, str]:
        """GET {base_url}/models (served by vLLM, llama-server, LM Studio, TGI, SGLang)."""
        try:
            http_json(self.base_url + "/models", None, timeout=float(self.cfg.get("probe_timeout_s", 1.0)),
                      headers={"Authorization": f"Bearer {self.cfg.get('api_key', 'none')}"})
        except BackendError as e:
            if e.kind == "api_status":          # server is up (endpoint may be missing / auth)
                return True, ""
            return False, f"OpenAI-compatible server not reachable at {self.base_url}: {e}"
        return True, ""

    def build_request(self, system: str, messages: list[dict], tools: list[dict]) -> dict:
        mode = self.cfg.get("mode", "native")
        p: dict = {"model": self.model, "max_tokens": int(self.cfg.get("max_tokens", 512)),
                   "temperature": float(self.cfg.get("temperature", 0.0)), "stream": False}
        if mode == "native":
            p["messages"] = to_openai_messages(system, messages, args_as="str")
            p["tools"] = openai_tools(tools)
            p["tool_choice"] = "auto"
        else:
            p["messages"] = to_text_messages(system + "\n\n" + text_tool_instructions(tools), messages)
            sch = envelope_schema(tools)
            if mode == "response_format":
                p["response_format"] = {"type": "json_schema",
                                        "json_schema": {"name": "agsim_tool_calls", "schema": sch, "strict": True}}
            elif mode == "guided_json":
                p["guided_json"] = sch
            elif mode == "json_schema":
                p["json_schema"] = sch
            elif mode == "grammar":
                if not self.cfg.get("grammar"):
                    raise BackendError("mode=grammar needs cfg.grammar (GBNF string)", "bad_response")
                p["grammar"] = self.cfg["grammar"]
        p.update(self.cfg.get("extra") or {})
        return p

    def _chat(self, system, messages, tools) -> AssistantTurn:
        hdr = {"Authorization": f"Bearer {self.cfg.get('api_key', 'none')}"}
        r = http_json(self.base_url + "/chat/completions", self.build_request(system, messages, tools),
                      timeout=float(self.cfg.get("timeout_s", 120.0)), headers=hdr)
        try:
            ch = r["choices"][0]
        except (KeyError, IndexError, TypeError) as e:
            raise BackendError(f"unexpected reply shape: {str(r)[:200]}", "bad_response") from e
        msg = ch.get("message") or {}
        native = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            native.append((tc.get("id"), fn.get("name", ""), fn.get("arguments", "")))
        stop = {"stop": "end_turn", "tool_calls": "tool_use", "length": "max_tokens",
                "eos": "end_turn"}.get(ch.get("finish_reason") or "stop", "end_turn")
        u = r.get("usage") or {}
        usage = {"input_tokens": int(u.get("prompt_tokens", 0) or 0),
                 "output_tokens": int(u.get("completion_tokens", 0) or 0)}
        return build_turn(msg.get("content") or "", native, tools=tools, ids=self._ids,
                          stop_reason=stop, usage=usage, model=str(r.get("model", self.model)),
                          original_schemas=self.tool_schemas_original)

    def describe(self) -> dict:
        return {"backend": self.name, "model": self.model, "base_url": self.base_url,
                "mode": self.cfg.get("mode", "native")}
