"""Open-weight models served by Ollama (native ``/api/chat`` with tools).

cfg::

    backend: ollama
    model: qwen2.5:7b-instruct      # or llama3.1:8b, mistral-nemo, qwen2.5:3b, ...
    host: auto                      # or "http://172.28.0.1:11434"
    mode: native                    # native tool calls | constrained (JSON envelope via `format`)
    timeout_s: 120
    probe_timeout_s: 1.0
    options: {temperature: 0, num_ctx: 8192, seed: 0}
    keep_alive: 30m

Host auto-detection (``host: auto`` or unset), first that answers
``GET /api/tags``: $OLLAMA_HOST, http://localhost:11434, http://127.0.0.1:11434,
then -- for WSL2 talking to Ollama installed on Windows -- the Windows host
IP (the WSL default gateway from /proc/net/route, and the nameserver in
/etc/resolv.conf). On Windows Ollama must listen on all interfaces for the
last two to work: set ``OLLAMA_HOST=0.0.0.0`` in the Windows environment and
restart Ollama (with WSL "mirrored" networking, localhost already works).

Modes: ``native`` sends ``tools`` and reads ``message.tool_calls`` (with a
text-parsing fallback for models that write the call as text);
``constrained`` drives the model in text mode and passes the envelope JSON
schema as ``format`` so the server grammar-constrains the output.
"""
from __future__ import annotations

import os
import socket
import struct

from agsim.control.llm.backends.base import LLMBackend
from agsim.control.llm.backends.http_util import http_json
from agsim.control.llm.normalize import IdGen, build_turn, envelope_schema, text_tool_instructions
from agsim.control.llm.types import AssistantTurn, BackendError
from agsim.control.llm.wire import openai_tools, to_openai_messages, to_text_messages
from agsim.core.registry import register

DEFAULT_PORT = 11434


def _norm_host(h: str) -> str:
    h = h.strip().rstrip("/")
    if not h.startswith("http"):
        h = "http://" + h
    tail = h.split("//", 1)[1]
    if ":" not in tail:
        h = f"{h}:{DEFAULT_PORT}"
    return h.replace("0.0.0.0", "127.0.0.1")


def wsl_windows_host_candidates() -> list[str]:
    """IPs at which the Windows host is reachable from WSL2 (NAT mode)."""
    out = []
    try:
        with open("/proc/net/route") as f:
            for line in f.readlines()[1:]:
                p = line.split()
                if len(p) > 2 and p[1] == "00000000":
                    out.append(socket.inet_ntoa(struct.pack("<L", int(p[2], 16))))
    except OSError:
        pass
    try:
        with open("/etc/resolv.conf") as f:
            for line in f:
                if line.startswith("nameserver"):
                    ip = line.split()[1]
                    if not ip.startswith("127.") and ip not in out:
                        out.append(ip)
    except (OSError, IndexError):
        pass
    return [f"http://{ip}:{DEFAULT_PORT}" for ip in out]


def host_candidates(cfg_host: str | None) -> list[str]:
    if cfg_host and cfg_host != "auto":
        return [_norm_host(cfg_host)]
    c = []
    if os.environ.get("OLLAMA_HOST"):
        c.append(_norm_host(os.environ["OLLAMA_HOST"]))
    c += [f"http://localhost:{DEFAULT_PORT}", f"http://127.0.0.1:{DEFAULT_PORT}"]
    c += wsl_windows_host_candidates()
    seen, out = set(), []
    for h in c:
        if h not in seen:
            seen.add(h)
            out.append(h)
    return out


@register("llm_backend", "ollama")
class OllamaBackend(LLMBackend):
    name = "ollama"

    def __init__(self, cfg: dict | None = None):
        super().__init__(cfg)
        self._host: str | None = None
        self._models: list[str] = []
        self._ids = IdGen("oll")

    @property
    def model(self) -> str:
        return str(self.cfg.get("model", "qwen2.5:7b-instruct"))

    @property
    def native_tools(self) -> bool:  # type: ignore[override]
        return self.cfg.get("mode", "native") == "native"

    def resolve_host(self) -> str:
        if self._host:
            return self._host
        tried = []
        for h in host_candidates(self.cfg.get("host")):
            try:
                tags = http_json(h + "/api/tags", None, timeout=float(self.cfg.get("probe_timeout_s", 1.0)))
            except BackendError as e:
                tried.append(f"{h} ({e.kind})")
                continue
            self._host = h
            self._models = [m.get("name", "") for m in tags.get("models", []) or []]
            return h
        raise BackendError(
            "Ollama server not reachable. Tried: " + ", ".join(tried) + ". Start it with `ollama serve` "
            "(or the Ollama app). From WSL2 with Ollama on Windows: set OLLAMA_HOST=0.0.0.0 on Windows, "
            "restart Ollama, and set `host:` to the Windows IP (see docs/teams/control_agentic.md).",
            "unavailable")

    def _check_model(self) -> None:
        if not self._models:
            return
        m = self.model
        names = set(self._models) | {n.split(":")[0] for n in self._models if n.endswith(":latest")}
        if m not in names:
            raise BackendError(f"Ollama model '{m}' not pulled on {self._host} (have: {self._models}). "
                               f"Run `ollama pull {m}`.", "unavailable", 404)

    def probe(self) -> tuple[bool, str]:
        try:
            self.resolve_host()
            self._check_model()
        except BackendError as e:
            return False, str(e)
        return True, ""

    def build_request(self, system: str, messages: list[dict], tools: list[dict]) -> dict:
        opts = {"temperature": 0}
        opts.update(self.cfg.get("options") or {})
        p: dict = {"model": self.model, "stream": False, "options": opts,
                   "keep_alive": self.cfg.get("keep_alive", "30m")}
        if self.native_tools:
            p["messages"] = to_openai_messages(system, messages, args_as="dict", tool_name_field="tool_name")
            for m in p["messages"]:
                for tc in m.get("tool_calls", []) or []:
                    tc.pop("id", None)
                    tc.pop("type", None)
                if m["role"] == "tool":
                    m.pop("tool_call_id", None)
            p["tools"] = openai_tools(tools)
        else:
            p["messages"] = to_text_messages(system + "\n\n" + text_tool_instructions(tools), messages)
            p["format"] = envelope_schema(tools)
        return p

    def _chat(self, system, messages, tools) -> AssistantTurn:
        host = self.resolve_host()
        self._check_model()
        r = http_json(host + "/api/chat", self.build_request(system, messages, tools),
                      timeout=float(self.cfg.get("timeout_s", 120.0)))
        if "error" in r:
            raise BackendError(f"Ollama error: {r['error']}", "api_status")
        msg = r.get("message") or {}
        native = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            native.append((tc.get("id"), fn.get("name", ""), fn.get("arguments", {})))
        stop = {"stop": "end_turn", "length": "max_tokens"}.get(r.get("done_reason", "stop"), "end_turn")
        usage = {"input_tokens": int(r.get("prompt_eval_count", 0) or 0),
                 "output_tokens": int(r.get("eval_count", 0) or 0)}
        return build_turn(msg.get("content", "") or "", native, tools=tools, ids=self._ids,
                          stop_reason=stop, usage=usage, model=self.model,
                          original_schemas=self.tool_schemas_original)

    def describe(self) -> dict:
        return {"backend": self.name, "model": self.model, "host": self._host,
                "mode": self.cfg.get("mode", "native")}
