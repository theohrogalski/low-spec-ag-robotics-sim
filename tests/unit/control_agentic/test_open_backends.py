"""Open-weight model backends against fake local HTTP servers (no network,
no model downloads): Ollama /api/chat, OpenAI-compatible
/v1/chat/completions, hf_local with a fake generate function. Covers request
payload shapes, tool-call parsing incl. malformed calls, the retry-with-
feedback loop, host auto-detection errors."""
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agsim.control.llm.agent import AgentSession, ToolOutcome
from agsim.control.llm.backends.hf_local import HFLocalBackend
from agsim.control.llm.backends.ollama import OllamaBackend, host_candidates
from agsim.control.llm.backends.openai_compat import OpenAICompatBackend
from agsim.control.llm.prompts import robot_system_prompt, state_message
from agsim.control.llm.tools import build_tools, load_skills
from agsim.control.llm.types import BackendError, check_history

TOOLS, ORIG, NAMES = build_tools("small_4w", ("harvest",), load_skills())


class FakeServer:
    """Replies with queued JSON bodies (or (status, body)); records requests."""

    def __init__(self, replies, tags=None):
        self.replies, self.requests, self.tags = list(replies), [], tags
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                if self.path == "/api/tags" and outer.tags is not None:
                    self._send(200, {"models": [{"name": n} for n in outer.tags]})
                else:
                    self._send(404, {"error": "nope"})

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                outer.requests.append({"path": self.path, "headers": dict(self.headers),
                                       "body": json.loads(self.rfile.read(n))})
                r = outer.replies.pop(0) if outer.replies else {}
                code, body = r if isinstance(r, tuple) else (200, r)
                self._send(code, body)

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.th = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.th.start()
        return self

    def __exit__(self, *a):
        self.httpd.shutdown()
        self.httpd.server_close()


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


MSGS = [{"role": "user", "content": [{"type": "text", "text": "<state>{}</state>"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "hm"},
                                          {"type": "tool_use", "id": "c1", "name": "query_belief", "input": {"radius": 5}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "{\"count\": 0}"},
                                     {"type": "text", "text": "<state>{}</state>"}]}]


def ex(call):
    if call.name in NAMES:
        return ToolOutcome('{"accepted": true}', ends_turn=True)
    return ToolOutcome('{"ok": true}')


# ------------------------------------------------------------------ ollama
def oll(msg, done="stop"):
    return {"model": "qwen2.5:7b-instruct", "message": {"role": "assistant", **msg}, "done": True,
            "done_reason": done, "prompt_eval_count": 50, "eval_count": 9}


def test_ollama_native_payload_and_parse():
    reply = oll({"content": "", "tool_calls": [{"function": {"name": "goto", "arguments": {"x": 1, "y": 2}}}]})
    with FakeServer([reply], tags=["qwen2.5:7b-instruct"]) as srv:
        be = OllamaBackend({"host": srv.url, "model": "qwen2.5:7b-instruct", "options": {"num_ctx": 8192}})
        be.tool_schemas_original = ORIG
        turn = be.chat("SYS", MSGS, TOOLS)
        body = srv.requests[0]["body"]
    assert srv.requests[0]["path"] == "/api/chat"
    assert body["model"] == "qwen2.5:7b-instruct" and body["stream"] is False
    assert body["options"] == {"temperature": 0, "num_ctx": 8192}
    assert body["tools"][0]["type"] == "function" and "parameters" in body["tools"][0]["function"]
    roles = [m["role"] for m in body["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "user"]
    asst = body["messages"][2]
    assert asst["tool_calls"] == [{"function": {"name": "query_belief", "arguments": {"radius": 5}}}]
    assert body["messages"][3]["tool_name"] == "query_belief"
    assert turn.stop_reason == "tool_use" and turn.tool_calls[0].input == {"x": 1, "y": 2}
    assert turn.usage == {"input_tokens": 50, "output_tokens": 9} and turn.malformed == []


def test_ollama_text_tool_call_and_string_args():
    r1 = oll({"content": '<tool_call>{"name": "pick_fruit", "arguments": {"belief_id": 3}}</tool_call>'})
    r2 = oll({"content": "", "tool_calls": [{"function": {"name": "goto", "arguments": '{"x": 1, "y": 2}'}}]})
    with FakeServer([r1, r2], tags=["qwen2.5:7b-instruct"]) as srv:
        be = OllamaBackend({"host": srv.url})
        t1, t2 = be.chat("S", MSGS, TOOLS), be.chat("S", MSGS, TOOLS)
    assert t1.tool_calls[0].name == "pick_fruit" and t1.tool_calls[0].input == {"belief_id": 3}
    assert t2.tool_calls[0].input == {"x": 1, "y": 2}


def test_ollama_constrained_mode_uses_format_schema():
    env = json.dumps({"thought": "go", "tool_calls": [{"name": "goto", "arguments": {"x": 0, "y": 0}}]})
    with FakeServer([oll({"content": env})], tags=["qwen2.5:7b-instruct"]) as srv:
        be = OllamaBackend({"host": srv.url, "mode": "constrained"})
        turn = be.chat("S", MSGS, TOOLS)
        body = srv.requests[0]["body"]
    assert "tools" not in body and body["format"]["required"] == ["thought", "tool_calls"]
    assert "Reply with ONE JSON object" in body["messages"][0]["content"]
    assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "user"]
    assert "TOOL RESULT query_belief" in body["messages"][3]["content"]
    assert turn.tool_calls[0].name == "goto" and turn.text == "go"


def test_ollama_unreachable_and_missing_model_errors(monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    be = OllamaBackend({"host": f"http://127.0.0.1:{free_port()}", "probe_timeout_s": 0.3})
    with pytest.raises(BackendError) as ei:
        be.chat("S", MSGS, TOOLS)
    assert ei.value.kind == "unavailable" and "ollama serve" in str(ei.value) and "OLLAMA_HOST" in str(ei.value)
    with FakeServer([], tags=["llama3.1:8b"]) as srv:
        with pytest.raises(BackendError) as ei:
            OllamaBackend({"host": srv.url, "model": "qwen2.5:7b-instruct"}).chat("S", MSGS, TOOLS)
    assert "ollama pull qwen2.5:7b-instruct" in str(ei.value)


def test_ollama_host_candidates(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0")
    c = host_candidates("auto")
    assert c[0] == "http://127.0.0.1:11434" and "http://localhost:11434" in c
    assert host_candidates("172.20.0.1") == ["http://172.20.0.1:11434"]
    assert host_candidates("http://win:9999/") == ["http://win:9999"]


# ------------------------------------------------------------------ openai compatible
def oai(content=None, tool_calls=None, finish="stop"):
    return {"id": "x", "model": "Qwen/Qwen2.5-7B-Instruct",
            "choices": [{"index": 0, "finish_reason": finish,
                         "message": {"role": "assistant", "content": content, "tool_calls": tool_calls}}],
            "usage": {"prompt_tokens": 70, "completion_tokens": 12}}


def test_openai_compat_native_payload_and_parse():
    tc = [{"id": "call_9", "type": "function", "function": {"name": "goto", "arguments": "{\"x\": 1, \"y\": 2}"}}]
    with FakeServer([oai(None, tc, "tool_calls")]) as srv:
        be = OpenAICompatBackend({"base_url": srv.url + "/v1", "model": "Qwen/Qwen2.5-7B-Instruct"})
        be.tool_schemas_original = ORIG
        turn = be.chat("S", MSGS, TOOLS)
        req = srv.requests[0]
    assert req["path"] == "/v1/chat/completions"
    assert req["headers"]["Authorization"] == "Bearer none"
    b = req["body"]
    assert b["tool_choice"] == "auto" and b["temperature"] == 0.0 and b["stream"] is False
    asst = b["messages"][2]
    assert asst["tool_calls"][0]["function"]["arguments"] == json.dumps({"radius": 5})   # JSON string
    assert b["messages"][3] == {"role": "tool", "tool_call_id": "c1", "content": "{\"count\": 0}"}
    assert turn.tool_calls[0].id == "call_9" and turn.tool_calls[0].input == {"x": 1, "y": 2}
    assert turn.stop_reason == "tool_use" and turn.usage["input_tokens"] == 70


@pytest.mark.parametrize("mode,key", [("response_format", "response_format"), ("guided_json", "guided_json"),
                                      ("json_schema", "json_schema")])
def test_openai_compat_constrained_modes(mode, key):
    env = json.dumps({"thought": "", "tool_calls": [{"name": "unload", "arguments": {}}]})
    with FakeServer([oai(env)]) as srv:
        be = OpenAICompatBackend({"base_url": srv.url + "/v1", "mode": mode, "api_key": "sk-local"})
        turn = be.chat("S", MSGS, TOOLS)
        b = srv.requests[0]["body"]
    assert key in b and "tools" not in b
    sch = b[key]["json_schema"]["schema"] if key == "response_format" else b[key]
    assert sch["properties"]["tool_calls"]["type"] == "array"
    assert srv.requests[0]["headers"]["Authorization"] == "Bearer sk-local"
    assert turn.tool_calls[0].name == "unload"


def test_openai_compat_refuses_claude():
    with pytest.raises(ValueError):
        OpenAICompatBackend({"model": "claude-opus-5-5"})
    with pytest.raises(ValueError):
        OpenAICompatBackend({"base_url": "https://api.anthropic.com/v1"})


def test_openai_compat_http_errors():
    with FakeServer([(500, {"error": "boom"}), {"weird": 1}]) as srv:
        be = OpenAICompatBackend({"base_url": srv.url + "/v1"})
        with pytest.raises(BackendError) as e1:
            be.chat("S", MSGS, TOOLS)
        with pytest.raises(BackendError) as e2:
            be.chat("S", MSGS, TOOLS)
    assert e1.value.kind == "api_status" and e1.value.status == 500
    assert e2.value.kind == "bad_response"
    be = OpenAICompatBackend({"base_url": f"http://127.0.0.1:{free_port()}/v1", "timeout_s": 1})
    with pytest.raises(BackendError) as e3:
        be.chat("S", MSGS, TOOLS)
    assert e3.value.kind == "connection"


def test_malformed_then_retry_with_feedback_end_to_end():
    """Small-model failure modes: bad JSON args, unknown tool, schema violation,
    then garbage text; the agent returns is_error results / FORMAT ERROR and
    the model recovers."""
    bad_args = [{"id": "a", "type": "function", "function": {"name": "goto", "arguments": "{x: 1"}}]
    unknown = [{"id": "b", "type": "function", "function": {"name": "teleport", "arguments": "{}"}}]
    good = [{"id": "c", "type": "function", "function": {"name": "goto", "arguments": "{\"x\": 1, \"y\": 1}"}}]
    with FakeServer([oai(None, bad_args, "tool_calls"), oai(None, unknown, "tool_calls"),
                     oai('I think {"name": "goto", "arguments": {x:1}}'), oai(None, good, "tool_calls")]) as srv:
        be = OpenAICompatBackend({"base_url": srv.url + "/v1"})
        be.tool_schemas_original = ORIG
        sys = robot_system_prompt("r", "small_4w", ("harvest",), NAMES)
        s1 = AgentSession(be, sys, TOOLS, max_format_retries=1, max_inner_steps=4)
        r1 = s1.run_decision(state_message({"t": 0}), ex)
        # one retry allowed: bad args -> feedback -> unknown tool -> retries exhausted, results owed
        assert r1.malformed == 2 and r1.format_retries == 1 and r1.llm_calls == 2
        assert r1.calls[0]["malformed"] and r1.calls[1]["name"] == "teleport" and r1.calls[1]["malformed"]
        assert s1.pending and s1.pending[0]["is_error"]
        fb = srv.requests[1]["body"]["messages"][-1]
        assert fb["role"] == "tool" and fb["content"].startswith("ERROR: Malformed call")
        s2 = AgentSession(be, sys, TOOLS, max_format_retries=1)
        r2 = s2.run_decision(state_message({"t": 1}), ex)
        assert r2.format_retries == 1 and r2.calls[-1]["ok"] and r2.calls[-1]["name"] == "goto"
        assert "FORMAT ERROR" in srv.requests[3]["body"]["messages"][-1]["content"]
        assert check_history(s1.history) == [] and check_history(s2.history) == []


# ------------------------------------------------------------------ hf_local
def test_hf_local_text_mode_prompt_and_parse():
    seen = []

    def gen(chat, tools):
        seen.append((chat, tools))
        return '{"thought": "pick", "tool_calls": [{"name": "pick_fruit", "arguments": {"belief_id": 2}}]}'
    be = HFLocalBackend({"model": "Qwen/Qwen2.5-0.5B-Instruct"}, generate_fn=gen)
    be.tool_schemas_original = ORIG
    turn = be.chat("SYS", MSGS, TOOLS)
    chat, tools = seen[0]
    assert tools is None and chat[0]["role"] == "system"
    assert "SYS" in chat[0]["content"] and '"name": "<tool>"' in chat[0]["content"]
    assert all(m["role"] in ("system", "user", "assistant") for m in chat)
    assert json.loads(chat[2]["content"])["tool_calls"][0]["name"] == "query_belief"
    assert turn.tool_calls[0].input == {"belief_id": 2} and turn.text == "pick"


def test_hf_local_native_template_render_and_qwen_tags():
    be = HFLocalBackend({"use_native_template_tools": "true"},
                        generate_fn=lambda chat, tools: '<tool_call>\n{"name": "unload", "arguments": {}}\n</tool_call>')
    chat = be.render("S", MSGS, TOOLS, native=True)
    assert chat[2]["tool_calls"][0]["function"]["arguments"] == {"radius": 5}      # dict for HF templates
    assert chat[3]["role"] == "tool"
    turn = be.chat("S", MSGS, TOOLS)
    assert turn.tool_calls[0].name == "unload"


def test_hf_local_missing_transformers_is_clear(monkeypatch):
    import builtins
    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "transformers":
            raise ImportError("no transformers")
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(BackendError) as ei:
        HFLocalBackend({}).chat("S", MSGS, TOOLS)
    assert ei.value.kind == "dependency" and "pip install transformers" in str(ei.value)


def test_brain_with_ollama_server_down_falls_back():
    from agsim.control.brains.llm import LLMBrain
    from tests.unit.control_agentic.test_brain_e2e import SKILLS, SPEC, TASKS, reset_world, run
    reset_world(TASKS)
    # if_unavailable: keep -> backend kept, every decision falls back to the mock policy
    b = LLMBrain({"backend": "ollama", "host": f"http://127.0.0.1:{free_port()}", "probe_timeout_s": 0.2,
                  "sync": True, "decision_period": 1.0, "if_unavailable": "keep"},
                 robot_id="h0", spec=SPEC, skills=SKILLS)
    run(b, 3.0, [])
    assert b.trace[0]["fallback"] == "unavailable" and b.trace[0]["calls"]
    assert b.llm_metrics()["fallbacks"] >= 1


def test_brain_unavailable_backend_swapped_to_mock_up_front():
    """Default if_unavailable: mock -> probe at construction, one clear log line, mock backend."""
    import logging
    from agsim.control.brains import llm as llm_mod
    from agsim.control.brains.llm import LLMBrain
    from tests.unit.control_agentic.test_brain_e2e import SKILLS, SPEC, TASKS, reset_world, run
    reset_world(TASKS)
    records = []
    h = logging.Handler(logging.WARNING)
    h.emit = records.append                    # some pytest plugins turn propagation off
    llm_mod.log.addHandler(h)
    try:
        b = LLMBrain({"backend": "ollama", "host": f"http://127.0.0.1:{free_port()}", "probe_timeout_s": 0.2,
                      "sync": True, "decision_period": 1.0}, robot_id="h0", spec=SPEC, skills=SKILLS)
    finally:
        llm_mod.log.removeHandler(h)
    lines = [r.getMessage() for r in records if "unavailable" in r.getMessage()]
    assert len(lines) == 1 and "MOCK" in lines[0] and "ollama" in lines[0] and "ollama serve" in lines[0]
    assert b.backend_name == "mock" and b.llm_metrics()["requested"].startswith("ollama")
    run(b, 3.0, [])
    assert b.trace and not b.trace[0]["fallback"] and "fallback from ollama" in b.status_text
    with pytest.raises(RuntimeError):
        LLMBrain({"backend": "ollama", "host": f"http://127.0.0.1:{free_port()}", "probe_timeout_s": 0.2,
                  "if_unavailable": "error"}, robot_id="h0", spec=SPEC, skills=SKILLS)


def test_probes_offline():
    from agsim.control.llm.backends.anthropic_backend import AnthropicBackend
    from agsim.control.llm.backends.hf_local import HFLocalBackend
    from agsim.control.llm.backends.openai_compat import OpenAICompatBackend
    ok, why = OpenAICompatBackend({"base_url": f"http://127.0.0.1:{free_port()}/v1", "probe_timeout_s": 0.2}).probe()
    assert not ok and "not reachable" in why
    assert HFLocalBackend({}, generate_fn=lambda *a, **k: "").probe() == (True, "")
    assert AnthropicBackend({}, client=object()).probe() == (True, "")      # injected client
