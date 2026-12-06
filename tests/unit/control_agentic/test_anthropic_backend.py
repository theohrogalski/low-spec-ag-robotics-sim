"""Anthropic backend: exact request construction (fake client; NO real API
calls), response parsing, specific-first error mapping."""
import anthropic
import httpx2
import pytest

from agsim.control.llm.backends.anthropic_backend import AnthropicBackend
from agsim.control.llm.tools import build_tools, load_skills
from agsim.control.llm.types import BackendError


class Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class FakeMessages:
    def __init__(self, response=None, exc=None):
        self.calls, self.response, self.exc = [], response, exc

    def create(self, **kw):
        self.calls.append(kw)
        if self.exc is not None:
            raise self.exc
        return self.response


class FakeClient:
    def __init__(self, response=None, exc=None):
        self.beta = Obj(messages=FakeMessages(response, exc))


def resp(content, stop="tool_use", **kw):
    return Obj(content=content, stop_reason=stop, model="claude-opus-5-5", stop_details=kw.get("details"),
               usage=Obj(input_tokens=100, output_tokens=20, cache_read_input_tokens=80,
                         cache_creation_input_tokens=0))


TOOLS, ORIG, _ = build_tools("small_4w", ("harvest", "scout"), load_skills())
MSGS = [{"role": "user", "content": [{"type": "text", "text": "<state>{}</state>"}]}]
ALLOWED = {"model", "max_tokens", "system", "tools", "messages", "output_config", "cache_control", "betas",
           "fallbacks"}
FORBIDDEN = {"thinking", "temperature", "top_p", "top_k", "tool_choice", "budget_tokens"}


def test_request_shape_exact():
    fc = FakeClient(resp([Obj(type="text", text="ok")], "end_turn"))
    be = AnthropicBackend({}, client=fc)
    be.chat("SYSTEM", MSGS, TOOLS)
    kw = fc.beta.messages.calls[0]
    assert set(kw) == ALLOWED and not (set(kw) & FORBIDDEN)
    assert kw["model"] == "claude-opus-5-5"
    assert kw["max_tokens"] == 16000
    assert kw["system"] == [{"type": "text", "text": "SYSTEM", "cache_control": {"type": "ephemeral"}}]
    assert kw["output_config"] == {"effort": "low"}
    assert kw["betas"] == ["server-side-fallback-2026-07-01"] and kw["fallbacks"] == "default"
    assert kw["cache_control"] == {"type": "ephemeral"}
    assert kw["messages"] is MSGS
    assert len(kw["tools"]) == len(TOOLS) > 0
    for t in kw["tools"]:
        assert set(t) == {"name", "description", "input_schema", "strict"} and t["strict"] is True
        s = t["input_schema"]
        assert s["type"] == "object" and s["additionalProperties"] is False and "required" in s
        for p in s["properties"].values():          # unsupported strict constraints stripped
            assert not ({"minimum", "maximum", "exclusiveMinimum"} & set(p))


def test_config_overrides_and_fallback_toggle():
    fc = FakeClient(resp([], "end_turn"))
    be = AnthropicBackend({"model": "claude-haiku-5-5", "effort": "medium", "max_tokens": 4000,
                           "refusal_fallback": False, "cache_history": False}, client=fc)
    be.chat("S", MSGS, TOOLS)
    kw = fc.beta.messages.calls[0]
    assert kw["model"] == "claude-haiku-5-5" and kw["output_config"] == {"effort": "medium"}
    assert kw["max_tokens"] == 4000
    assert "betas" not in kw and "fallbacks" not in kw and "cache_control" not in kw


def test_parse_tool_use_keeps_full_content_and_dict_input():
    thinking = Obj(type="thinking", thinking="", signature="s")
    tu = Obj(type="tool_use", id="toolu_1", name="goto", input={"x": 1.0, "y": 2.0})
    fc = FakeClient(resp([thinking, Obj(type="text", text="Going."), tu]))
    turn = AnthropicBackend({}, client=fc).chat("S", MSGS, TOOLS)
    assert turn.stop_reason == "tool_use" and turn.text == "Going."
    assert turn.tool_calls[0].id == "toolu_1" and turn.tool_calls[0].input == {"x": 1.0, "y": 2.0}
    assert turn.raw_content[0] is thinking and len(turn.raw_content) == 3     # verbatim, thinking included
    assert turn.usage == {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 80,
                          "cache_creation_input_tokens": 0}


def test_refusal_checked_before_content():
    fc = FakeClient(resp([Obj(type="tool_use", id="t", name="goto", input={"x": 1, "y": 1})], "refusal",
                         details=Obj(category="cyber", explanation="")))
    turn = AnthropicBackend({}, client=fc).chat("S", MSGS, TOOLS)
    assert turn.stop_reason == "refusal" and turn.tool_calls == [] and "cyber" in turn.text


def _status(cls, code):
    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("boom", response=httpx2.Response(code, request=req), body=None)


@pytest.mark.parametrize("exc,kind", [
    (lambda: _status(anthropic.RateLimitError, 429), "rate_limit"),
    (lambda: _status(anthropic.InternalServerError, 500), "api_status"),
    (lambda: _status(anthropic.BadRequestError, 400), "api_status"),
    (lambda: anthropic.APIConnectionError(request=httpx2.Request("POST", "https://x")), "connection"),
    (lambda: anthropic.APITimeoutError(request=httpx2.Request("POST", "https://x")), "connection")])
def test_error_chain_maps_to_backend_error(exc, kind):
    be = AnthropicBackend({}, client=FakeClient(exc=exc()))
    with pytest.raises(BackendError) as ei:
        be.chat("S", MSGS, TOOLS)
    assert ei.value.kind == kind


def test_default_client_construction_needs_no_key_at_build_time(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    be = AnthropicBackend({})                    # lazily built: constructing the backend never calls the API
    assert be.model == "claude-opus-5-5"
