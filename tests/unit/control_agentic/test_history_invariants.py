"""Message-history invariants of AgentSession (property test over random
scripted traces), rollback on backend failure, retry-with-feedback,
context trimming."""
import random

import pytest

from agsim.control.llm.agent import AgentSession, ToolOutcome
from agsim.control.llm.backends.mock import ScriptedBackend
from agsim.control.llm.types import (AssistantTurn, ToolCall, block_get, check_history, message_blocks,
                                     tool_result_ids, tool_use_ids)

TOOLS = [{"name": n, "description": n, "input_schema": {"type": "object", "properties": {},
                                                         "additionalProperties": False, "required": []}}
         for n in ("act", "query", "done")]


def executor(call):
    if call.name == "act":
        return ToolOutcome('{"accepted": true}', ends_turn=True)
    if call.name == "query":
        return ToolOutcome('{"x": 1}')
    if call.name == "done":
        return ToolOutcome("no such task", is_error=True)
    return ToolOutcome("unknown", is_error=True)


def random_turn(rng):
    r = rng.random()
    if r < 0.08:
        return {"raise": rng.choice(["rate_limit", "connection", "api_status"])}
    if r < 0.14:
        return {"text": "hmm", "stop_reason": rng.choice(["refusal", "max_tokens"]),
                "tool_calls": [{"name": "act"}] if rng.random() < .5 else []}
    if r < 0.2:
        return AssistantTurn(text="garbled {", malformed=["undecodable"], raw_content=[{"type": "text", "text": "garbled {"}])
    calls = [{"name": rng.choice(["act", "query", "done", "bogus"])} for _ in range(rng.randrange(0, 4))]
    for c in calls:
        if rng.random() < 0.1:
            c["malformed"] = "bad json"
    return {"text": "t", "tool_calls": calls}


def check_owed(sess):
    """After a decision: pending results answer exactly the last assistant turn's tool_uses."""
    if not sess.history:
        assert sess.pending == []
        return
    last = sess.history[-1]
    if last["role"] == "assistant":
        uses = tool_use_ids(last)
        assert sorted(b["tool_use_id"] for b in sess.pending) == sorted(uses)
    else:
        assert sess.pending == []


@pytest.mark.parametrize("seed", range(150))
def test_random_traces_keep_invariants(seed):
    rng = random.Random(seed)
    script = [random_turn(rng) for _ in range(60)]
    be = ScriptedBackend({"script": script})
    sess = AgentSession(be, "sys", TOOLS, max_inner_steps=rng.choice([1, 2, 4]),
                        max_history_messages=rng.choice([6, 12, 1000]), keep_recent=rng.choice([3, 5]))
    for d in range(25):
        sess.run_decision(f"<state>{{\"t\": {d}}}</state>", executor)
        assert check_history(sess.history) == [], check_history(sess.history)
        check_owed(sess)
    # every request the backend saw was itself a valid history ending in a user turn
    for req in be.requests:
        msgs = req["messages"]
        assert check_history(msgs) == []
        assert msgs[-1]["role"] == "user"
        uses = tool_use_ids(msgs[-2]) if len(msgs) > 1 else []
        assert sorted(tool_result_ids(msgs[-1])) == sorted(uses)


def test_all_results_of_one_turn_in_single_user_message_and_error_flag():
    be = ScriptedBackend({"script": [
        {"tool_calls": [{"name": "query", "id": "a"}, {"name": "done", "id": "b"}, {"name": "zzz", "id": "c"}]},
        {"tool_calls": [{"name": "act", "id": "d"}]}]})
    sess = AgentSession(be, "sys", TOOLS)
    rec = sess.run_decision("<state>{}</state>", executor)
    user = sess.history[2]
    res = {block_get(b, "tool_use_id"): b for b in message_blocks(user)}
    assert set(res) == {"a", "b", "c"}
    assert not res["a"].get("is_error") and res["b"]["is_error"] and res["c"]["is_error"]
    assert [p["tool_use_id"] for p in sess.pending] == ["d"]
    assert rec.llm_calls == 2
    # next decision delivers the owed result before the state text
    sess.run_decision("<state>{}</state>", executor)
    blocks = message_blocks(sess.history[4])
    assert blocks[0]["type"] == "tool_result" and blocks[0]["tool_use_id"] == "d"
    assert blocks[-1]["type"] == "text"


def test_backend_error_rolls_back_and_reowes():
    be = ScriptedBackend({"script": [{"tool_calls": [{"name": "act", "id": "x"}]}, {"raise": "connection"},
                                     {"text": "ok"}]})
    sess = AgentSession(be, "sys", TOOLS)
    sess.run_decision("s1", executor)
    n = len(sess.history)
    rec = sess.run_decision("s2", executor)
    assert rec.error_kind == "connection" and len(sess.history) == n
    assert [p["tool_use_id"] for p in sess.pending] == ["x"]
    sess.run_decision("s3", executor)
    assert check_history(sess.history) == []
    assert tool_result_ids(sess.history[2]) == ["x"]


def test_malformed_text_triggers_one_format_retry():
    be = ScriptedBackend({"script": [
        AssistantTurn(text="{oops", malformed=["undecodable"], raw_content=[{"type": "text", "text": "{oops"}]),
        {"tool_calls": [{"name": "act"}]}]})
    sess = AgentSession(be, "sys", TOOLS, max_format_retries=1)
    rec = sess.run_decision("s", executor)
    assert rec.format_retries == 1 and rec.malformed == 1
    assert "FORMAT ERROR" in sess.history[2]["content"][0]["text"]
    assert rec.calls[0]["name"] == "act"


def test_malformed_call_gets_error_result_and_retry():
    be = ScriptedBackend({"script": [{"tool_calls": [{"name": "act", "malformed": "bad json", "id": "m"}]},
                                     {"tool_calls": [{"name": "act", "id": "g"}]}]})
    sess = AgentSession(be, "sys", TOOLS)
    rec = sess.run_decision("s", executor)
    r = message_blocks(sess.history[2])[0]
    assert r["is_error"] and "Malformed" in r["content"]
    assert rec.format_retries == 1 and rec.calls[-1]["ok"]


def test_refusal_does_not_execute_tools():
    seen = []
    be = ScriptedBackend({"script": [{"stop_reason": "refusal", "tool_calls": [{"name": "act", "id": "r"}]}]})
    sess = AgentSession(be, "sys", TOOLS)
    rec = sess.run_decision("s", lambda c: seen.append(c) or ToolOutcome("x"))
    assert rec.aborted == "refusal" and seen == []
    assert sess.pending[0]["is_error"]


def test_trim_strips_thinking_and_converts_orphans():
    class Thinking:
        type = "thinking"
        thinking = ""
        signature = "sig"
    script = []
    for i in range(30):
        t = AssistantTurn(tool_calls=[ToolCall(id=f"u{i}", name="act", input={})], stop_reason="tool_use",
                          raw_content=[Thinking(), {"type": "tool_use", "id": f"u{i}", "name": "act", "input": {}}])
        script.append(t)
    sess = AgentSession(ScriptedBackend({"script": script}), "sys", TOOLS, max_history_messages=10, keep_recent=4)
    checked = 0
    for d in range(30):
        rec = sess.run_decision(f"s{d}", executor)
        assert check_history(sess.history) == []
        assert len(sess.history) <= 12
        if rec.trimmed:
            checked += 1
            assert "trimmed" in sess.history[0]["content"][0]["text"]
            for m in sess.history[:-2]:      # retained turns; the new assistant turn keeps its block
                assert not any(block_get(b, "type") == "thinking" for b in message_blocks(m))
    assert sess.n_trims > 0 and checked == sess.n_trims
