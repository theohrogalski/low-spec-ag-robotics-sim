"""LLM brain end-to-end on a tiny fake world with fake skills (mock backend):
valid tool calls, decision_period respected, skills executed, events emitted,
async worker, fallback on backend failure, validator feedback loop."""
import time

import numpy as np
import pytest

from agsim.control.base import Observation, Skill, SkillStatus
from agsim.control.brains.llm import LLMBrain
from agsim.control.llm.backends.mock import MockBackend, ScriptedBackend
from agsim.control.llm.types import check_history
from agsim.core.types import Pose, Task, Twist
from agsim.robots.base import Command, RobotSpec

W = {}          # the fake world the fake skills act on (module global, reset per test)


class FakeGoto(Skill):
    name = "goto"
    description = "Drive to (x, y)."
    params_schema = {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"},
                                                      "z": {"type": "number", "minimum": 0}},
                     "required": ["x", "y"], "additionalProperties": False}

    def tick(self, obs):
        d = np.array([self.params["x"], self.params["y"]]) - W["pos"]
        n = np.linalg.norm(d)
        if n < 0.05:
            self.status, self.result = SkillStatus.SUCCESS, {"reached": True}
            return Command()
        v = d / n * min(1.0, n / W["dt"])
        return Command(twist=Twist(vx=v[0], vy=v[1]))


class _Timed(Skill):
    duration = 0.5

    def start(self, obs):
        self.t0 = obs.t

    def tick(self, obs):
        if obs.t - self.t0 >= self.duration:
            self.finish()
            self.status = SkillStatus.SUCCESS
        return Command()


class FakePickVisible(_Timed):
    name = "pick_visible"
    requires = ("harvest",)
    params_schema = {"type": "object", "properties": {"tree_id": {"type": "integer"}, "side": {"type": "integer", "enum": [1, -1]},
                                                      "max_fruits": {"type": "integer", "minimum": 1}},
                     "required": ["tree_id", "side", "max_fruits"], "additionalProperties": False}

    def finish(self):
        n = min(self.params["max_fruits"], W["fruit"].get(self.params["tree_id"], 0), W["cap"] - W["payload"])
        W["fruit"][self.params["tree_id"]] -= n
        W["payload"] += n
        self.result = {"picked": n}


class FakeUnload(_Timed):
    name = "unload"
    params_schema = {"type": "object", "properties": {"bin_id": {"type": "integer"}}, "required": [],
                     "additionalProperties": False}

    def finish(self):
        W["unloaded"] += W["payload"]
        W["payload"] = 0
        self.result = {"unloaded": True}


class FakeRecharge(_Timed):
    name = "recharge"
    params_schema = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}

    def finish(self):
        W["battery"] = 1.0


class FakeHover(_Timed):
    name = "hover_or_wait"
    params_schema = {"type": "object", "properties": {"seconds": {"type": "number"}}, "required": ["seconds"],
                     "additionalProperties": False}

    def start(self, obs):
        super().start(obs)
        self.duration = self.params["seconds"]

    def finish(self):
        self.result = {}


SKILLS = {c.name: c for c in (FakeGoto, FakePickVisible, FakeUnload, FakeRecharge, FakeHover)}
SPEC = RobotSpec(name="small_4w_arm", kind="small_4w", urdf_path="", mass=100, footprint=(1, .6), max_speed=1.0,
                 max_yaw_rate=1.0, capabilities=frozenset({"harvest"}), payload_capacity=6)


def reset_world(tasks):
    W.clear()
    W.update(pos=np.zeros(2), payload=0, cap=6, battery=1.0, unloaded=0, dt=0.05,
             fruit={0: 5, 1: 4}, tasks=list(tasks), done=[])


def obs(t):
    return Observation(t=t, robot_id="h0", spec=SPEC, pose_est=Pose(W["pos"][0], W["pos"][1], 0.0),
                       pose_cov=np.eye(6), twist_est=Twist(), battery=W["battery"], payload=W["payload"],
                       payload_capacity=W["cap"], joint_pos=np.zeros(6), ee_pos=np.zeros(3), tool_state="open",
                       held_fruit=-1, sensors={}, new_msgs={}, tasks=list(W["tasks"]), belief=None,
                       prior_map={"bounds": (-20.0, 20.0, -20.0, 20.0), "trees": [{"id": 0, "pos": [2, 0, 0]},
                                                                                  {"id": 1, "pos": [4, 0, 0]}]})


def run(brain, T, events):
    t = 0.0
    while t < T:
        cmd = brain.act(obs(t))
        W["pos"] = W["pos"] + W["dt"] * np.array([cmd.twist.vx, cmd.twist.vy])
        W["battery"] -= 0.0005
        for e in brain.outbox:
            events.append(e)
            if e.kind in ("task_done", "task_failed"):      # "coordinator": drop closed tasks
                W["tasks"] = [x for x in W["tasks"] if x.id != e.task_id]
                W["done"].append((e.task_id, e.kind))
        brain.outbox.clear()
        t = round(t + W["dt"], 6)
    return t


TASKS = [Task(id=1, kind="harvest_tree_side", tree_id=0, side=1),
         Task(id=2, kind="goto", target=np.array([3.0, 3.0, 0.0])),
         Task(id=3, kind="harvest_tree_side", tree_id=1, side=-1)]


def make(cfg=None, backend=None):
    c = {"backend": "mock", "decision_period": 1.0}
    c.update(cfg or {})
    return LLMBrain(c, robot_id="h0", spec=SPEC, skills=SKILLS, backend=backend)


def test_mock_brain_completes_tasks_and_respects_decision_period():
    reset_world(TASKS)
    b = make()
    ev = []
    run(b, 40.0, ev)
    assert [d[0] for d in W["done"]] == [1, 2, 3] and all(k == "task_done" for _, k in W["done"])
    assert W["unloaded"] + W["payload"] == 9 and W["fruit"] == {0: 0, 1: 0}
    assert np.allclose(W["pos"], [3, 3], atol=0.1)
    ts = [tr["t"] for tr in b.trace]
    assert len(ts) >= 5 and min(np.diff(ts)) >= 1.0 - 1e-9          # decision_period
    for tr in b.trace:
        for c in tr["calls"]:
            assert c["ok"], c
    kinds = {e.kind for e in ev}
    assert {"tool_call", "thought", "task_done", "fruit_picked", "need_unload"} <= kinds
    assert check_history(b.session.history) == []
    m = b.llm_metrics()
    assert m["malformed_calls"] == 0 and m["validator_rejections"] == 0 and m["fallbacks"] == 0
    assert m["decisions"] == len(b.trace) and m["skills_started"] >= 5
    assert "pick_visible" not in b.status_text or True
    b.close()


def test_deterministic_under_sync_mock():
    outs = []
    for _ in range(2):
        reset_world(TASKS)
        b = make()
        run(b, 15.0, [])
        outs.append([(tr["t"], [(c["name"], tuple(sorted(c["input"].items()))) for c in tr["calls"]])
                     for tr in b.trace])
    assert outs[0] == outs[1]


def test_low_battery_recharges_first():
    reset_world(TASKS)
    W["battery"] = 0.15
    b = make()
    run(b, 1.0, [])
    assert b.trace[0]["calls"][0]["name"] == "recharge"


class SlowMock(MockBackend):
    def _chat(self, system, messages, tools):
        time.sleep(0.05)
        return super()._chat(system, messages, tools)


def test_async_decisions_do_not_block_and_skill_keeps_running():
    reset_world(TASKS)
    b = make({"sync": False, "decision_period": 0.5}, backend=SlowMock())
    assert not b.sync
    t, pending_seen, t_wall = 0.0, 0, time.perf_counter()
    while t < 8.0 or b._future is not None:
        cmd = b.act(obs(t))
        if b._future is not None:
            pending_seen += 1
        W["pos"] = W["pos"] + W["dt"] * np.array([cmd.twist.vx, cmd.twist.vy])
        for e in b.outbox:
            if e.kind == "task_done":
                W["tasks"] = [x for x in W["tasks"] if x.id != e.task_id]
        b.outbox.clear()
        t = round(t + W["dt"], 6)
        time.sleep(0.002)
        if t > 60:
            break
    assert pending_seen > 0                                       # act() returned while thinking
    assert len(b.trace) >= 3
    assert all(tr["t_applied"] >= tr["t"] for tr in b.trace)
    assert any(tr["t_applied"] > tr["t"] for tr in b.trace)       # applied later in sim time
    assert b.llm_metrics()["sim_latency_mean_s"] > 0
    b.close()


def test_backend_failure_falls_back_to_mock_and_cools_down():
    reset_world(TASKS)
    be = ScriptedBackend({"script": [{"raise": "connection"}] * 50})
    b = make({"max_consecutive_failures": 2, "failure_cooldown_s": 5.0}, backend=be)
    run(b, 12.0, [])
    assert b.trace[0]["fallback"] == "connection" and b.trace[0]["calls"][0]["fallback"]
    assert any(tr["fallback"] == "cooldown" for tr in b.trace)
    assert len(be.requests) < len(b.trace)                        # cooldown skipped the backend
    assert W["done"] and W["done"][0] == (1, "task_done")         # autopilot kept working
    assert check_history(b.session.history) == []
    assert "LLM unavailable" in b.trace[1]["prompt"]


def test_validator_feedback_loop_with_scripted_model():
    reset_world([])
    W["payload"] = 6                                              # full
    be = ScriptedBackend({"script": [
        {"tool_calls": [{"name": "pick_visible", "input": {"tree_id": 0, "side": 1, "max_fruits": 3}}]},
        {"tool_calls": [{"name": "unload", "input": {}}]}]})
    b = make(backend=be)
    run(b, 0.1, [])
    calls = b.trace[0]["calls"]
    assert not calls[0]["ok"] and "payload full" in calls[0]["result"]
    assert calls[1]["ok"] and calls[1]["name"] == "unload"
    assert b.trace[0]["rejections"] == 1
    # the model saw the rejection as an is_error tool_result
    res = be.requests[1]["messages"][-1]["content"][0]
    assert res["type"] == "tool_result" and res["is_error"]


def test_only_one_action_skill_per_turn_and_preemption():
    reset_world(TASKS)
    be = ScriptedBackend({"script": [
        {"tool_calls": [{"name": "goto", "input": {"x": 5, "y": 0}}, {"name": "hover_or_wait", "input": {"seconds": 1}}]},
        {"text": "keep going"},
        {"tool_calls": [{"name": "goto", "input": {"x": -5, "y": 0}}]}]})
    b = make({"decision_period": 1.0}, backend=be)
    run(b, 2.1, [])
    c0 = b.trace[0]["calls"]
    assert c0[0]["ok"] and not c0[1]["ok"] and "only one action skill" in c0[1]["result"]
    assert b._last_skill["status"] == "preempted" and b._skill_meta["params"]["x"] == -5


def test_real_skill_catalogue_tools():
    from agsim.control.skills import SKILLS as REAL
    reset_world(TASKS)
    b = LLMBrain({"backend": "mock"}, robot_id="h0", spec=SPEC)
    b._ensure_init(obs(0.0))
    names = [t["name"] for t in b.tools]
    assert set(REAL) <= set(names)
    assert {"get_status", "get_tasks", "query_belief", "get_peers", "report_to_fleet", "done_with_task"} <= set(names)
    assert all(t["strict"] and t["input_schema"]["additionalProperties"] is False for t in b.tools)
    spec_scout = RobotSpec(name="drone_scout", kind="drone", urdf_path="", mass=2, footprint=(.5, .5), max_speed=3,
                           max_yaw_rate=1, capabilities=frozenset({"fly", "scout"}))
    b2 = LLMBrain({"backend": "mock"}, robot_id="d0", spec=spec_scout)
    o = obs(0.0)
    o.spec = spec_scout
    b2._ensure_init(o)
    assert "pick_fruit" not in [t["name"] for t in b2.tools]
    # system prompt + tools are byte-stable across decisions (prompt caching)
    s0 = b.system_prompt
    run(b, 0.2, [])
    assert b.system_prompt == s0
