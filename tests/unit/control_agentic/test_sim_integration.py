"""Agentic brains against the *real* skill library / executive / Simulation:
task attribution, per-fruit belief events, the hybrid ``llm`` decider, the
mock policy's choices on real observations (scout, pick by belief id, unload
when full, recharge when low) and a short real-sim run."""
import copy
import os
import sys
import warnings

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "control_classical"))
from fakes import FakeFruits, FakeOrchard, FakeRobot, Harness, make_belief, make_spec  # noqa: E402

from agsim.control.brains.llm import LLMBrain, task_for_call  # noqa: E402
from agsim.control.llm.backends.mock import robot_policy  # noqa: E402
from agsim.core.registry import build  # noqa: E402
from agsim.core.types import Pose, Task  # noqa: E402

O = FakeOrchard()
CFG = os.path.join(os.path.dirname(__file__), "..", "..", "..", "configs", "scenarios", "small_test.yaml")


def test_task_for_call():
    tasks = [{"id": 1, "kind": "scout_tree", "tree_id": 3, "side": 0, "fruit_ids": []},
             {"id": 2, "kind": "harvest_fruit", "tree_id": -1, "side": 0, "fruit_ids": [7, 8]},
             {"id": 3, "kind": "harvest_tree_side", "tree_id": 5, "side": -1, "fruit_ids": []},
             {"id": 4, "kind": "unload", "tree_id": -1, "side": 0, "fruit_ids": []}]
    assert task_for_call("pick_fruit", {"belief_id": 8}, tasks) == 2
    assert task_for_call("pick_fruit", {"belief_id": 99}, tasks) == -1          # opportunistic pick
    assert task_for_call("scan_tree", {"tree_id": 3, "side": -1}, tasks) == 1   # side 0 = both
    assert task_for_call("pick_visible", {"tree_id": 5, "side": 1}, tasks) == -1
    assert task_for_call("pick_visible", {"tree_id": 5, "side": -1}, tasks) == 3
    assert task_for_call("unload", {}, tasks) == 4
    assert task_for_call("recharge", {}, tasks) == -1                          # not a task step
    assert task_for_call("hover_or_wait", {"seconds": 1}, tasks) == -1


def _harness(tasks, pts=((7.4, 3.0, 1.4), (8.6, 3.0, 1.2))):
    spec = make_spec("small_4w")
    r = FakeRobot(spec, Pose(3.5, O.lane_y[1], 0, 0, 0, 0))
    f = FakeFruits(list(pts), tree_id=[8, 9][:len(pts)])
    return spec, r, Harness(r, O, f, make_belief(list(pts), tree_id=[8, 9][:len(pts)]), tasks=tasks)


def _kinds(b):
    return [e.kind for e in b.outbox]


def test_llm_brain_real_skills_emit_belief_ids():
    task = Task(id=11, kind="harvest_fruit", fruit_ids=[0, 1], assigned_to="r0", status="assigned")
    spec, r, h = _harness([task])
    b = build("brain", {"type": "llm", "backend": "mock", "decision_period": 0.5}, robot_id="r0", spec=spec)
    h.run(b, 150, until=lambda hh: "task_done" in _kinds(b) or "task_failed" in _kinds(b))
    picks = [e for e in b.outbox if e.kind == "fruit_picked"]
    assert sorted(e.data["belief_id"] for e in picks) == [0, 1], _kinds(b)
    assert all(e.task_id == 11 for e in picks) and r.payload == 2
    done = [e for e in b.outbox if e.kind == "task_done"]
    assert len(done) == 1 and done[0].task_id == 11
    assert b.llm_metrics()["validator_rejections"] == 0


@pytest.mark.parametrize("btype", ["hybrid", "rl"])
def test_hybrid_llm_decider_closed_loop(btype):
    task = Task(id=5, kind="harvest_fruit", fruit_ids=[0, 1], assigned_to="r0", status="assigned")
    spec, r, h = _harness([task])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b = build("brain", {"type": btype, "decider": {"type": "llm", "backend": "mock", "decision_period": 0.5}},
                  robot_id="r0", spec=spec)
    h.run(b, 150, until=lambda hh: "task_done" in _kinds(b) or "task_failed" in _kinds(b))
    k = _kinds(b)
    assert k.count("fruit_picked") == 2 and "task_done" in k and r.payload == 2, (k, b.trace[-6:])
    assert k.count("task_done") == 1                       # executive and LLM never both close it
    assert "thought" in k and "tool_call" in k             # planner events reach the outbox
    from agsim.control.llm.bench import collect_llm_metrics

    class _Sim:
        brains = {"r0": b}

        def metrics(self):
            return {}
    g = collect_llm_metrics(_Sim())["llm"]
    assert len(g) == 1 and next(iter(g)).startswith("mock:") and next(iter(g.values()))["decisions"] >= 2


def test_hybrid_hot_swap_fsm_to_llm_decider():
    task = Task(id=6, kind="harvest_fruit", fruit_ids=[0, 1], assigned_to="r0", status="assigned")
    spec, r, h = _harness([task])
    b = build("brain", {"type": "hybrid", "decider": "fsm"}, robot_id="r0", spec=spec)
    h.run(b, 2.0)
    b.set_decider({"type": "llm", "backend": "mock", "decision_period": 0.5})
    b.decider.reset(h.obs(), b.mem)
    h.run(b, 150, until=lambda hh: "task_done" in _kinds(b) or "task_failed" in _kinds(b))
    assert r.payload == 2 and "task_done" in _kinds(b)


# ---------------------------------------------------------------- real Simulation
@pytest.fixture(scope="module")
def sim():
    from agsim.core.config import load_config
    from agsim.core.sim import Simulation
    cfg = load_config(CFG)
    for n in ("scout", "harvester"):
        cfg["brains"][n] = {"type": "llm", "backend": "mock", "control_hz": 20}
    cfg["recording"] = {"enabled": False}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = Simulation(cfg)
        s.run(8.0)
    yield s
    s.close()


def _decide(sim, rid, tasks=None, battery=None, payload=None):
    obs = copy.copy(sim.observation(rid))
    if tasks is not None:
        obs.tasks = tasks
    if battery is not None:
        obs.battery = battery
    if payload is not None:
        obs.payload = payload
    b = LLMBrain({"backend": "mock"}, robot_id=rid, spec=obs.spec)
    b.reset(obs)
    _, state = b._snapshot(obs)
    calls, _ = robot_policy(state, {t["name"]: t for t in b.tools}, {"low_battery": 0.2})
    return calls, state, obs


def test_real_sim_runs_with_llm_brains(sim):
    for rid, b in sim.brains.items():
        m = b.llm_metrics()
        assert m["decisions"] >= 2 and m["validator_rejections"] == 0 and m["backend_errors"] == 0, (rid, m)
    names = {c["name"] for b in sim.brains.values() for d in b.trace for c in d["calls"]}
    assert names & {"scan_tree", "pick_visible", "pick_fruit"}


def test_mock_policy_on_real_obs_scout(sim):
    calls, _, _ = _decide(sim, "scout_0", [Task(id=900, kind="scout_tree", tree_id=2, side=0,
                                                assigned_to="scout_0", status="assigned")])
    assert calls == [("scan_tree", {"tree_id": 2, "side": 1})]


def test_mock_policy_on_real_obs_pick_by_belief_id(sim):
    bv = sim.belief.view()
    assert bv.m > 0
    ids = [int(i) for i in np.argsort(np.linalg.norm(bv.est_pos[:, :2] - sim.observation("harvester_0").pose_est
                                                    .position[:2], axis=1))[:2]]
    calls, state, _ = _decide(sim, "harvester_0", [Task(id=901, kind="harvest_fruit", fruit_ids=ids,
                                                        assigned_to="harvester_0", status="assigned")])
    assert calls == [("pick_fruit", {"belief_id": ids[0]})]
    assert task_for_call("pick_fruit", {"belief_id": ids[0]}, state["tasks"]) == 901


def test_mock_policy_on_real_obs_unload_and_recharge(sim):
    obs = sim.observation("harvester_0")
    cap = int(obs.payload_capacity)
    assert cap > 0
    t = [Task(id=902, kind="harvest_tree_side", tree_id=1, side=1, assigned_to="harvester_0", status="assigned")]
    calls, _, _ = _decide(sim, "harvester_0", t, payload=cap)
    assert calls and calls[0][0] == "unload"
    calls, _, _ = _decide(sim, "harvester_0", t, battery=0.1)
    assert calls and calls[0][0] == "recharge"
    calls, _, _ = _decide(sim, "harvester_0", t)
    assert calls and calls[0][0] == "pick_visible" and calls[0][1]["tree_id"] == 1


def test_mock_policy_on_real_obs_drone_picker(sim):
    calls, _, obs = _decide(sim, "picker_drone_0", [])
    assert int(obs.payload_capacity) == 0                       # drones carry one fruit to a bin
    assert calls and calls[0][0] in ("query_belief", "hover_or_wait")


def test_llm_brain_pick_visible_events_once_per_fruit():
    """pick_visible: each pick reported once with its belief id (drained per pick, not again at the end)."""
    x, y = 7.4, 3.6
    pts = [(x - 0.3, y - 0.55, 1.2), (x, y - 0.6, 1.5), (x + 0.3, y - 0.5, 1.8), (x, y + 0.6, 1.5)]
    spec = make_spec("small_4w")
    r = FakeRobot(spec, Pose(3.5, O.lane_y[1], 0, 0, 0, 0))
    task = Task(id=12, kind="harvest_tree_side", tree_id=8, side=-1, assigned_to="r0", status="assigned")
    h = Harness(r, O, FakeFruits(pts, tree_id=[8] * 4), make_belief(pts, tree_id=[8] * 4), tasks=[task])
    b = build("brain", {"type": "llm", "backend": "mock", "decision_period": 0.5}, robot_id="r0", spec=spec)
    h.run(b, 200, until=lambda hh: "task_done" in _kinds(b) or "task_failed" in _kinds(b))
    picks = [e.data.get("belief_id") for e in b.outbox if e.kind == "fruit_picked"]
    assert sorted(picks) == [0, 1, 2] and r.payload == 3, (_kinds(b), b.trace[-3:])
