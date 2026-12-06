"""Brains: registry, FSM closed loop (tasks -> skills -> events), scout,
battery / unload monitors, BT == FSM differential test, hybrid plug-in."""
import zlib

import numpy as np
import pytest

from fakes import FakeFruits, FakeOrchard, FakeRobot, Harness, make_belief, make_spec
from agsim.control.base import Observation
from agsim.control.executive import LatchedDecider, SkillCall
from agsim.control.skills import SKILLS
from agsim.core.registry import available, build
from agsim.core.types import Pose, Task, Twist
from agsim.robots.base import Command

O = FakeOrchard()


def test_registry_has_classical_brains():
    names = available("brain")
    for n in ("fsm", "bt", "mpc", "hybrid"):
        assert n in names


def _kinds(brain):
    return [e.kind for e in brain.outbox]


@pytest.mark.parametrize("btype", ["fsm", "bt", "mpc", "hybrid"])
def test_harvest_task_closed_loop(btype):
    pts = [(7.4, 3.0, 1.4), (8.6, 3.0, 1.2)]
    spec = make_spec("small_4w")
    r = FakeRobot(spec, Pose(3.5, O.lane_y[1], 0, 0, 0, 0))
    f = FakeFruits(pts, tree_id=[8, 9])
    b = make_belief(pts, tree_id=[8, 9])
    task = Task(id=11, kind="harvest_fruit", fruit_ids=[0, 1], assigned_to="r0", status="assigned")
    h = Harness(r, O, f, b, tasks=[task])
    brain = build("brain", {"type": btype}, robot_id="r0", spec=spec)
    h.run(brain, 150, until=lambda hh: "task_done" in _kinds(brain))
    k = _kinds(brain)
    assert k.count("fruit_picked") == 2 and "task_done" in k, (k, brain.trace[-5:])
    assert r.payload == 2
    ev = [e for e in brain.outbox if e.kind == "task_done"][0]
    assert ev.task_id == 11


def test_harvest_task_failed_when_unreachable():
    spec = make_spec("small_4w")
    r = FakeRobot(spec, Pose(3.5, O.lane_y[1], 0, 0, 0, 0))
    pts = [(7.4, 3.0, 3.7)]
    task = Task(id=3, kind="harvest_fruit", fruit_ids=[0], assigned_to="r0", status="assigned")
    h = Harness(r, O, FakeFruits(pts), make_belief(pts), tasks=[task])
    brain = build("brain", "fsm", robot_id="r0", spec=spec)
    h.run(brain, 5)
    fails = [e for e in brain.outbox if e.kind == "task_failed"]
    assert len(fails) == 1 and fails[0].data["reason"] == "unreachable"


def test_scout_drone_fsm_scans_both_sides():
    tree = O.trees[8]
    x, y = tree["pos"][:2]
    pts = [(x, y - 0.5, 1.5), (x, y + 0.5, 1.8), (x + 0.3, y + 0.5, 2.4)]
    spec = make_spec("drone")
    r = FakeRobot(spec, Pose(1.0, O.lane_y[1], 0.3, 0, 0, 0))
    b = make_belief(np.zeros((0, 3)))
    task = Task(id=5, kind="scout_tree", tree_id=8, side=0, assigned_to="r0", status="assigned")
    h = Harness(r, O, FakeFruits(pts, tree_id=[8] * 3), b, tasks=[task], scan_belief=True, cam_range=2.0)
    brain = build("brain", "fsm", robot_id="r0", spec=spec)
    h.run(brain, 300, until=lambda hh: "task_done" in _kinds(brain))
    assert "task_done" in _kinds(brain)
    res = [e for e in brain.outbox if e.kind == "task_done"][0].data["results"]
    assert [x["skill"] for x in res] == ["scan_tree", "scan_tree"]
    assert sum(x["new_fruit"] for x in res) == 3 and b.m == 3


def test_auto_scout_without_tasks():
    spec = make_spec("drone")
    r = FakeRobot(spec, Pose(1.0, O.lane_y[1], 0.3, 0, 0, 0))
    brain = build("brain", {"type": "fsm", "auto_scout_delay": 1.0}, robot_id="r0", spec=spec)
    h = Harness(r, O)
    h.run(brain, 60)
    started = [s[1] for s in brain.started_log]
    assert started and started[0].startswith("scan_tree(side=1, tree_id=0)")


def test_low_battery_recharge_and_unload():
    spec = make_spec("small_4w", payload_capacity=3)
    r = FakeRobot(spec, Pose(3.5, O.lane_y[1], 0, 0, 0, 0), battery=0.15)
    r.payload = 3
    brain = build("brain", "bt", robot_id="r0", spec=spec)
    h = Harness(r, O)
    h.run(brain, 200, until=lambda hh: hh.r.payload == 0 and len(brain.started_log) >= 2
          and brain.current is None)
    k = _kinds(brain)
    assert k.count("low_battery") == 1 and k.count("need_unload") == 1
    seq = [s[1] for s in brain.started_log]
    assert seq[0].startswith("recharge") and any(s.startswith("unload") for s in seq)
    assert r.battery >= 0.95 and r.payload == 0


# ------------------------------------------------------------------ BT vs FSM differential test
def _stub_lib():
    """Every skill replaced by a stub finishing after 3 ticks with a
    deterministic pseudo-random outcome (hash of name, params, t)."""
    lib = {}
    for name, cls in SKILLS.items():
        def on_start(self, obs):
            self.n = 0

        def step(self, obs):
            self.n += 1
            if self.n >= 3:
                h = zlib.crc32(f"{self.name}{sorted(self.params.items())}{obs.t:.2f}".encode()) % 100
                if h < 75:
                    self.succeed(picked=True, belief_id=self.params.get("belief_id", -1), soc=obs.battery,
                                 details=[], new_fruit=1, n_detections=2)
                else:
                    self.fail("blocked", picked=False, belief_id=self.params.get("belief_id", -1))
            return Command(twist=Twist())
        lib[name] = type("Stub_" + name, (cls,), {"on_start": on_start, "step": step,
                                                   "supports": classmethod(lambda c, s: (True, ""))})
    return lib


def _scenario(seed, n=400, dt=0.05):
    rng = np.random.default_rng(seed)
    spec = make_spec("small_4w" if seed % 3 else "drone", payload_capacity=4,
                     caps=frozenset({"scout", "fly"}) if seed % 3 == 0 else None)
    tasks, next_id = [], 0
    battery, payload = 1.0, 0
    obs_seq = []
    belief = make_belief(np.zeros((6, 3)))
    for k in range(n):
        t = k * dt
        u = rng.random()
        if u < 0.03:
            kind = rng.choice(["scout_tree", "harvest_fruit", "harvest_tree_side", "goto", "unload", "transport"])
            tasks.append(Task(id=next_id, kind=str(kind), tree_id=int(rng.integers(0, 6)), side=int(rng.choice([-1, 0, 1])),
                              fruit_ids=[int(x) for x in rng.integers(0, 6, int(rng.integers(1, 4)))],
                              target=np.array([rng.uniform(0, 10), rng.uniform(0, 8), 1.5]), assigned_to="r0",
                              status="assigned"))
            next_id += 1
        elif u < 0.045 and tasks:
            tasks.pop(int(rng.integers(0, len(tasks))))
        battery = max(0.05, battery - rng.uniform(0, 0.004))
        if rng.random() < 0.01:
            battery = 1.0
        if rng.random() < 0.02:
            payload = int(rng.integers(0, 5))
        obs_seq.append(Observation(
            t=t, robot_id="r0", spec=spec, pose_est=Pose(1, 1, 1.0, 0, 0, 0), pose_cov=np.eye(6), twist_est=Twist(),
            battery=battery, payload=payload, payload_capacity=4, joint_pos=np.zeros(6), ee_pos=np.zeros(3),
            tool_state="open", held_fruit=-1, sensors={}, new_msgs={}, tasks=[tk for tk in tasks], belief=belief,
            prior_map=O.prior_map, peers={}))
    return spec, obs_seq


@pytest.mark.parametrize("seed", range(40))
def test_bt_and_fsm_make_identical_decisions(seed):
    """Oracle/differential: on identical scripted observation streams the BT
    (composed from the default tree spec) and the hand-written FSM start the
    same skills at the same times and emit the same events."""
    spec, seq = _scenario(seed)
    lib = _stub_lib()
    fsm = build("brain", {"type": "fsm", "auto_scout_delay": 2.0}, robot_id="r0", spec=spec)
    bt = build("brain", {"type": "bt", "auto_scout_delay": 2.0}, robot_id="r0", spec=spec)
    fsm.skills = lib
    bt.skills = lib
    for o in seq:
        fsm.act(o)
        bt.act(o)
    assert fsm.started_log == bt.started_log
    assert [(e.t, e.kind, e.task_id) for e in fsm.outbox] == [(e.t, e.kind, e.task_id) for e in bt.outbox]
    assert len(fsm.started_log) > 3            # scenario is non-trivial


def test_differential_scenarios_cover_all_branches():
    kinds = set()
    for seed in range(40):
        spec, seq = _scenario(seed)
        b = build("brain", {"type": "fsm", "auto_scout_delay": 2.0}, robot_id="r0", spec=spec)
        b.skills = _stub_lib()
        for o in seq:
            b.act(o)
        kinds |= {s[3] for s in b.started_log}
        kinds |= {s[1].split("(")[0] for s in b.started_log}
    assert {"task", "recharge", "unload", "scout", "scan_tree", "pick_fruit", "pick_visible", "goto"} <= kinds


# ------------------------------------------------------------------ hybrid plug-in
class ScriptedPlanner(LatchedDecider):
    """Stand-in for an LLM planner: waits 'thinking' ticks, then picks a call."""

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.calls = 0

    def choose(self, obs, mem):
        self.calls += 1
        if self.calls < 3:
            return None
        return SkillCall.make("goto", {"x": 8.0, "y": O.lane_y[1]}, -1, "plan")


def test_hybrid_with_plugged_decider():
    spec = make_spec("tank")
    r = FakeRobot(spec, Pose(4.5, O.lane_y[1], 0, 0, 0, 0))
    brain = build("brain", {"type": "hybrid", "decider": "test_brains:ScriptedPlanner"}, robot_id="r0", spec=spec)
    Harness(r, O).run(brain, 20, until=lambda hh: brain.mem.last is not None)
    assert brain.mem.last["status"] == "success" and abs(r.pose.x - 8.0) < 0.3
    brain.set_decider("bt")
    assert type(brain.decider).__name__ == "BTDecider"


def test_invalid_call_from_decider_is_reported_not_raised():
    class Bad(LatchedDecider):
        def choose(self, obs, mem):
            return SkillCall.make("goto", {"x": 1.0}, -1, "plan")      # missing y
    spec = make_spec("tank")
    from agsim.control.brains.hybrid import HybridBrain
    brain = HybridBrain({"type": "hybrid"}, robot_id="r0", spec=spec, decider=Bad())
    Harness(FakeRobot(spec, Pose(4.5, O.lane_y[1], 0, 0, 0, 0)), O).run(brain, 0.2)
    assert brain.mem.last["result"]["reason"] == "invalid"
