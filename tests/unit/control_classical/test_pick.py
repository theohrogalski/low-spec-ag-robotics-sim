"""pick_fruit / pick_visible state machine: success with perfect sensing,
graceful degradation with the correct failure reason."""
import numpy as np
import pytest

from fakes import FakeFruits, FakeOrchard, FakeRobot, Harness, make_belief, make_spec
from agsim.coordination.base import BeliefStatus
from agsim.control.skills import make_skill
from agsim.core.types import Pose

O = FakeOrchard()
FRUIT = (7.4, 3.0, 1.4)                 # tree 8 (row 1, y=3.6), south face, lane 1 (y=1.8)


def _run(kind="small_4w", fruit=FRUIT, belief_pos=None, T=120, on_step=None, payload=0, **fkw):
    drone = kind == "drone"
    spec = make_spec(kind, caps=frozenset({"fly", "harvest"}) if drone else None,
                     payload_capacity=0 if drone else 20)
    r = FakeRobot(spec, Pose(3.5, O.lane_y[1], 1.5 if drone else 0.0, 0, 0, 0))
    r.payload = payload
    f = FakeFruits([fruit], tree_id=[8], **fkw)
    b = make_belief([belief_pos or fruit], tree_id=[8])
    h = Harness(r, O, f, b)
    sk = make_skill("pick_fruit", {"belief_id": 0}, spec=spec)
    h.run(sk, T, on_step=on_step)
    return sk, r, f, h


@pytest.mark.parametrize("kind", ["small_4w", "tank", "large_4w", "drone"])
def test_pick_success_perfect_sensing(kind):
    sk, r, f, h = _run(kind)
    assert sk.status == "success", sk.result
    assert sk.result["picked"] and sk.result["reason"] == "ok" and sk.result["fruit_id"] == 0
    assert r.payload == 1 and not f.on_tree[0]


def test_pick_swinging_fruit_visual_servo():
    sk, r, f, h = _run(swing_amp=0.03, swing_period=1.2)
    assert sk.status == "success", sk.result
    assert r.payload == 1


def test_pick_blocked_reports_blocked_after_trying_all_approaches():
    sk, r, f, h = _run(blocked=[True])
    assert sk.status == "failure" and sk.result["reason"] == "blocked"
    assert sk.result["approach"] != "out"        # tried alternatives
    assert f.on_tree[0] and r.payload == 0


def test_pick_unreachable_high_fruit():
    sk, r, f, h = _run(fruit=(7.4, 3.0, 3.6))
    assert sk.status == "failure" and sk.result["reason"] == "unreachable"
    assert h.t < 1.0                              # decided before driving


def test_pick_missing_fruit():
    # belief says 1.4 m, real fruit is not there (0.4 m away)
    sk, r, f, h = _run(fruit=(7.4, 3.0, 1.0), belief_pos=FRUIT)
    assert sk.status == "failure" and sk.result["reason"] == "missing"
    assert f.on_tree[0]


def test_pick_knocked_off_during_approach():
    def knock(hh, o, c, s):
        if s.phase == "pregrasp" and hh.f.anchor[0, 2] > 1.0:
            hh.f.anchor[0, 2] = hh.f.pos[0, 2] = 0.05     # fruit falls to the ground
    sk, r, f, h = _run(on_step=knock)
    assert sk.status == "failure" and sk.result["reason"] == "knocked_off"


def test_pick_slipped_retries_then_reports():
    sk, r, f, h = _run(slippery=[True])
    assert sk.status == "failure" and sk.result["reason"] == "slipped"
    assert sk.result["attempts"] == 3 and sk.result["pull_mode"] in ("axial_twist", "bend")


def test_pick_detach_failed_with_too_strong_stem():
    sk, r, f, h = _run(detach_force=[80.0])
    assert sk.status == "failure" and sk.result["reason"] == "detach_failed"


def test_pick_invalid_and_full():
    sk, r, f, h = _run(T=1)
    spec = make_spec("small_4w")
    r = FakeRobot(spec, Pose(3.5, O.lane_y[1], 0, 0, 0, 0))
    b = make_belief([FRUIT], status=[BeliefStatus.PICKED])
    s2 = make_skill("pick_fruit", {"belief_id": 0}, spec=spec)
    Harness(r, O, FakeFruits([FRUIT]), b).run(s2, 1)
    assert s2.result["reason"] == "missing"
    s3 = make_skill("pick_fruit", {"belief_id": 5}, spec=spec)
    Harness(r, O, FakeFruits([FRUIT]), make_belief([FRUIT])).run(s3, 1)
    assert s3.result["reason"] == "missing"
    sk, r, f, h = _run(payload=20, T=1)
    assert sk.result["reason"] == "payload_full"


def test_pick_visible_harvests_side():
    x, y = 7.4, 3.6
    pts = [(x - 0.3, y - 0.55, 1.2), (x, y - 0.6, 1.5), (x + 0.3, y - 0.5, 1.8), (x, y + 0.6, 1.5)]  # last: other side
    spec = make_spec("small_4w")
    r = FakeRobot(spec, Pose(3.5, O.lane_y[1], 0, 0, 0, 0))
    f = FakeFruits(pts, tree_id=[8] * 4)
    b = make_belief(pts, tree_id=[8] * 4)
    sk = make_skill("pick_visible", {"tree_id": 8, "side": -1, "max_fruits": 10}, spec=spec)
    Harness(r, O, f, b).run(sk, 200)
    assert sk.status == "success", sk.result
    assert sk.result["picked"] == 3 and sk.result["failed"] == 0
    assert f.on_tree[3] and r.payload == 3
