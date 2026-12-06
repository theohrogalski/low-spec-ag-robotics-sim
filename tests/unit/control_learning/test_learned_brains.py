"""Learned brains (rl / diffusion / vla): registry, construction without a
checkpoint (warning, never raise), closed-loop harvest on the classical test
harness with the shipped checkpoints, VLA backend fallback and hot-swap."""
import os
import sys
import warnings

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "control_classical"))
from fakes import FakeFruits, FakeOrchard, FakeRobot, Harness, make_belief, make_spec  # noqa: E402

from agsim.control.learning import checkpoint as ckpt  # noqa: E402
from agsim.core.registry import available, build  # noqa: E402
from agsim.core.types import Pose, Task  # noqa: E402
from agsim.robots.base import Command  # noqa: E402

O = FakeOrchard()
LEARNED = ("rl", "diffusion", "vla")


def _harness(tasks=None, pts=((7.4, 3.0, 1.4), (8.6, 3.0, 1.2))):
    spec = make_spec("small_4w")
    r = FakeRobot(spec, Pose(3.5, O.lane_y[1], 0, 0, 0, 0))
    f = FakeFruits(list(pts), tree_id=[8, 9][:len(pts)])
    b = make_belief(list(pts), tree_id=[8, 9][:len(pts)])
    return spec, r, Harness(r, O, f, b, tasks=tasks or [])


def test_registry_has_learned_brains():
    from agsim.control import brains
    names = available("brain")
    for n in LEARNED:
        assert n in names and n not in brains.IMPORT_ERRORS


@pytest.mark.parametrize("btype", LEARNED)
def test_construct_without_checkpoint_warns_and_runs(btype):
    spec, r, h = _harness()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        brain = build("brain", {"type": btype, "checkpoint": "does_not_exist.pt"}, robot_id="r0", spec=spec)
    assert any("not found" in str(x.message) for x in w)
    assert brain.loaded is False
    h.run(brain, 2.0)                                    # must not raise
    assert isinstance(brain.act(h.obs()), Command)


FULL = {"rl_phases": ["servo", "grasp", "detach"], "close_dist": 0.045}   # fake gripper closes at once


@pytest.mark.parametrize("extra", [{}, FULL], ids=["pull_only", "full_pick"])
@pytest.mark.parametrize("btype,ck", [("rl", "ppo_pick.pt"), ("diffusion", "diffusion_pick.pt")])
def test_learned_pick_brain_harvests_on_harness(btype, ck, extra):
    if not (ckpt.MODELS_DIR / ck).exists():
        pytest.skip(f"models/{ck} not trained")
    task = Task(id=11, kind="harvest_fruit", fruit_ids=[0, 1], assigned_to="r0", status="assigned")
    spec, r, h = _harness([task])
    brain = build("brain", {"type": btype, **extra}, robot_id="r0", spec=spec)
    assert brain.loaded
    kinds = lambda: [e.kind for e in brain.outbox]  # noqa: E731
    h.run(brain, 150, until=lambda hh: "task_done" in kinds() or "task_failed" in kinds())
    assert brain.n_override_ticks > 0                    # the learned policy actually drove the pick
    assert kinds().count("fruit_picked") >= 1, (kinds(), brain.trace[-5:])
    assert r.payload >= 1


def test_override_false_is_pure_classical():
    task = Task(id=1, kind="harvest_fruit", fruit_ids=[0], assigned_to="r0", status="assigned")
    spec, r, h = _harness([task], pts=((7.4, 3.0, 1.4),))
    brain = build("brain", {"type": "rl", "override": False}, robot_id="r0", spec=spec)
    h.run(brain, 80, until=lambda hh: any(e.kind == "task_done" for e in brain.outbox))
    assert brain.n_override_ticks == 0 and r.payload == 1


def _ee_obs():
    from agsim.sensors.msgs import Header
    from agsim.sensors.msgs import ImageMsg
    spec, r, h = _harness()
    o = h.obs()
    img = ImageMsg(Header(o.t, "cam"), np.zeros((72, 96, 3), np.uint8), np.eye(3))
    o.new_msgs = {"cam": img}
    o.sensors = {"cam": img}
    o.instruction = "pick the ripest apple on the left tree"
    return spec, o


def test_vla_ee_mode_unavailable_backend_falls_back():
    spec, o = _ee_obs()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        brain = build("brain", {"type": "vla", "vla_backend": "openvla_http",
                                "backend_cfg": {"url": "http://127.0.0.1:9", "timeout_s": 0.2}},
                      robot_id="r0", spec=spec)
        brain.reset(o)
        cmd = brain.act(o)
    assert brain.mode == "ee" and isinstance(cmd, Command) and cmd.ee_target is not None
    assert brain.active_backend in ("builtin(fallback)", "hold")
    assert any("openvla_http" in str(x.message) for x in w)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hold = build("brain", {"type": "vla", "vla_backend": "lerobot", "fallback": "hold",
                               "backend_cfg": {"repo_id": "x/y"}}, robot_id="r0", spec=spec)
        hold.reset(o)
        c = hold.act(o)
    assert hold.active_backend == "hold" or hold.adapter is not None
    np.testing.assert_allclose(c.ee_target, o.ee_pos, atol=0.2)


def test_vla_skill_mode_without_instruction_uses_fsm_tasks():
    task = Task(id=2, kind="harvest_fruit", fruit_ids=[0], assigned_to="r0", status="assigned")
    spec, r, h = _harness([task], pts=((7.4, 3.0, 1.4),))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        brain = build("brain", {"type": "vla"}, robot_id="r0", spec=spec)
    h.run(brain, 80, until=lambda hh: any(e.kind == "task_done" for e in brain.outbox))
    assert r.payload == 1


def test_hybrid_hot_swap_decider_to_learned_shell():
    """Hot-swap: a running hybrid brain switches decider fsm -> bt without reset."""
    task = Task(id=4, kind="harvest_fruit", fruit_ids=[0], assigned_to="r0", status="assigned")
    spec, r, h = _harness([task], pts=((7.4, 3.0, 1.4),))
    brain = build("brain", {"type": "hybrid", "decider": "fsm"}, robot_id="r0", spec=spec)
    h.run(brain, 3.0)
    brain.set_decider("bt")
    h.run(brain, 80, until=lambda hh: any(e.kind == "task_done" for e in brain.outbox))
    assert r.payload == 1
