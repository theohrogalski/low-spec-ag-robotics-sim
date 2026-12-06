"""Safety validator: table-driven accept/reject cases with the real skill catalogue."""
import numpy as np
import pytest

from agsim.control.llm.tools import build_tools, load_skills
from agsim.control.llm.validator import ActionValidator
from agsim.control.llm.world import WorldView, parse_bounds, parse_points

SKILLS = load_skills()


def view(kind="small_4w", caps=("harvest", "scout"), battery=0.8, payload=2, capacity=10, tasks=None):
    return WorldView(t=0.0, robot_id="r", kind=kind, capabilities=caps, pose=np.zeros(4), battery=battery,
                     payload=payload, capacity=capacity, max_speed=1.5,
                     tasks=tasks if tasks is not None else [{"id": 7, "kind": "goto"}],
                     b_ids=np.array([0, 1, 3]), b_pos=np.array([[1., 0, 1], [2, 0, 1], [3, 0, 1]]),
                     b_status=np.array([1, 0, 4], np.int8), b_ripeness=np.ones(3), b_tree=np.array([0, 0, 1]),
                     belief_m=5, trees=parse_points([{"id": 0, "pos": [0, 0, 0]}, {"id": 1, "pos": [1, 0, 0]}]),
                     bins=parse_points([{"id": 0, "pos": [9, 9, 0]}]),
                     stations=parse_points([{"id": 0, "pos": [9, 0, 0]}]),
                     bounds=parse_bounds((-10.0, 50.0, -5.0, 20.0)))


def validator(kind="small_4w", caps=("harvest", "scout")):
    _, orig, _ = build_tools(kind, caps, SKILLS)
    return ActionValidator({}, SKILLS, orig)


CASES = [
    # name, params, view kwargs, ok, reason fragment
    ("goto", {"x": 1, "y": 2}, {}, True, ""),
    ("goto", {"x": 100, "y": 2}, {}, False, "outside the orchard"),
    ("goto", {"x": 1, "y": -5.9}, {}, True, ""),                 # within 1 m margin
    ("goto", {"x": 1, "y": 2, "z": 3.0}, {}, False, "ground robot"),
    ("goto", {"x": 1, "y": 2, "speed": 3.0}, {}, False, "max_speed"),
    ("goto", {"x": 1, "y": 2, "speed": 0}, {}, False, "invalid arguments"),
    ("goto", {"x": 1}, {}, False, "missing required"),
    ("goto", {"x": 1, "y": 2, "w": 1}, {}, False, "unexpected property"),
    ("goto", {"x": "a", "y": 2}, {}, False, "expected number"),
    ("goto", {"x": 1, "y": 2}, {"battery": 0.05}, False, "battery critical"),
    ("recharge", {}, {"battery": 0.05}, True, ""),
    ("recharge", {}, {"battery": 0.99}, False, "not needed"),
    ("recharge", {"station_id": 5}, {"battery": 0.5}, False, "unknown station_id"),
    ("pick_fruit", {"belief_id": 0}, {}, True, ""),
    ("pick_fruit", {"belief_id": 3}, {}, True, ""),              # failed -> retry allowed
    ("pick_fruit", {"belief_id": 2}, {}, False, "already picked"),
    ("pick_fruit", {"belief_id": 99}, {}, False, "does not exist"),
    ("pick_fruit", {"belief_id": 0}, {"payload": 10}, False, "payload full"),
    ("pick_visible", {"tree_id": 1, "side": 1, "max_fruits": 5}, {}, True, ""),
    ("pick_visible", {"tree_id": 9, "side": 1, "max_fruits": 5}, {}, False, "unknown tree_id"),
    ("pick_visible", {"tree_id": 1, "side": 0, "max_fruits": 5}, {}, False, "invalid arguments"),
    ("pick_visible", {"tree_id": 1, "side": 1, "max_fruits": 5}, {"payload": 10}, False, "payload full"),
    ("scan_tree", {"tree_id": 0, "side": -1}, {}, True, ""),
    ("unload", {}, {}, True, ""),
    ("unload", {}, {"payload": 0}, False, "nothing to unload"),
    ("unload", {"bin_id": 3}, {}, False, "unknown bin_id"),
    ("hover_or_wait", {"seconds": 5}, {}, True, ""),
    ("hover_or_wait", {"seconds": 300}, {}, False, "seconds must be"),
    ("done_with_task", {"task_id": 7, "outcome": "success"}, {}, True, ""),
    ("done_with_task", {"task_id": 8, "outcome": "success"}, {}, False, "not one of your current tasks"),
    ("done_with_task", {"task_id": 7, "outcome": "maybe"}, {}, False, "invalid arguments"),
    ("query_belief", {"radius": 5}, {"battery": 0.01}, True, ""),
    ("query_belief", {"radius": -1}, {}, False, "radius"),
    ("query_belief", {"max_results": 500}, {}, False, "max_results"),
    ("report_to_fleet", {"message": "", "level": "info"}, {}, False, "1..500"),
    ("launch_missiles", {}, {}, False, "unknown tool"),
]


@pytest.mark.parametrize("name,params,vk,ok,frag", CASES)
def test_table(name, params, vk, ok, frag):
    got, why = validator().check(name, params, view(**vk))
    assert got is ok, why
    assert frag in why


def test_kind_and_capability_filtering():
    _, orig, names = build_tools("drone", ("fly", "scout"), SKILLS)       # scout drone: no harvest
    assert "pick_fruit" not in names and "goto" in names
    v = ActionValidator({}, SKILLS, orig)
    ok, why = v.check("pick_fruit", {"belief_id": 0}, view(kind="drone", caps=("fly", "scout")))
    assert not ok and "unknown tool" in why
    # defence in depth: even if the schema were present the capability check rejects
    _, orig2, _ = build_tools("small_4w", ("harvest",), SKILLS)
    ok, why = ActionValidator({}, SKILLS, orig2).check("pick_fruit", {"belief_id": 0},
                                                       view(kind="drone", caps=("fly", "scout")))
    assert not ok and "requires capabilities" in why


@pytest.mark.parametrize("z,ok", [(2.0, True), (0.1, False), (20.0, False)])
def test_drone_altitude(z, ok):
    _, orig, _ = build_tools("drone", ("fly", "harvest"), SKILLS)
    got, _ = ActionValidator({}, SKILLS, orig).check("goto", {"x": 0, "y": 0, "z": z},
                                                     view(kind="drone", caps=("fly", "harvest")))
    assert got is ok


def test_bounds_formats():
    assert parse_bounds((0, 10, -1, 5)) == (0, -1, 10, 5)          # Environment.bounds order
    assert parse_bounds({"xmin": 0, "xmax": 10, "ymin": -1, "ymax": 5}) == (0, -1, 10, 5)
    assert parse_bounds(np.array([[0, -1], [10, 5]])) == (0, -1, 10, 5)
    assert parse_bounds(None) is None
