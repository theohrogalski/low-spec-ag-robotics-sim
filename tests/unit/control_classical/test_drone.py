"""Drone transit safety (property test) and scan behaviour."""
import numpy as np
import pytest

from fakes import FakeFruits, FakeOrchard, FakeRobot, Harness, make_belief, make_spec
from agsim.control.nav import TRANSIT_PHASES, drone_safe_altitude, map_view
from agsim.control.skills import make_skill
from agsim.core.types import Pose

O = FakeOrchard()
MV = map_view(O.prior_map)
TOP = MV.canopy_top()
TXY = MV.tree_xy
TR = MV.tree_r


def _free_point(rng):
    """Random point in an aisle or headland (outside canopy + 0.4 m)."""
    while True:
        p = np.array([rng.uniform(O.bounds[0] + 1, O.bounds[1] - 1), rng.uniform(O.bounds[2] + 1, O.bounds[3] - 1)])
        if np.all(np.linalg.norm(TXY - p, axis=1) > TR + 0.4):
            return p


def test_drone_never_low_inside_canopy_zone_in_transit():
    """Property (30 random missions, seeded): whenever the drone is in a transit
    phase (climb/cruise/descend) and horizontally within canopy_radius + 0.25 m
    of a trunk, its TRUE altitude is >= canopy top + 0.5 m. All missions reach the goal."""
    rng = np.random.default_rng(7)
    safe = drone_safe_altitude(MV, 1.0)
    worst = np.inf
    reached = 0
    for k in range(30):
        s, g = _free_point(rng), _free_point(rng)
        r = FakeRobot(make_spec("drone"), Pose(s[0], s[1], rng.uniform(0.5, 2.5), 0, 0, rng.uniform(-3, 3)))
        sk = make_skill("goto", {"x": float(g[0]), "y": float(g[1]), "z": float(rng.uniform(0.8, 2.5))}, spec=r.spec)
        viol = []

        def check(h, o, c, skill):
            if skill.phase in TRANSIT_PHASES:
                p = h.r.pose.position
                inside = np.any(np.linalg.norm(TXY - p[:2], axis=1) < TR + 0.25)
                if inside:
                    viol.append(p[2] - (TOP + 0.5))
        Harness(r, O).run(sk, 120, on_step=check)
        if viol:
            worst = min(worst, min(viol))
        reached += sk.status == "success"
        assert not viol or min(viol) >= 0.0, (k, min(viol))
    assert reached == 30
    assert safe >= TOP + 1.0


def test_drone_direct_flight_inside_aisle():
    """Same-aisle moves do not climb (no unnecessary transit)."""
    r = FakeRobot(make_spec("drone"), Pose(5.0, O.lane_y[1], 1.5, 0, 0, 0))
    sk = make_skill("goto", {"x": 10.0, "y": O.lane_y[1], "z": 2.0}, spec=r.spec)
    h = Harness(r, O)
    h.run(sk, 30)
    assert sk.status == "success" and [l.phase for l in sk.legs] == ["direct"]
    assert max(p[2] for p in h.traj) < 2.2


def test_scan_tree_drone_counts_new_belief_entries():
    tree = O.trees[8]                                       # row 1
    x, y = tree["pos"][:2]
    pts = [(x + dx, y - 0.5, z) for dx in (-0.3, 0.0, 0.3) for z in (1.0, 1.8, 2.6)]
    f = FakeFruits(pts, tree_id=[8] * len(pts))
    b = make_belief(np.zeros((0, 3)))
    r = FakeRobot(make_spec("drone"), Pose(3.0, O.lane_y[0], 1.0, 0, 0, 0))
    h = Harness(r, O, f, b, scan_belief=True, cam_range=2.0)
    sk = make_skill("scan_tree", {"tree_id": 8, "side": -1}, spec=r.spec)
    h.run(sk, 200)
    assert sk.status == "success", sk.result
    assert sk.result["new_fruit"] == len(pts)
    assert sk.result["n_detections"] >= len(pts)
    assert sk.result["viewpoints"] == 9


def test_scan_tree_invalid_tree():
    r = FakeRobot(make_spec("drone"), Pose(3.0, 0, 1.0, 0, 0, 0))
    sk = make_skill("scan_tree", {"tree_id": 999, "side": 1}, spec=r.spec)
    Harness(r, O).run(sk, 1)
    assert sk.status == "failure" and sk.result["reason"] == "invalid"
