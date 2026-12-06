"""Regression tests for the harvest-debug bugs found 2026-12-06 (docs/worklog/agent_core.md)."""
import math

import numpy as np

from fakes import FakeFruits, FakeOrchard, FakeRobot, Harness, make_belief, make_spec
from agsim.coordination.base import BeliefStatus
from agsim.control.nav import _aisle_point, map_view, plan_drone_route, drone_safe_altitude
from agsim.control.skills import camera_yaw_offset, has_side_cameras, make_skill
from agsim.core.types import Pose

O = FakeOrchard()
MV = map_view(O.prior_map)


def test_camera_yaw_offset_ignores_optical_and_wrist_frames():
    """B2: the optical frame (yaw -pi/2 by REP-103) or the wrist camera was used as the
    base camera direction, so scans pointed the camera 90 deg away from the canopy."""
    spec = make_spec("small_4w")
    spec.sensor_frames = {"arm0_wrist_camera_link": ((0, 0, 0), (0, 0, 1.0)),
                          "camera_optical_frame": ((0.2, 0, 1), (-math.pi / 2, 0, -math.pi / 2)),
                          "front_cam": ((0.2, 0, 1), (0, 0, 0.0))}
    assert camera_yaw_offset(spec) == 0.0
    spec.sensor_frames["camera_link"] = ((0.2, 0, 1), (0, 0, 0.25))
    assert camera_yaw_offset(spec) == 0.25


def test_side_cameras_only_for_armed_ground_robots():
    """B6: armed ground robots scan with side detectors (no spin in the narrow aisle)."""
    assert has_side_cameras(make_spec("small_4w"))
    assert not has_side_cameras(make_spec("small_4w", n_arms=0))
    assert not has_side_cameras(make_spec("drone", caps=frozenset({"fly", "harvest"})))


def test_pick_visible_ignores_unconfirmed_tracks():
    """B12: single-sighting CANDIDATE tracks (mostly foliage false positives) were
    picked and each cost a full approach; only CONFIRMED/ASSIGNED are pick targets."""
    x, y = 7.4, 3.6
    pts = [(x, y - 0.6, 1.5), (x + 0.3, y - 0.5, 1.8)]
    spec = make_spec("small_4w")
    r = FakeRobot(spec, Pose(3.5, O.lane_y[1], 0, 0, 0, 0))
    f = FakeFruits(pts, tree_id=[8, 8])
    b = make_belief(pts, tree_id=[8, 8], status=[BeliefStatus.CANDIDATE, BeliefStatus.CONFIRMED])
    sk = make_skill("pick_visible", {"tree_id": 8, "side": -1, "max_fruits": 10}, spec=spec)
    Harness(r, O, f, b).run(sk, 200)
    assert sk.status == "success", sk.result
    assert sk.result["picked"] == 1 and f.on_tree[0] and not f.on_tree[1]


def test_drone_low_route_stays_in_the_aisle():
    """B11 / aisle egress: a drone below canopy height inside the (inflated) canopy zone
    used to push_out() to the headland or between trees in a row, then climb and cruise.
    Egress/descent points now lie on the aisle centreline, and short aisle moves go direct."""
    ly = O.lane_y[1]
    p = np.array([7.0, ly + 0.5])
    ap = _aisle_point(MV, p)
    assert ap is not None and abs(ap[1] - ly) < 1e-6 and abs(ap[0] - 7.0) < 1e-6
    assert _aisle_point(MV, np.array([7.0, O.row_y[1]])) is None   # in the row itself
    safe = drone_safe_altitude(MV, 1.0)
    legs = plan_drone_route(MV, np.array([6.0, ly + 0.4, 1.5]), np.array([8.0, ly - 0.4, 1.4]), safe)
    assert all(lg.target[2] < safe - 0.5 for lg in legs), [(lg.phase, lg.target) for lg in legs]
    for lg in legs[:-1]:
        assert abs(lg.target[1] - ly) < 0.5
