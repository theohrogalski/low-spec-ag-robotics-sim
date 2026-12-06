"""Ground navigation: lane-graph planning, goto convergence, tracking error
bounds, Ackermann turning-radius constraint, LiDAR obstacle stop."""
import math

import numpy as np
import pytest

from fakes import FakeOrchard, FakeRobot, Harness, make_spec
from agsim.control.nav import (PathTracker, TrackerParams, map_view, plan_ground_path,
                               segment_circles_clear)
from agsim.control.skills import make_skill
from agsim.core.types import Pose

O = FakeOrchard()


def _densify(path, step=0.05):
    pts = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        n = max(int(np.linalg.norm(b - a) / step), 1)
        pts += [a + (b - a) * k / n for k in range(1, n + 1)]
    return np.array(pts)


@pytest.mark.parametrize("i_from,i_to", [(0, 2), (0, 3), (1, 2), (3, 0)])
def test_lane_graph_path_is_collision_free(i_from, i_to):
    mv = map_view(O.prior_map)
    s = np.array([7.0, O.lane_y[i_from]])
    g = np.array([9.5, O.lane_y[i_to]])
    path = plan_ground_path(mv, s, g, half_width=0.35)
    c, r = mv.ground_obstacles(0.35)
    for a, b in zip(path[:-1], path[1:]):
        assert segment_circles_clear(a, b, c, r)
    assert np.allclose(path[0], s) and np.allclose(path[-1], g)


@pytest.mark.parametrize("kind", ["small_4w", "tank", "large_4w"])
@pytest.mark.parametrize("goal_lane,goal_x", [(0, 10.0), (2, 9.0), (3, 6.0)])
def test_goto_converges(kind, goal_lane, goal_x):
    r = FakeRobot(make_spec(kind), Pose(4.5, O.lane_y[1], 0, 0, 0, 0))
    h = Harness(r, O)
    sk = make_skill("goto", {"x": goal_x, "y": O.lane_y[goal_lane]}, spec=r.spec)
    h.run(sk, 150)
    assert sk.status == "success", sk.result
    d = math.hypot(r.pose.x - goal_x, r.pose.y - O.lane_y[goal_lane])
    assert d < (0.75 if kind == "large_4w" else 0.25)
    # never inside a trunk/canopy obstacle (trunk circle 0.3 m + half width)
    tr = np.array(h.traj)[:, :2]
    txy = np.array([t["pos"][:2] for t in O.trees])
    dmin = np.min(np.linalg.norm(tr[:, None] - txy[None], axis=2))
    assert dmin > 0.3 + 0.5 * r.spec.footprint[1] - 0.05, dmin


def test_goto_final_yaw_skid_steer():
    r = FakeRobot(make_spec("small_4w"), Pose(4.5, O.lane_y[1], 0, 0, 0, 0))
    sk = make_skill("goto", {"x": 8.0, "y": O.lane_y[1], "yaw": math.pi / 2}, spec=r.spec)
    Harness(r, O).run(sk, 60)
    assert sk.status == "success" and abs(math.remainder(r.pose.yaw - math.pi / 2, 2 * math.pi)) < 0.1


@pytest.mark.parametrize("mode", ["pure_pursuit", "stanley"])
def test_path_tracking_error_bound(mode):
    """Unicycle starting 0.4 m off an L-shaped path (90 deg corner at s=12 m) with
    0.3 rad heading error: after settling (3 s) |cte| < 0.15 m on straights
    (s outside [10.5, 15.5]), < 0.35 m everywhere incl. the corner, RMS < 0.12 m."""
    path = np.array([[0.0, 0.0], [12.0, 0.0], [12.0, 8.0]])
    tr = PathTracker(path, TrackerParams(max_speed=1.0, max_yaw_rate=1.2, mode=mode))
    x, y, yaw, dt = 0.0, 0.4, -0.3, 0.05
    errs, t = [], 0.0
    for _ in range(int(40 / dt)):
        v, w, info = tr.step(x, y, yaw, 1.0)
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        yaw += w * dt
        t += dt
        errs.append((t, abs(info["cte"]), info["s"]))
        if info["dgoal"] < 0.1:
            break
    e = np.array(errs)
    straight = (e[:, 0] > 3.0) & ((e[:, 2] < 10.5) | (e[:, 2] > 15.5))
    assert e[e[:, 0] > 3.0, 1].max() < 0.35
    assert e[straight, 1].max() < 0.15, e[straight, 1].max()
    assert math.sqrt(np.mean(e[e[:, 0] > 3.0, 1] ** 2)) < 0.12
    assert math.hypot(x - 12, y - 8) < 0.3


def test_ackermann_respects_min_turning_radius():
    """Every command of the Ackermann platform satisfies v >= 0 and |wz| <= v / Rmin
    (property over random goals in open headland and across lanes)."""
    rng = np.random.default_rng(3)
    spec = make_spec("large_4w")
    R = spec.params["wheelbase"] / math.tan(spec.params["max_steer"])
    n_ok = 0
    for k in range(6):
        r = FakeRobot(spec, Pose(4.5, O.lane_y[k % 4], 0, 0, 0, float(rng.uniform(-math.pi, math.pi)) * (k > 2)))
        gl = int(rng.integers(0, 4))
        goal = {"x": float(rng.uniform(6, 11)), "y": O.lane_y[gl]}
        sk = make_skill("goto", goal, spec=spec)
        Harness(r, O).run(sk, 150)
        v = np.array([c[0] for c in r.cmd_log])
        w = np.array([c[1] for c in r.cmd_log])
        assert np.all(v >= -1e-9)
        assert np.all(np.abs(w) <= v / R + 1e-9), np.max(np.abs(w) - v / R)
        n_ok += sk.status == "success"
    assert n_ok >= 5


def test_lidar_obstacle_stop_and_blocked():
    r = FakeRobot(make_spec("small_4w"), Pose(4.5, O.lane_y[1], 0, 0, 0, 0))
    obstacle = (8.0, O.lane_y[1], 0.3)
    h = Harness(r, O, obstacles=[obstacle], lidar=True)
    sk = make_skill("goto", {"x": 10.5, "y": O.lane_y[1]}, spec=r.spec, ctx={"blocked_timeout": 3.0})
    h.run(sk, 60)
    assert sk.status == "failure" and sk.result["reason"] == "blocked"
    gap = (obstacle[0] - obstacle[2]) - (r.pose.x + 0.5)
    assert 0.05 < gap < 0.35 + 1.0 * 0.8 + 0.1, gap   # stop box = 0.35 m + 1 s * v


def test_obstacle_cleared_resumes():
    r = FakeRobot(make_spec("tank"), Pose(4.5, O.lane_y[1], 0, 0, 0, 0))
    h = Harness(r, O, obstacles=[(8.0, O.lane_y[1], 0.3)], lidar=True)
    sk = make_skill("goto", {"x": 10.5, "y": O.lane_y[1]}, spec=r.spec)

    def clear(hh, o, c, s):
        if hh.t > 6.0:
            hh.obstacles = []
    h.run(sk, 60, on_step=clear)
    assert sk.status == "success"
