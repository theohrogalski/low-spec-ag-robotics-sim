"""MPPI: cost reduction vs zero-control baseline, Ackermann feasibility,
closed-loop goto with the MPPI tracker, end-effector MPPI."""
import math

import numpy as np

from fakes import FakeOrchard, FakeRobot, Harness, make_spec
from agsim.control.brains.mpc import MPPI, MPPIPathTracker, ackermann_projection, mppi_ee_step, unicycle
from agsim.control.nav import TrackerParams
from agsim.control.skills import make_skill
from agsim.core.types import Pose

O = FakeOrchard()
GOAL = np.array([5.0, 3.0])
OBST = np.array([[2.5, 1.5]])


def _cost(x, u, t):
    d = np.linalg.norm(x[:, :2] - OBST[0], axis=1)
    return np.sum((x[:, :2] - GOAL) ** 2, axis=1) + 0.01 * np.sum(u ** 2, axis=1) + 100.0 * (d < 0.6)


def _closed_loop(policy, T=12.0, dt=0.1):
    x = np.array([[0.0, 0.0, 0.0]])
    J = 0.0
    for _ in range(int(T / dt)):
        u = policy(x[0])
        x = unicycle(x, u[None], dt)
        J += float(_cost(x, u[None], 0)[0]) * dt
    return J, x[0]


def test_mppi_beats_zero_control_baseline():
    """Closed-loop accumulated cost of MPPI must be < 25 % of the zero-control
    baseline (which stays at the start, J0 = |goal|^2 * T)."""
    solver = MPPI(unicycle, _cost, 2, horizon=25, samples=256, dt=0.1, lam=1.0, sigma=(0.4, 0.8),
                  u_min=(0.0, -1.5), u_max=(1.0, 1.5), seed=1)
    J_mppi, xf = _closed_loop(solver.solve)
    J_zero, _ = _closed_loop(lambda x: np.zeros(2))
    assert J_mppi < 0.25 * J_zero, (J_mppi, J_zero)
    assert np.linalg.norm(xf[:2] - GOAL) < 0.4
    # open-loop: optimised nominal sequence cheaper than zero sequence
    U0 = np.zeros((1, 25, 2))
    s2 = MPPI(unicycle, _cost, 2, horizon=25, samples=256, dt=0.1, lam=1.0, sigma=(0.4, 0.8),
              u_min=(0.0, -1.5), u_max=(1.0, 1.5), seed=2)
    for _ in range(10):
        s2.solve(np.zeros(3))
        s2.U = np.vstack([s2.U[-1:], s2.U[:-1]])     # undo the warm-start shift: refine same problem
    assert s2.rollout_cost(np.zeros(3), s2.U[None])[0] < s2.rollout_cost(np.zeros(3), U0)[0]


def test_mppi_ackermann_projection_feasible():
    R = 3.7
    solver = MPPI(unicycle, _cost, 2, horizon=20, samples=128, dt=0.1, sigma=(0.4, 0.8), u_min=(0.0, -1.5),
                  u_max=(1.0, 1.5), project=ackermann_projection(R), seed=0)
    x = np.zeros(3)
    for _ in range(50):
        u = solver.solve(x)
        assert u[0] >= 0 and abs(u[1]) <= u[0] / R + 1e-9
        x = unicycle(x[None], u[None], 0.1)[0]


def test_mppi_goto_closed_loop():
    # skid-steer: cross-lane route through the headland; Ackermann: lane following
    # (headland reversals fall back to pure pursuit inside MPPIPathTracker, ~100 s sim -> too slow here)
    for kind, goal in (("small_4w", (9.0, O.lane_y[2])), ("large_4w", (10.5, O.lane_y[1] + 0.3))):
        r = FakeRobot(make_spec(kind), Pose(4.5, O.lane_y[1], 0, 0, 0, 0))
        sk = make_skill("goto", {"x": goal[0], "y": goal[1]}, spec=r.spec, ctx={"tracker": "mppi"})
        h = Harness(r, O)
        h.run(sk, 150)
        assert sk.status == "success", (kind, sk.result)
        assert isinstance(sk.tracker, MPPIPathTracker)
        if kind == "large_4w":
            R = r.R
            assert all(v >= -1e-9 and abs(w) <= v / R + 1e-9 for v, w in r.cmd_log)


def test_mppi_ee_step_progress_and_clearance():
    ee = np.array([0.0, 0.0, 1.0])
    tgt = np.array([0.3, 0.0, 1.0])
    nb = np.array([[0.15, 0.0, 1.0]])         # neighbour fruit right on the straight line
    dmin = np.inf
    for _ in range(60):
        nxt = mppi_ee_step(ee, tgt, nb)
        ee = ee + np.clip(nxt - ee, -0.015, 0.015)
        dmin = min(dmin, np.linalg.norm(ee - nb[0]))
    assert np.linalg.norm(ee - tgt) < 0.05
    assert dmin > 0.0
