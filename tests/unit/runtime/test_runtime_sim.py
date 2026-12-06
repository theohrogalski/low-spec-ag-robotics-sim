"""Simulation loop: scheduler accuracy, determinism, fruit conservation, snapshot schema, hot swaps."""
import numpy as np
import pytest

import runtime_fakes as F
from agsim.core.sim import RateTimer, Simulation, fruit_conservation_ok
from agsim.core.types import FruitState


@pytest.mark.parametrize("hz,dt,T", [(30.0, 0.01, 10.0), (20.0, 0.01, 10.0), (7.0, 0.003, 5.0),
                                     (2.0, 0.05, 20.0), (100.0, 0.01, 3.0)])
def test_rate_timer_accuracy(hz, dt, T):
    rt = RateTimer(hz)
    n = int(round(T / dt))
    fires = [k * dt for k in range(1, n + 1) if rt.due(k * dt)]
    assert abs(len(fires) - hz * T) <= 1
    gaps = np.diff(fires)
    assert gaps.max() <= 1 / hz + dt + 1e-9 and gaps.min() >= 1 / hz - dt - 1e-9


def test_rate_timer_slower_than_dt_resyncs():
    rt = RateTimer(100.0)          # period 0.01 < dt 0.05 -> fires every step, no burst
    assert sum(rt.due(k * 0.05) for k in range(1, 101)) == 100


def _metrics_wo_perf(m):
    m = dict(m)
    m.pop("perf")
    return m


def test_determinism_same_seed_identical_metrics():
    def run(seed):
        sim = Simulation(F.fake_cfg(seed=seed))
        sim.run(40.0)
        m = _metrics_wo_perf(sim.metrics())
        pos = np.array([r.state.pose.position for r in sim.robots])
        st = sim.env.fruits.state.copy()
        b = sim.belief.est_pos.copy()
        sim.close()
        return m, pos, st, b
    a, b = run(11), run(11)
    assert a[0] == b[0]
    assert np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2]) and np.array_equal(a[3], b[3])
    c = run(12)
    assert c[0] != a[0]


def test_reset_reproduces_run():
    sim = Simulation(F.fake_cfg())
    sim.run(20.0)
    m1 = _metrics_wo_perf(sim.metrics())
    sim.reset()
    assert sim.t == 0 and sim.step_count == 0 and sim.metrics()["harvested"] == 0
    sim.run(20.0)
    assert _metrics_wo_perf(sim.metrics()) == m1


def test_fruit_conservation_whole_run():
    sim = Simulation(F.fake_cfg())
    N = sim.env.fruits.n
    prev_final = 0
    final = (FruitState.IN_BIN, FruitState.DROPPED, FruitState.DAMAGED)
    for _ in range(int(120 / sim.dt)):
        sim.step()
        st = sim.env.fruits.state
        assert st.size == N and fruit_conservation_ok(sim.env)
        counts = np.bincount(st, minlength=6)
        assert counts.sum() == N
        n_final = int(np.isin(st, final).sum())
        assert n_final >= prev_final            # final states are absorbing
        prev_final = n_final
    m = sim.metrics()
    assert m["harvested"] + m["dropped"] + m["on_tree"] + m["held"] == N
    assert m["harvested"] > 20                  # the loop actually harvests
    assert m["belief_duplicates"] == 0 and m["detection_precision"] == 1.0


def test_snapshot_schema():
    sim = Simulation(F.fake_cfg())
    sim.run(5.0)
    s = sim.snapshot()
    for k in ("t", "step", "wall_fps", "robots", "fruit", "geometry_version", "belief", "tasks",
              "events", "metrics", "brain_traces"):
        assert k in s
    r = s["robots"][0]
    for k in ("id", "kind", "index", "pose", "pose_est", "link_tf", "joint_pos", "ee_pos", "tool_state",
              "held_fruit", "battery", "payload", "payload_capacity", "status", "brain", "task", "collided"):
        assert k in r
    assert r["pose"].shape == (6,) and r["pose_est"].shape == (6,)
    assert s["fruit"]["pos"] is sim.env.fruits.pos            # views, no copies
    for k in ("pos", "state", "ripeness", "radius", "bruise"):
        assert len(s["fruit"][k]) == sim.env.fruits.n
    assert s["belief"]["est_pos"].shape[1] == 3
    assert len(s["events"]) <= 50
    assert all({"id", "kind", "assigned_to", "status", "target"} <= set(t) for t in s["tasks"])
    assert set(s["brain_traces"]) == set(sim.brains)


def test_spawn_collision_free_and_inside_bounds():
    sim = Simulation(F.fake_cfg(fleet=[{"name": "g", "robot": "_fake_ground", "count": 6, "brain": "b"},
                                       {"name": "d", "robot": "_fake_drone", "count": 4, "brain": "b"}]))
    P = np.array([r.state.pose.position[:2] for r in sim.robots])
    R = np.array([r.footprint_radius() for r in sim.robots])
    b = sim.env.bounds()
    d = np.linalg.norm(P[:, None] - P[None], axis=-1) + np.eye(len(P)) * 1e9
    assert (d > R[:, None] + R[None]).all()
    assert ((P[:, 0] > b[0]) & (P[:, 0] < b[1]) & (P[:, 1] > b[2]) & (P[:, 1] < b[3])).all()
    for t in sim.env.trees():
        assert (np.linalg.norm(P - np.array(t["pos"][:2]), axis=1) > t["canopy_radius"] + R).all()


def test_observation_contents_and_peers():
    sim = Simulation(F.fake_cfg())
    sim.run(3.0)
    obs = sim.observation("ground_0")
    assert obs.robot_id == "ground_0" and obs.t == pytest.approx(3.0)
    assert "camera" in obs.sensors
    assert set(obs.peers) == {"scout_0", "drone_0"}     # comm range 100 m, all in range
    assert obs.peers["scout_0"]["stamp"] <= obs.t - 0.05 + 1e-9   # latency respected
    assert set(obs.prior_map) == {"lanes", "trees", "bins", "charging", "bounds"}
    with pytest.raises(ValueError):
        obs.belief.status[:1] = 0
    # out of comm range -> no peers
    sim2 = Simulation(F.fake_cfg(coordination={"comm": {"range": 0.5}}))
    sim2.run(2.0)
    assert sim2.observation("ground_0").peers == {}


def test_hot_swap_brain_and_allocator():
    sim = Simulation(F.fake_cfg())
    sim.run(5.0)
    old = sim.brains["ground_0"]
    sim.set_brain("ground_0", {"type": "_fake_brain", "control_hz": 5})
    assert sim.brains["ground_0"] is not old and sim.brains["ground_0"].control_hz == 5
    for name in ("greedy", "auction", "hungarian"):
        sim.set_allocator(name)
        assert sim.coordinator.allocator_name == name
        sim.run(5.0)
    assert sim.cfg["coordination"]["allocator"] == "hungarian"
    assert sim.metrics()["picks_reported"] > 0


def test_estop_forces_stop():
    sim = Simulation(F.fake_cfg())
    sim.bus.estopped = lambda rid: rid == "ground_0"
    p0 = sim.robot_by_id["ground_0"].state.pose.position.copy()
    sim.run(10.0)
    assert np.allclose(sim.robot_by_id["ground_0"].state.pose.position, p0)


def test_profiler_optional():
    sim = Simulation(F.fake_cfg(sim={"profile": True}))
    sim.run(1.0)
    prof = sim.perf().get("profile_ms")
    assert prof is None or {"physics", "sensors", "brains"} <= set(prof)


def test_last_pick_outcome_exposed_as_tool_sensor():
    from agsim.world.base import PickOutcome
    sim = Simulation(F.fake_cfg())
    r = sim.robot_by_id["ground_0"]
    out = PickOutcome(True, "detached")
    r.state.last_pick = out
    seen = []
    orig = sim.brains["ground_0"].act
    sim.brains["ground_0"].act = lambda obs: (seen.append((obs.sensors.get("tool"), obs.new_msgs.get("tool"))), orig(obs))[1]
    sim.run(0.5)
    assert seen[0] == (out, out) and seen[-1] == (out, None)


def test_cmd_est_to_true_maps_arm_targets_through_the_base():
    """Regression B3 (2026-12-06): brains compute ee_target in the ESTIMATED map
    frame; the robot executes it relative to its TRUE base. Unmapped, any estimator
    error went straight into the tcp target (a few cm of EKF error = missed grasps)."""
    import numpy as np
    from agsim.core.sim import _cmd_est_to_true
    from agsim.core.types import Pose
    from agsim.robots.base import Command
    est = Pose(1.0, 2.0, 0.0, 0.0, 0.0, 0.3)
    true = Pose(1.1, 1.95, 0.0, 0.0, 0.0, 0.32)
    rel = np.array([0.6, 0.4, 1.1])                 # target relative to the base
    cmd = Command(ee_target=est.transform_point(rel), pull_dir=np.array([1.0, 0.0, 0.0]))
    out = _cmd_est_to_true(cmd, est, true)
    np.testing.assert_allclose(true.inverse_transform_point(out.ee_target), rel, atol=1e-12)
    assert abs(np.arctan2(out.pull_dir[1], out.pull_dir[0]) - 0.02) < 1e-9
    assert cmd.ee_target is not out.ee_target       # brain's command untouched
    assert _cmd_est_to_true(cmd, true, true) is cmd
