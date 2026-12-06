"""Black-box plugin-registry, config and runtime-contract checks (independent auditor).

Spec sources: ARCHITECTURE.md ("Plugin registry", constructor conventions,
snapshot schema, Simulation API), agsim/core/registry.py and
agsim/core/config.py docstrings, docs/teams/runtime.md, control_agentic.md
("if_unavailable: mock (default) swaps to mock").

No network: a socket guard refuses every non-loopback connection, API-key env
vars are removed and HF hubs are put offline.
"""
from __future__ import annotations

import os
import socket

import numpy as np
import pytest

from agsim.core.config import load_config
from agsim.core.registry import available, build, lookup
from agsim.core.rng import RNGHub
from agsim.core.types import Pose, Twist

pytestmark = pytest.mark.verification

HERE = os.path.dirname(__file__)
SCEN = os.path.join(HERE, "..", "..", "configs", "scenarios")
SMALL = os.path.join(SCEN, "small_test.yaml")
DEFAULT = os.path.join(SCEN, "orchard_default.yaml")

DOC_CATEGORIES = ["environment", "robot", "sensor", "brain", "coordinator", "allocator", "detector",
                  "bus", "recorder", "raycaster", "llm_backend"]
DOC_ROBOTS = {"drone_scout", "drone_picker", "small_4w_arm", "tank_arm", "large_4w_platform", "transport_cart"}
DOC_BRAINS = {"fsm", "bt", "llm", "vla", "diffusion", "rl", "mpc", "hybrid"}
DOC_SENSORS = {"imu", "gnss", "wheel_odom", "lidar2d", "lidar3d", "rgbd_camera", "fruit_detector", "battery",
               "ft_sensor", "baro"}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    orig = socket.socket.connect

    def guard(self, addr):
        if isinstance(addr, tuple) and addr[0] not in ("127.0.0.1", "localhost", "::1"):
            raise OSError(f"auditor: network blocked {addr}")
        return orig(self, addr)

    monkeypatch.setattr(socket.socket, "connect", guard)


# ------------------------------------------------------------------ registry
def test_documented_names_are_registered():
    assert set(available("robot")) >= DOC_ROBOTS
    assert set(available("brain")) >= DOC_BRAINS
    assert set(available("sensor")) >= DOC_SENSORS
    assert "orchard" in available("environment")
    assert set(available("allocator")) >= {"greedy", "hungarian", "auction", "llm"}
    assert set(available("coordinator")) >= {"market", "decentralized"}
    assert set(available("detector")) >= {"learned_model", "oracle"}
    assert set(available("llm_backend")) >= {"anthropic", "ollama", "openai_compat", "hf_local", "mock"}
    assert "local" in available("bus")


@pytest.mark.xfail(strict=True, reason="AUDIT-2: registry category 'raycaster' (ARCHITECTURE.md) is empty; "
                                       "backends are only reachable via get_raycaster()")
def test_raycaster_category_populated():
    assert set(available("raycaster")) >= {"numpy", "numba"}


def test_unknown_name_and_missing_cfg_errors():
    with pytest.raises(KeyError) as ei:
        build("brain", {"type": "definitely_not_a_brain"})
    assert "fsm" in str(ei.value)  # message lists what is available
    with pytest.raises(ValueError):
        build("brain", None)


def test_every_environment_builds_and_resets():
    for name in available("environment"):
        env = build("environment", {"type": name, "rows": 1, "trees_per_row": 2}, rng_hub=RNGHub(0))
        env.reset(0)
        xmin, xmax, ymin, ymax = env.bounds()
        assert xmin < xmax and ymin < ymax
        assert env.fruits.n > 0
        assert len(env.trees()) == 2


@pytest.mark.parametrize("name", sorted(DOC_ROBOTS))
def test_every_robot_builds_via_registry(name):
    r = build("robot", {"type": name}, robot_id=f"{name}_0", index=3)
    assert r.id == f"{name}_0" and r.index == 3
    assert r.spec.mass > 0 and r.spec.max_speed > 0
    assert r.spec.kind in ("drone", "tank", "small_4w", "large_4w")
    # every robot has the documented sensor frames (robots.md URDF conventions)
    frames = set(r.spec.sensor_frames)
    for f in ("camera_link", "lidar_link", "imu_link", "gnss_link"):
        assert any(f in k for k in frames), (name, f)


def test_every_sensor_builds_via_registry():
    for name in available("sensor"):
        s = build("sensor", {"type": name}, name=name, mount_xyz=(0, 0, 0.5), mount_rpy=(0, 0, 0),
                  rng=np.random.default_rng(0))
        assert isinstance(s.topic_suffix, str) and s.topic_suffix
        assert s.rate_hz > 0


def test_detectors_and_small_categories_build():
    for name in available("detector"):
        build("detector", {"type": name})
    for name in ("market", "decentralized"):
        build("coordinator", {"type": name})
    for name in ("greedy", "hungarian", "auction", "llm"):
        build("allocator", {"type": name, "backend": "mock"})
    build("bus", {"type": "local"})
    build("recorder", {"type": "null"})
    assert callable(lookup("bus", "ros"))


def test_every_llm_backend_constructs_offline():
    for name in available("llm_backend"):
        build("llm_backend", {"type": name})


def _minimal_obs(spec, rid):
    from agsim.control.base import Observation
    from agsim.coordination.belief import BeliefManager
    n_j = 6 * max(spec.n_arms, 0)
    return Observation(t=0.0, robot_id=rid, spec=spec, pose_est=Pose(1.0, 1.0, 0.0), pose_cov=np.eye(6) * 1e-4,
                       twist_est=Twist(), battery=1.0, payload=0, payload_capacity=spec.payload_capacity,
                       joint_pos=np.zeros(n_j), ee_pos=np.zeros(3), tool_state="open", held_fruit=-1,
                       sensors={}, new_msgs={}, tasks=[], belief=BeliefManager({}).view(),
                       prior_map={"lanes": [], "trees": [], "bins": [], "charging": [],
                                  "bounds": (-10.0, 10.0, -10.0, 10.0)})


@pytest.mark.parametrize("name", sorted(DOC_BRAINS))
def test_every_brain_builds_and_acts_on_minimal_observation(name):
    from agsim.robots import make_robot
    from agsim.robots.base import Command
    robot = make_robot("small_4w_arm", "h_0", 0, {})
    b = build("brain", {"type": name, "backend": "mock"}, robot_id="h_0", spec=robot.spec)
    obs = _minimal_obs(robot.spec, "h_0")
    b.reset(obs)
    for k in range(3):
        obs.t = 0.05 * k
        cmd = b.act(obs)
        assert isinstance(cmd, Command), (name, type(cmd))
        assert np.all(np.isfinite(cmd.twist.as_array()))
    b.close()


# ------------------------------------------------------------------ config
def test_extends_deep_merges_parent():
    child = load_config(SMALL)
    parent = load_config(DEFAULT)
    assert "extends" not in child
    assert child["environment"]["rows"] == 2 and child["environment"]["trees_per_row"] == 4
    # untouched parent keys survive at every depth
    assert child["sim"]["dt"] == parent["sim"]["dt"]
    assert child["environment"]["architecture"] == parent["environment"]["architecture"]
    assert child["coordination"]["allocator"] == parent["coordination"]["allocator"]
    assert child["coordination"]["replan_period"] == 2.0
    assert child["coordination"]["comm"] == parent["coordination"]["comm"]
    # lists are replaced, not merged
    assert [e["name"] for e in child["fleet"]] == ["scout", "picker_drone", "harvester"]


def test_dotted_overrides():
    cfg = load_config(SMALL, overrides=["environment.rows=3", "coordination.allocator=greedy",
                                        "fleet.1.count=2", "recording.enabled=false", "sim.dt=0.02",
                                        "new.deep.key=[1, 2]"])
    assert cfg["environment"]["rows"] == 3 and isinstance(cfg["environment"]["rows"], int)
    assert cfg["coordination"]["allocator"] == "greedy"
    assert cfg["fleet"][1]["count"] == 2
    assert cfg["recording"]["enabled"] is False
    assert cfg["sim"]["dt"] == 0.02
    assert cfg["new"]["deep"]["key"] == [1, 2]
    # other values untouched
    assert cfg["environment"]["trees_per_row"] == 4


def test_simulation_honours_overrides():
    from agsim.core.sim import Simulation
    sim = Simulation(SMALL, overrides=["environment.rows=1", "environment.trees_per_row=3",
                                       "fleet.1.count=2", "recording.enabled=false"], seed=4)
    try:
        assert len(sim.env.trees()) == 3
        ids = [r.id for r in sim.robots]
        # robots are named <fleet.name>_<k> with a dense index
        assert ids == ["scout_0", "picker_drone_0", "picker_drone_1", "harvester_0"]
        assert [r.index for r in sim.robots] == list(range(4))
        assert all(sim.robot_by_id[i] is r for i, r in zip(ids, sim.robots))
    finally:
        sim.close()


# ------------------------------------------------------------------ snapshot / hot swap
ROBOT_KEYS = {"id", "kind", "index", "pose", "pose_est", "link_tf", "joint_pos", "ee_pos", "tool_state",
              "held_fruit", "battery", "payload", "payload_capacity", "status", "brain", "task", "collided"}
SNAP_KEYS = {"t", "step", "wall_fps", "robots", "fruit", "geometry_version", "belief", "tasks", "events",
             "metrics", "brain_traces"}


def test_snapshot_schema_and_hot_swap():
    from agsim.core.sim import Simulation
    sim = Simulation(SMALL, overrides=["recording.enabled=false"], seed=5)
    try:
        sim.run(2.0)
        s = sim.snapshot()
        assert set(s) >= SNAP_KEYS, SNAP_KEYS - set(s)
        assert s["t"] == pytest.approx(sim.t) and s["step"] == sim.step_count
        assert len(s["robots"]) == len(sim.robots)
        for rd, r in zip(s["robots"], sim.robots):
            assert set(rd) >= ROBOT_KEYS, ROBOT_KEYS - set(rd)
            p = np.asarray(rd["pose"])
            assert p.shape == (6,)
            # snapshot pose is the TRUE pose
            assert np.allclose(p, [r.state.pose.x, r.state.pose.y, r.state.pose.z,
                                   r.state.pose.roll, r.state.pose.pitch, r.state.pose.yaw])
            assert np.asarray(rd["pose_est"]).shape == (6,)
            for T in rd["link_tf"].values():
                assert np.asarray(T).shape == (4, 4)
        N = sim.env.fruits.n
        assert set(s["fruit"]) >= {"pos", "state", "ripeness", "radius", "bruise"}
        assert np.asarray(s["fruit"]["pos"]).shape == (N, 3)
        for k in ("state", "ripeness", "radius", "bruise"):
            assert np.asarray(s["fruit"][k]).shape == (N,)
        assert set(s["belief"]) >= {"est_pos", "status"}
        M = np.asarray(s["belief"]["est_pos"]).reshape(-1, 3).shape[0]
        assert np.asarray(s["belief"]["status"]).shape == (M,)
        for t in s["tasks"]:
            assert set(t) >= {"id", "kind", "assigned_to", "status", "target"}
        assert len(s["events"]) <= 60
        # hot swap a brain and the allocator
        rid = sim.robots[-1].id
        sim.set_brain(rid, {"type": "bt"})
        assert type(sim.brains[rid]).__name__ != "" and sim.brains[rid].robot_id == rid
        sim.set_allocator("greedy")
        sim.run(1.0)
        s2 = sim.snapshot()
        rd = [x for x in s2["robots"] if x["id"] == rid][0]
        assert "bt" in str(rd["brain"]).lower()
    finally:
        sim.close()
