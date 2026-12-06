"""Distributed architecture: the sim runs ground_0's brain remotely (RemoteBrain proxy, lockstep);
a BrainNode in another process runs the real Brain from ROS topics only and sends /ground_0/cmd."""
import time

import numpy as np
import pytest

from ._ros_helpers import kill, result, spawn_py

pytestmark = pytest.mark.ros
DOMAIN = 80

BRAIN_PROC = r'''
import json, time, rclpy
from agsim.ros.bus import RosBus
from agsim.ros.remote_brain import BrainNode
from agsim.ros.fake_sim import FakeRobot, CircleBrain   # registers brain "ros_demo_circle"
from agsim.core.types import Pose
bus = RosBus({"node_name": "brain_ground_0", "skip_unsubscribed": False})
spec = FakeRobot("ground_0", 1, "small_4w", Pose()).spec
bn = BrainNode({"robot_id": "ground_0", "brain": {"type": "ros_demo_circle", "speed": 0.8, "yaw_rate": 0.0},
                "spec": spec}, bus=bus)
bn._setup({"robot_type": "", "sensors": {"imu": {"topic": "/ground_0/imu"}}, "index": 1})
end = time.time() + 25; last = time.time()
while time.time() < end:
    bus.executor.spin_once(timeout_sec=0.01)
    if bn.n_acts and time.time() - last > 1.5: break
    if bn.n_acts: pass
    if bn.n_acts != getattr(bn, "_seen", -1): bn._seen = bn.n_acts; last = time.time()
print(json.dumps({"acts": bn.n_acts, "sensors": sorted(bn.sensors), "tasks": [t.id for t in bn.tasks],
                  "has_prior": "bounds" in bn.prior_map}), flush=True)
bus.close()
'''


def test_remote_brain_drives_robot():
    from agsim.ros.bus import RosBus
    from agsim.ros.fake_sim import FakeSimulation
    from agsim.ros.remote_brain import set_default_bus
    bus = RosBus({"node_name": "agsim_dist_test", "domain_id": DOMAIN})
    p = spawn_py(BRAIN_PROC, DOMAIN)
    try:
        set_default_bus(bus)
        sim = FakeSimulation({}, bus=bus)
        sim.set_brain("ground_0", {"type": "ros_remote", "lockstep": True, "lockstep_timeout": 2.0,
                                   "control_hz": 10})
        remote = sim.brains["ground_0"]
        t0 = time.time()       # wait until the brain node is connected
        while bus.node.count_subscribers("/ground_0/brain_obs") == 0 and time.time() - t0 < 15:
            time.sleep(0.05)
        # ...and until its brain_events publisher is discovered (else status updates can be lost)
        while bus.node.count_publishers("/ground_0/brain_events") == 0 and time.time() - t0 < 15:
            time.sleep(0.05)
        g = sim.robot_by_id["ground_0"]
        x0 = g.state.pose.x
        w = time.perf_counter()
        sim.run(3.0)
        wall = time.perf_counter() - w
        res = result(p, 30)
    finally:
        kill(p)
        bus.close()
    # lockstep: every act got the remote command -> straight line at the REMOTE brain's 0.8 m/s
    assert remote.n_cmds >= 25, remote.n_cmds
    assert abs(g.state.pose.y - 2.0) < 1e-6  # yaw_rate 0 remotely (the local default would curve)
    assert abs((g.state.pose.x - x0) - 0.8 * 3.0) < 0.15, g.state.pose.x - x0
    assert remote.status_text.startswith("circling")
    assert res["acts"] >= 25 and "imu" in res["sensors"] and res["tasks"] == [1] and res["has_prior"]
    print(f"\n[distributed] {remote.n_cmds} remote commands, 3 s sim in {wall:.2f} s wall (lockstep)")


def test_brain_node_drives_real_sim_robot():
    """REAL Simulation (small_test) built like sim_node with harvester_0 as an external brain;
    the stock ``brain_node`` entry point (separate process, real FSM brain, ROS topics only)
    drives it through scan / pick tasks, and its task_done events reach the coordinator."""
    import os
    import subprocess
    import sys

    from agsim.ros.sim_node import build_sim

    from ._ros_helpers import ROOT, ros_env
    dom = DOMAIN + 1
    sim, bus = build_sim({"scenario": "configs/scenarios/small_test.yaml", "external_brains": ["harvester_0"],
                          "lockstep": True,
                          "bus_yaml": "{domain_id: %d, node_name: agsim_dist_real}" % dom})
    p = subprocess.Popen([sys.executable, "-m", "agsim.ros.brain_node", "--ros-args",
                          "-p", "robot_id:=harvester_0", "-p", "brain_type:=fsm"],
                         env=ros_env(dom), cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    try:
        remote = sim.brains["harvester_0"]
        assert type(remote).__name__ == "RemoteBrain"
        t0 = time.time()
        while bus.node.count_subscribers("/harvester_0/brain_obs") == 0 and time.time() - t0 < 20:
            bus.spin_once(force=True)
            time.sleep(0.05)
        assert p.poll() is None, p.stderr.read()[-2000:]
        h = sim.robot_by_id["harvester_0"]
        p0 = h.state.pose.position.copy()
        statuses = set()
        w = time.perf_counter()
        while sim.t < 30.0 and time.perf_counter() - w < 40:
            sim.step()
            statuses.add(remote.status_text.split("[")[0].strip())
        wall = time.perf_counter() - w
        m = sim.snapshot()["metrics"]
    finally:
        kill(p)
        sim.close()
    assert p.returncode in (0, -15), f"brain_node crashed rc={p.returncode}"
    assert remote.n_cmds >= 250, remote.n_cmds                  # 10 Hz brain, lockstep, 30 s
    assert np.linalg.norm(h.state.pose.position[:2] - p0[:2]) > 1.0, "remote brain never moved the robot"
    assert any(s.startswith("TASK") for s in statuses), statuses     # FSM status text came over ROS
    assert m["per_robot"]["harvester_0"]["brain"] == "ros_remote"
    assert m["per_robot"]["harvester_0"]["tasks_done"] >= 1, m["per_robot"]["harvester_0"]
    print(f"\n[distributed-real] {remote.n_cmds} remote FSM commands, 30 s sim in {wall:.1f} s wall, "
          f"tasks done {m['per_robot']['harvester_0']['tasks_done']}")
