"""Black-box test of the C++ safety monitor (agsim_safety/safety_monitor) via topics only:
publish /fleet/status, observe /<rid>/estop and /safety/violations."""
import os
import subprocess
import time

import numpy as np
import pytest

from ._ros_helpers import ROOT, kill, ros_env

pytestmark = pytest.mark.ros
DOMAIN = 79
INSTALL = os.path.join(ROOT, "ros2_ws", "install")
EXE = os.path.join(INSTALL, "agsim_safety", "lib", "agsim_safety", "safety_monitor")


@pytest.fixture(scope="module")
def monitor():
    if not os.path.exists(EXE):
        pytest.skip("agsim_safety not built (colcon build)")
    env = ros_env(DOMAIN)
    env["LD_LIBRARY_PATH"] = os.path.join(INSTALL, "agsim_interfaces", "lib") + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    p = subprocess.Popen([EXE, "--ros-args", "-p", "min_sep_ground:=0.5", "-p", "min_sep_drone:=1.5",
                          "-p", "min_vertical_clearance:=2.0", "-p", "geofence:=[-50.0,-50.0,50.0,50.0]",
                          "-p", "max_altitude:=20.0", "-p", "republish_period:=0.2"],
                         env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    from agsim.ros.bus import RosBus
    bus = RosBus({"node_name": "safety_test", "domain_id": DOMAIN})
    try:
        t0 = time.time()
        while bus.node.count_publishers("/safety/violations") == 0 and time.time() - t0 < 15:
            time.sleep(0.05)
        assert p.poll() is None, p.stdout.read()
        yield bus
    finally:
        bus.close()
        kill(p)


def robot(rid, kind, x, y, z, v=(0, 0, 0)):
    return {"id": rid, "kind": kind, "pose": np.array([x, y, z, 0, 0, 0.0]),
            "twist": np.array([*v, 0, 0, 0.0]), "footprint_radius": 0.5, "height": 1.0, "max_speed": 2.0}


def run_case(bus, robots, wait=1.5):
    from agsim.ros import convert as C
    got = {}
    viol = []
    for r in robots:
        bus.subscribe(f"/{r['id']}/estop", lambda _t, v, rid=r["id"]: got.__setitem__(rid, v))
    bus.subscribe("/safety/violations", lambda _t, m: viol.append(m))
    end = time.time() + wait
    k = 0
    while time.time() < end and (len(got) < len(robots) or k < 10):
        bus.publish_ros("/fleet/status", C.fleet_status_to_ros(robots, 0.1 * k))
        k += 1
        bus.spin_for(0.05)
    return got


def test_close_approaching_ground_robots_estop(monitor):
    got = run_case(monitor, [robot("ga", "small_4w", 0, 0, 0, (1, 0, 0)), robot("gb", "tank", 1.2, 0, 0, (-1, 0, 0))])
    assert got == {"ga": True, "gb": True}


def test_separated_ground_robots_not_estopped(monitor):
    got = run_case(monitor, [robot("gc", "small_4w", 0, 10, 0, (1, 0, 0)), robot("gd", "tank", 5, 10, 0, (-1, 0, 0))])
    assert got == {"gc": False, "gd": False}


def test_close_drones_estop_and_far_drones_not(monitor):
    assert run_case(monitor, [robot("da", "drone", 0, 20, 5, (0, 0, 1)), robot("db", "drone", 0, 20, 7)])["da"] is True
    got = run_case(monitor, [robot("dc", "drone", 0, 30, 5, (0, 0, 1)), robot("dd", "drone", 10, 30, 7)])
    assert got == {"dc": False, "dd": False}


def test_drone_descending_onto_ground_robot(monitor):
    got = run_case(monitor, [robot("de", "drone", 0.2, -20, 2.5, (0, 0, -0.5)), robot("gf", "small_4w", 0, -20, 0)])
    assert got["de"] is True and got["gf"] is False


def test_geofence(monitor):
    assert run_case(monitor, [robot("gx", "tank", 51, 0, 0, (1, 0, 0))])["gx"] is True
