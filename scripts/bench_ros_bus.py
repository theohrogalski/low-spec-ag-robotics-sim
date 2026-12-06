#!/usr/bin/env python3
"""RosBus overhead benchmark on the REAL Simulation.

Runs the same scenario (default configs/scenarios/small_test.yaml, 20 sim-s) three ways and
reports wall time / real-time factor:
  local      LocalBus (no ROS)
  ros_idle   RosBus, nobody subscribed (skip_unsubscribed fast path; only /clock,/tf,status...)
  ros_full   RosBus + a separate rclpy process subscribed to EVERY published topic
             (all sensors incl. camera images, point clouds, markers)

  source /opt/ros/jazzy/setup.bash && source .venv/bin/activate
  ROS_DOMAIN_ID=77 python scripts/bench_ros_bus.py [--cfg ...] [--seconds 20] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SUBSCRIBE_ALL = r'''
import json, sys, time, rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosidl_runtime_py.utilities import get_message
from agsim.ros import ensure_interfaces; ensure_interfaces()
rclpy.init(); n = Node("bench_sub_all"); subs = {}; counts = {}
def mk(t):
    def cb(_m): counts[t] = counts.get(t, 0) + 1
    return cb
end = time.time() + float(sys.argv[1]); last_scan = 0
print("READY", flush=True)
while time.time() < end:
    if time.time() - last_scan > 0.5:
        last_scan = time.time()
        for name, types in n.get_topic_names_and_types():
            if name in subs or name.startswith("/rosout") or name.startswith("/parameter_events"):
                continue
            try:
                subs[name] = n.create_subscription(get_message(types[0]), name, mk(name), qos_profile_sensor_data)
            except Exception:
                pass
    try:
        rclpy.spin_once(n, timeout_sec=0.01)
    except Exception:            # SIGTERM -> rclpy shuts the context down
        break
print(json.dumps({"topics": len(subs), "msgs": sum(counts.values())}), flush=True)
'''


def run(cfg: str, seconds: float, mode: str, domain: int) -> dict:
    import agsim  # noqa: F401
    from agsim.core.config import load_config
    from agsim.core.sim import Simulation
    c = load_config(cfg, [])
    sub = None
    out: dict = {}
    if mode != "local":
        import agsim.ros.bus  # noqa: F401
        c.setdefault("sim", {})["bus"] = {"type": "ros", "node_name": f"bench_{mode}", "domain_id": domain}
    sim = Simulation(c)
    try:
        if mode == "ros_full":
            env = dict(os.environ, ROS_DOMAIN_ID=str(domain),
                       PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
            sub = subprocess.Popen([sys.executable, "-c", SUBSCRIBE_ALL, str(seconds * 4 + 30)], env=env,
                                   stdout=subprocess.PIPE, text=True, cwd=ROOT)
            sub.stdout.readline()
            t0 = time.time()                 # let discovery + subscription matching finish
            while time.time() - t0 < 10:
                sim.bus.spin_once(force=True)
                if sim.bus.node.count_subscribers("/clock") and time.time() - t0 > 3:
                    break
                time.sleep(0.05)
        for _ in range(50):                  # warm-up (jit, first conversions)
            sim.step()
        t0s, w0 = sim.t, time.perf_counter()
        while sim.t - t0s < seconds:
            sim.step()
        wall = time.perf_counter() - w0
        out.update({"mode": mode, "sim_s": round(sim.t - t0s, 2), "wall_s": round(wall, 3),
               "rtf": round((sim.t - t0s) / wall, 2), "ms_per_step": round(1e3 * wall / ((sim.t - t0s) / sim.dt), 3)})
        return out
    finally:
        sim.close()
        if sub is not None:
            sub.terminate()
            try:
                o, _ = sub.communicate(timeout=10)
                lines = [ln for ln in o.splitlines() if ln.startswith("{")]
                if lines:
                    out.update({"sub_" + k: v for k, v in json.loads(lines[-1]).items()})
            except subprocess.TimeoutExpired:
                sub.kill()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", default=os.path.join(ROOT, "configs", "scenarios", "small_test.yaml"))
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--modes", default="local,ros_idle,ros_full")
    ap.add_argument("--domain", type=int, default=int(os.environ.get("ROS_DOMAIN_ID", 77)))
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    rows = []
    for m in a.modes.split(","):
        r = run(a.cfg, a.seconds, m.strip(), a.domain)
        rows.append(r)
        print(json.dumps(r), flush=True)
    base = rows[0]["ms_per_step"]
    print("\nmode        rtf    ms/step  overhead")
    for r in rows:
        print(f"{r['mode']:<10} {r['rtf']:6.2f} {r['ms_per_step']:8.3f}  {100 * (r['ms_per_step'] / base - 1):+6.1f}%")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
