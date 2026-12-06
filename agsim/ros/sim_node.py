"""``sim_node``: runs an AgSim Simulation with ``bus: ros`` as a ROS 2 node.

Parameters (ROS params, all optional):
  scenario (str)          scenario YAML (default configs/scenarios/small_test.yaml)
  overrides (str[])       dotted overrides, e.g. ["fleet.0.count=1"]
  sim_impl (str)          real (default: agsim.core.sim.Simulation) | auto (real, fake on error)
                          | fake (agsim.ros.fake_sim; unit tests only)
  fake_robots (str)       JSON list for the fake sim: [{"id","kind","pose":[x,y,z,yaw]}]
  external_brains (str[]) robot ids whose brain runs in a separate ``brain_node``
                          (replaced by RemoteBrain "ros_remote")
  lockstep (bool)         RemoteBrains wait for the external command each tick
  realtime_factor (float) 1.0 = real time, 0 = as fast as possible
  duration (float)        sim seconds, 0 = forever
  bus_yaml (str)          extra RosBus cfg as YAML mapping (rates etc.)
  rviz_out (str)          if set, write an rviz2 config for the robots to this path

Services: /agsim/set_brain (SetBrain), /agsim/set_allocator (SetAllocator),
/agsim/reset (ResetSim). E-stop: the runtime Simulation forces
``cmd.stop`` when ``bus.estopped(rid)``; additionally this node applies
``Command(stop=True)`` immediately on an e-stop rising edge.
"""
from __future__ import annotations

import json
import os
import sys
import time

import yaml

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_SCENARIO = os.path.join(_ROOT, "configs", "scenarios", "small_test.yaml")


def build_sim(params: dict, node=None):
    """Create (sim, bus). The RosBus is built by the Simulation from cfg.sim.bus."""
    import agsim.ros.bus  # noqa: F401  (registers bus "ros")
    import agsim.ros.remote_brain  # noqa: F401  (registers brain "ros_remote")
    from agsim.core.config import load_config
    from agsim.ros.bus import RosBus

    bus_cfg = {"type": "ros", "node_name": params.get("node_name", "agsim_sim")}
    bus_cfg.update(yaml.safe_load(params.get("bus_yaml") or "") or {})
    impl = params.get("sim_impl") or "real"
    sim = None
    if impl in ("auto", "real"):
        try:
            from agsim.core.sim import Simulation
            cfg = load_config(params.get("scenario") or DEFAULT_SCENARIO, list(params.get("overrides") or []))
            cfg.setdefault("sim", {})["bus"] = bus_cfg
            sim = Simulation(cfg)
        except Exception as e:  # noqa: BLE001
            if impl == "real":
                raise
            print(f"[sim_node] real Simulation unavailable ({e!r}); using fake sim", file=sys.stderr)
    if sim is None:
        from agsim.ros.fake_sim import FakeSimulation
        robots = json.loads(params.get("fake_robots") or "null")
        bus = RosBus(bus_cfg)
        sim = FakeSimulation({"robots": robots} if robots else {}, bus=bus)
    bus = sim.bus
    if not isinstance(bus, RosBus):
        raise RuntimeError("sim.bus is not a RosBus")
    from agsim.ros.remote_brain import set_default_bus
    set_default_bus(bus)
    for rid in params.get("external_brains") or []:
        sim.set_brain(rid, {"type": "ros_remote", "lockstep": bool(params.get("lockstep", False)),
                            "control_hz": float(params.get("remote_control_hz", 20.0))})
    install_estop_guard(sim, bus)
    return sim, bus


def install_estop_guard(sim, bus) -> None:
    """Immediate hold on e-stop rising edge (the per-tick enforcement is in the Simulation)."""
    from agsim.robots.base import Command
    for r in sim.robots:
        def _cb(_t, v, r=r):
            if v:
                r.apply_command(Command(stop=True))
        bus.subscribe(f"/{r.id}/estop", _cb)


def add_services(sim, bus):
    from agsim_interfaces.srv import ResetSim, SetAllocator, SetBrain
    node = bus.node

    def set_brain(req, res):
        try:
            cfg = yaml.safe_load(req.params_yaml or "") or {}
            cfg["type"] = req.brain_type
            sim.set_brain(req.robot_id, cfg)
            res.success, res.message = True, f"{req.robot_id} -> {req.brain_type}"
        except Exception as e:  # noqa: BLE001
            res.success, res.message = False, repr(e)
        return res

    def set_alloc(req, res):
        try:
            sim.set_allocator(req.allocator)
            res.success, res.message = True, req.allocator
        except Exception as e:  # noqa: BLE001
            res.success, res.message = False, repr(e)
        return res

    def reset(req, res):
        try:
            sim.reset(None if req.seed < 0 else int(req.seed))
            res.success, res.message = True, "reset"
        except Exception as e:  # noqa: BLE001
            res.success, res.message = False, repr(e)
        return res

    return [node.create_service(SetBrain, "/agsim/set_brain", set_brain),
            node.create_service(SetAllocator, "/agsim/set_allocator", set_alloc),
            node.create_service(ResetSim, "/agsim/reset", reset)]


def run(sim, bus, realtime_factor: float = 1.0, duration: float = 0.0) -> None:
    import rclpy
    t0w = time.perf_counter()
    t0s = sim.t
    while rclpy.ok(context=bus.node.context):
        sim.step()                       # the Simulation calls bus.spin_once() itself
        if duration and sim.t - t0s >= duration:
            break
        if realtime_factor > 0:
            ahead = (sim.t - t0s) / realtime_factor - (time.perf_counter() - t0w)
            if ahead > 0.002:
                bus.executor.spin_once(timeout_sec=min(ahead, 0.05))  # sleep while serving ROS


def _declare(node) -> dict:
    from rclpy.exceptions import ParameterUninitializedException
    from rclpy.parameter import Parameter
    defs = {"scenario": "", "overrides": Parameter.Type.STRING_ARRAY, "sim_impl": "real",
            "fake_robots": "", "external_brains": Parameter.Type.STRING_ARRAY, "lockstep": False,
            "realtime_factor": 1.0, "duration": 0.0, "bus_yaml": "", "rviz_out": "",
            "remote_control_hz": 20.0}
    out = {}
    for k, v in defs.items():
        node.declare_parameter(k, v)
        try:
            val = node.get_parameter(k).value
        except ParameterUninitializedException:
            val = None
        out[k] = list(val) if isinstance(val, (list, tuple)) else val
        if out[k] is None:
            out[k] = [] if isinstance(v, Parameter.Type) else v
    return out


def main(argv=None):
    import rclpy
    from rclpy.node import Node
    rclpy.init(args=argv)
    tmp = Node("agsim_sim_params")
    params = _declare(tmp)
    tmp.destroy_node()
    sim, bus = build_sim(params)
    srvs = add_services(sim, bus)
    if params.get("rviz_out"):
        from agsim.ros.rviz_config import write_rviz
        write_rviz(params["rviz_out"], [r.id for r in sim.robots])
    bus.node.get_logger().info(
        f"AgSim sim_node: {len(sim.robots)} robots {[r.id for r in sim.robots]}, "
        f"external brains {params['external_brains']}, rtf {params['realtime_factor']}")
    try:
        run(sim, bus, float(params["realtime_factor"]), float(params["duration"]))
    except KeyboardInterrupt:
        pass
    except Exception as e:  # noqa: BLE001
        from rclpy.executors import ExternalShutdownException
        if not isinstance(e, ExternalShutdownException):
            raise
    finally:
        del srvs
        try:
            sim.close()
        except BaseException:  # noqa: BLE001  (second Ctrl-C during shutdown)
            pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except BaseException:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main(sys.argv)
