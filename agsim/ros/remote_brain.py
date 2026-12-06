"""Distributed brains over ROS 2.

``RemoteBrain`` (brain "ros_remote") lives inside the sim process in place of a
robot's brain. Each ``act(obs)`` it

* publishes the non-sensor part of the Observation: ``/<rid>/brain_obs``
  (RobotStatus: t, pose_est, pose_cov, twist_est, battery, payload, joints, ee,
  tool, held fruit, instruction) and ``/<rid>/tasks`` (TaskArray of obs.tasks),
  plus ``/world/prior_map`` (JSON, latched, once). Sensor messages are already
  on ``/<rid>/<suffix>`` (published by the sim through RosBus); the fleet belief
  on ``/fleet/fruit_map`` and peers on ``/fleet/status``.
* returns the latest ``Command`` received on ``/<rid>/cmd`` (from ``BrainNode``).
  No command yet, or older than ``cmd_timeout`` sim-seconds -> ``Command(stop=True)``.
  ``lockstep: true`` makes act() block (spinning ROS, <= ``lockstep_timeout`` wall s)
  until a command stamped >= obs.t arrives: deterministic distributed runs at
  the cost of speed.
* forwards ``/<rid>/brain_events`` (HarvestEvent, source "brain") into its
  ``outbox`` (so the coordinator sees task_done etc.); events of kind "status"
  set ``status_text`` instead.

``BrainNode`` is the other side (``ros2 run agsim_ros brain_node``): runs ONE
real Brain for robot ``robot_id`` from ROS topics only.
"""
from __future__ import annotations

import json
import time

import numpy as np

from agsim.control.base import Brain, BrainEvent, Observation
from agsim.core.registry import build, register
from agsim.core.types import Pose, Twist
from agsim.robots.base import Command
from agsim.ros import convert as C

_CURRENT_BUS = []


def set_default_bus(bus) -> None:
    _CURRENT_BUS[:] = [bus]


def default_bus():
    if not _CURRENT_BUS:
        from agsim.ros.bus import RosBus
        _CURRENT_BUS.append(RosBus({"node_name": "agsim_remote_brains"}))
    return _CURRENT_BUS[0]


def obs_to_status(obs: Observation) -> dict:
    return {"id": obs.robot_id, "kind": getattr(obs.spec, "kind", ""), "pose": obs.pose_est,
            "pose_est": obs.pose_est, "pose_cov": obs.pose_cov, "twist_est": obs.twist_est,
            "twist": obs.twist_est, "battery": obs.battery, "payload": obs.payload,
            "payload_capacity": obs.payload_capacity, "joint_pos": obs.joint_pos,
            "ee_pos": obs.ee_pos, "tool_state": obs.tool_state, "held_fruit": obs.held_fruit,
            "instruction": obs.instruction}


def _jsonable_prior(pm) -> str:
    return C.dumps(pm or {})


def _arrayify(o):
    """JSON prior map back to numpy where rectangular numeric."""
    if isinstance(o, dict):
        return {k: _arrayify(v) for k, v in o.items()}
    if isinstance(o, list):
        if o and all(isinstance(x, dict) for x in o):
            return [_arrayify(x) for x in o]
        try:
            a = np.asarray(o, dtype=float)
            return a
        except (ValueError, TypeError):
            return [_arrayify(x) for x in o]
    return o


@register("brain", "ros_remote")
class RemoteBrain(Brain):
    control_hz = 20.0

    def __init__(self, cfg: dict, robot_id: str = "", spec=None, bus=None):
        super().__init__(cfg, robot_id, spec)
        self.bus = bus or cfg.get("bus_obj") or default_bus()
        self.cmd_timeout = float(cfg.get("cmd_timeout", 1.0))
        self.lockstep = bool(cfg.get("lockstep", False))
        self.lockstep_timeout = float(cfg.get("lockstep_timeout", 0.5))
        self._cmd: Command | None = None
        self._cmd_t = -1e18
        self._prior_sent = False
        self.n_cmds = 0
        rid = robot_id
        self.bus.subscribe(f"/{rid}/cmd", self._on_cmd)
        self.bus.subscribe(f"/{rid}/brain_events", self._on_event)
        self.status_text = "waiting for remote brain"

    def _on_cmd(self, _topic, cmd: Command) -> None:
        self._cmd = cmd
        self.n_cmds += 1
        self._cmd_t = self.bus.rx_stamp.get(_topic, self.bus.t)

    def _on_event(self, _topic, ev) -> None:
        if isinstance(ev, BrainEvent):
            if ev.kind == "status":
                self.status_text = str(ev.data.get("text", ""))
                return
            self.outbox.append(ev)

    def act(self, obs: Observation) -> Command:
        rid = self.robot_id
        if not self._prior_sent:
            from std_msgs.msg import String
            from agsim.ros import topics as T
            self.bus.publish_ros("/world/prior_map", String(data=_jsonable_prior(obs.prior_map)),
                                 T.LATCHED_QOS)
            self._prior_sent = True
        self.bus.publish_ros(f"/{rid}/brain_obs", C.status_to_ros(obs_to_status(obs), obs.t))
        self.bus.publish_ros(f"/{rid}/tasks", C.tasks_to_ros(list(obs.tasks), obs.t))
        if self.lockstep:
            end = time.perf_counter() + self.lockstep_timeout
            while self._cmd_t < obs.t - 1e-9 and time.perf_counter() < end:
                self.bus.spin_once(force=True)
                if self._cmd_t < obs.t - 1e-9:
                    self.bus.executor.spin_once(timeout_sec=0.002)
        if self._cmd is None or obs.t - self._cmd_t > self.cmd_timeout:
            return Command(stop=True)
        return self._cmd


# ---------------------------------------------------------------- brain node side
class BrainNode:
    """Runs one Brain from ROS topics. Usable standalone (tests) or from the
    ``agsim_ros brain_node`` executable.

    cfg: robot_id (required), brain ({type: ..., ...} or name), robot_type (optional:
    else read from latched /<rid>/robot_info), bus (RosBus cfg).
    """

    def __init__(self, cfg: dict, bus=None):
        from agsim.ros.bus import RosBus
        self.cfg = cfg
        self.rid = cfg["robot_id"]
        self.bus = bus or RosBus(dict(cfg.get("bus", {}), node_name=f"brain_{self.rid}"))
        self.info: dict | None = None
        self.sensors: dict = {}
        self.new_msgs: dict = {}
        self.tasks: list = []
        self.belief = None
        self.prior_map: dict = {}
        self.peers: dict = {}
        self.brain: Brain | None = None
        self.spec = None
        self.n_acts = 0
        b = self.bus
        b.subscribe(f"/{self.rid}/robot_info", self._on_info)
        b.subscribe(f"/{self.rid}/brain_obs", self._on_obs)
        b.subscribe(f"/{self.rid}/tasks", lambda _t, v: setattr(self, "tasks", v))
        b.subscribe("/fleet/fruit_map", lambda _t, v: setattr(self, "belief", v))
        b.subscribe("/world/prior_map", lambda _t, v: setattr(self, "prior_map", _arrayify(json.loads(v))))
        b.subscribe("/fleet/status", self._on_fleet)
        if cfg.get("robot_type"):
            self._setup({"robot_type": cfg["robot_type"], "sensors": cfg.get("sensors", {}),
                         "index": cfg.get("index", 0)})

    def _on_fleet(self, _t, robots: list[dict]) -> None:
        self.peers = {r["id"]: {"pose": Pose(*r["pose_est"]), "kind": r["kind"], "status": r["status"]}
                      for r in robots if r["id"] != self.rid}

    def _on_info(self, _t, txt: str) -> None:
        info = json.loads(txt)
        if self.brain is None:
            self._setup(info)
        else:
            self._subscribe_sensors(info)

    def _setup(self, info: dict) -> None:
        self.info = info
        if self.cfg.get("spec") is not None:
            self.spec = self.cfg["spec"]
        elif not info.get("robot_type"):
            from agsim.robots.base import RobotSpec   # minimal spec from /<rid>/robot_info
            self.spec = RobotSpec(name=self.rid, kind=info.get("kind", ""), urdf_path=info.get("urdf_path", ""),
                                  mass=0.0, footprint=tuple(info.get("footprint", (0.0, 0.0))),
                                  max_speed=float(info.get("max_speed", 0.0)), max_yaw_rate=0.0,
                                  capabilities=frozenset(info.get("capabilities", [])))
        else:
            robot = build("robot", {"type": info["robot_type"]}, robot_id=self.rid,
                          index=int(info.get("index", 0)))
            self.spec = robot.spec
        bcfg = self.cfg.get("brain", "fsm")
        if isinstance(bcfg, str):
            bcfg = {"type": bcfg}
        self.brain = build("brain", bcfg, robot_id=self.rid, spec=self.spec)
        self._subscribe_sensors(info)
        # Create the brain_events publisher now (publishers are lazy) so DDS discovery with the
        # sim's RemoteBrain completes before the first real status/event; otherwise short runs can
        # lose every status update to the discovery race.
        self.bus.publish_ros(f"/{self.rid}/brain_events", C.event_to_ros(
            BrainEvent(0.0, self.rid, "status", -1, {"text": "brain node ready"})))

    def _subscribe_sensors(self, info: dict) -> None:
        done = self.__dict__.setdefault("_sensor_topics", set())
        for name, s in (info.get("sensors") or {}).items():
            if s["topic"] not in done:
                done.add(s["topic"])
                self.bus.subscribe(s["topic"], self._sensor_cb(name))

    def _sensor_cb(self, name):
        def cb(_t, msg):
            self.sensors[name] = msg
            self.new_msgs[name] = msg
        return cb

    def _on_obs(self, _t, st: dict) -> None:
        if self.brain is None:
            return
        obs = Observation(
            t=float(st.get("t", 0.0)), robot_id=self.rid, spec=self.spec,
            pose_est=Pose(*st["pose_est"]), pose_cov=np.asarray(st["pose_cov"]).reshape(6, 6),
            twist_est=Twist(*st["twist_est"]), battery=st["battery"], payload=st["payload"],
            payload_capacity=st["payload_capacity"], joint_pos=st["joint_pos"],
            ee_pos=st["ee_pos"], tool_state=st["tool_state"], held_fruit=st["held_fruit"],
            sensors=dict(self.sensors), new_msgs=self.new_msgs, tasks=list(self.tasks),
            belief=self.belief, prior_map=self.prior_map, instruction=st.get("instruction", ""),
            peers=self.peers)
        self.new_msgs = {}
        if self.n_acts == 0:
            self.brain.reset(obs)
        cmd = self.brain.act(obs)
        self.n_acts += 1
        self.bus.publish_ros(f"/{self.rid}/cmd", C.command_to_ros(cmd, obs.t))
        for ev in self.brain.outbox:
            self.bus.publish_ros(f"/{self.rid}/brain_events", C.event_to_ros(ev))
        self.brain.outbox.clear()
        # on change, and re-sent every sim second: the first one can be lost to a discovery race
        if (self.brain.status_text != getattr(self, "_last_status", None)
                or obs.t - getattr(self, "_last_status_t", -1e18) >= 1.0):
            self._last_status = self.brain.status_text
            self._last_status_t = obs.t
            self.bus.publish_ros(f"/{self.rid}/brain_events", C.event_to_ros(
                BrainEvent(obs.t, self.rid, "status", -1, {"text": self.brain.status_text})))

    def spin(self, duration: float | None = None) -> None:
        end = None if duration is None else time.perf_counter() + duration
        import rclpy
        from rclpy.executors import ExternalShutdownException
        try:
            while rclpy.ok(context=self.bus.node.context) and (end is None or time.perf_counter() < end):
                self.bus.executor.spin_once(timeout_sec=0.05)
        except ExternalShutdownException:      # SIGINT/SIGTERM: rclpy's signal handler shut down
            pass
