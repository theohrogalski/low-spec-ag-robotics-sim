"""Minimal stand-in for ``agsim.core.sim.Simulation`` (documented API only).

Used by the ROS team's tests and by ``sim_node sim_impl:=fake`` so the ROS
plumbing (topics, TF, safety monitor, distributed brains) can be exercised
independently of the runtime / world / robots teams. Kinematic robots
(unicycle ground robots, velocity-controlled drones), a couple of synthetic
sensors (imu, odom, detections, scan, points), and a trivial "circle" brain.
NOT a physics simulator.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from agsim.control.base import Brain, Observation
from agsim.core.bus import LocalBus
from agsim.core.registry import build, lookup, register
from agsim.core.types import Pose, Task, Twist, rpy_to_matrix
from agsim.robots.base import Command, RobotSpec, RobotState
from agsim.sensors.msgs import (Detection, DetectionsMsg, Header, ImuMsg, LaserScanMsg,
                                OdometryMsg, PointCloudMsg)

_URDF_DIR = os.path.join(os.path.dirname(__file__), "data")


def fake_urdf_path(kind: str) -> str:
    return os.path.join(_URDF_DIR, "drone.urdf" if kind == "drone" else "ground.urdf")


class FakeRobot:
    def __init__(self, rid: str, index: int, kind: str, pose: Pose):
        self.id, self.index = rid, index
        self.spec = RobotSpec(name=rid, kind=kind, urdf_path=fake_urdf_path(kind),
                              mass=2.0 if kind == "drone" else 50.0,
                              footprint=(0.6, 0.6) if kind == "drone" else (1.0, 0.7),
                              max_speed=3.0 if kind == "drone" else 1.5, max_yaw_rate=1.5,
                              capabilities=frozenset({"fly", "scout"} if kind == "drone" else {"harvest"}),
                              sensor_frames={"imu_link": ((0, 0, 0.1), (0, 0, 0)),
                                             "camera_link": ((0.3, 0, 0.2), (0, 0.3, 0))},
                              params={"height": 0.3 if kind == "drone" else 1.0})
        self.state = RobotState(pose=pose.copy())
        self.command = Command()
        self.sensors = {}
        self._init_pose = pose.copy()

    kind = property(lambda self: self.spec.kind)

    def reset(self, pose=None):
        self.state = RobotState(pose=(pose or self._init_pose).copy())
        self.command = Command()

    def apply_command(self, cmd: Command) -> None:
        self.command = cmd

    def step(self, dt: float, env=None) -> None:
        c, s = self.command, self.state
        if c.stop:
            s.twist = Twist()
            return
        p = s.pose
        tw = c.twist
        if self.spec.kind == "drone":
            v = np.clip([tw.vx, tw.vy, tw.vz], -self.spec.max_speed, self.spec.max_speed)
            p.x += v[0] * dt
            p.y += v[1] * dt
            p.z += v[2] * dt
            s.twist = Twist(*v, 0, 0, tw.wz)
        else:
            v = float(np.clip(tw.vx, -self.spec.max_speed, self.spec.max_speed))
            p.x += v * np.cos(p.yaw) * dt
            p.y += v * np.sin(p.yaw) * dt
            s.twist = Twist(v, 0, 0, 0, 0, tw.wz)
        p.yaw = float((p.yaw + tw.wz * dt + np.pi) % (2 * np.pi) - np.pi)
        s.distance_travelled += float(np.hypot(s.twist.vx, s.twist.vy)) * dt
        s.battery = max(0.0, s.battery - 1e-5)

    def footprint_radius(self) -> float:
        l, w = self.spec.footprint
        return 0.5 * float(np.hypot(l, w))

    def link_transforms(self) -> dict:
        T = np.eye(4)
        T[:3, :3] = self.state.pose.rotation_matrix()
        T[:3, 3] = self.state.pose.position
        out = {"base_link": T}
        top = np.eye(4)
        top[2, 3] = 0.15
        out["top_link"] = T @ top
        return out

    def visuals(self):
        return []


@register("brain", "ros_demo_circle")
class CircleBrain(Brain):
    """Drives a slow circle (ground) / hovers with a slow yaw (drone). Demo only."""

    def act(self, obs: Observation) -> Command:
        self.status_text = f"circling t={obs.t:.1f}"
        spd = float(self.cfg.get("speed", 0.5))
        return Command(twist=Twist(vx=spd, wz=float(self.cfg.get("yaw_rate", 0.3))))


@dataclass
class _FakeEnv:
    events: list = field(default_factory=list)

    def trees(self):
        return {"pos": np.array([[x, y, 0.0] for x in (2.0, 4.0) for y in (0.0, 3.6)])}


class FakeSimulation:
    """API subset of ``agsim.core.sim.Simulation``.

    cfg: {sim: {dt, bus}, robots: [{id, kind, pose: [x,y,z,yaw], brain: {...}}],
          sensors: bool, image: bool}
    """

    def __init__(self, cfg: dict | None = None, bus=None):
        cfg = cfg or {}
        self.cfg = cfg
        self.dt = float(cfg.get("sim", {}).get("dt", 0.01))
        bcfg = cfg.get("sim", {}).get("bus", "local")
        self.bus = bus if bus is not None else build("bus", bcfg)
        rcfg = cfg.get("robots") or [
            {"id": "drone_0", "kind": "drone", "pose": [0, 0, 3, 0]},
            {"id": "ground_0", "kind": "small_4w", "pose": [0, 2, 0, 0]}]
        self.robots = [FakeRobot(r["id"], i, r.get("kind", "small_4w"),
                                 Pose(*r.get("pose", [0, 0, 0, 0])[:3], 0, 0,
                                      (r.get("pose", [0, 0, 0, 0]) + [0])[3]))
                       for i, r in enumerate(rcfg)]
        self.robot_by_id = {r.id: r for r in self.robots}
        self.brains = {r.id: build("brain", rc.get("brain", {"type": "ros_demo_circle"}),
                                   robot_id=r.id, spec=r.spec) for r, rc in zip(self.robots, rcfg)}
        self.estimators = {}
        self.env = _FakeEnv()
        self.belief = None
        self.task_queues = {r.id: [Task(id=i, kind="goto", target=np.array([5.0, i, 0.0]),
                                        assigned_to=r.id, status="assigned")]
                            for i, r in enumerate(self.robots)}
        self.with_sensors = bool(cfg.get("sensors", True))
        self.allocator = "greedy"
        self.t = 0.0
        self.step_count = 0
        self._next_act = {r.id: 0.0 for r in self.robots}
        self._next_sensor = 0.0
        if hasattr(self.bus, "attach"):
            self.bus.attach(self)

    # ---- API
    def reset(self, seed=None):
        self.t = 0.0
        self.step_count = 0
        for r in self.robots:
            r.reset()
        self._next_act = {r.id: 0.0 for r in self.robots}

    def _obs(self, r) -> Observation:
        s = r.state
        return Observation(t=self.t, robot_id=r.id, spec=r.spec, pose_est=s.pose.copy(),
                           pose_cov=np.eye(6) * 1e-3, twist_est=s.twist, battery=s.battery,
                           payload=s.payload, payload_capacity=s.payload_capacity,
                           joint_pos=s.joint_pos, ee_pos=s.ee_pos, tool_state=s.tool_state,
                           held_fruit=s.held_fruit, sensors={}, new_msgs={},
                           tasks=self.task_queues.get(r.id, []), belief=self.belief,
                           prior_map={"bounds": [[-50, -50], [50, 50]]})

    def _publish_sensors(self):
        for r in self.robots:
            p = r.state.pose
            h = Header(self.t, "imu_link")
            self.bus.publish(f"/{r.id}/imu", ImuMsg(h, p.quaternion(), np.zeros(3),
                                                     np.array([0, 0, 9.81])))
            self.bus.publish(f"/{r.id}/odom", OdometryMsg(Header(self.t, "odom"), "base_link",
                                                          np.array([p.x, p.y, p.z, p.roll, p.pitch, p.yaw]),
                                                          r.state.twist.as_array()))
            det = Detection(7, (10, 10, 30, 30), 0.9, p.position + np.array([1.0, 0, 0]),
                            np.eye(3) * 1e-3, 0.8, 0.7)
            self.bus.publish(f"/{r.id}/camera/detections",
                             DetectionsMsg(Header(self.t, "camera_link"), [det],
                                           np.array([p.x, p.y, p.z, 0, 0, p.yaw])))
            ang = np.linspace(-np.pi, np.pi, 360, endpoint=False).astype(np.float32)
            rng = np.full(360, 5.0, np.float32)
            self.bus.publish(f"/{r.id}/scan", LaserScanMsg(Header(self.t, "base_link"), -np.pi,
                                                            np.pi, 2 * np.pi / 360, 0.1, 30.0, rng))
            pts = np.stack([np.cos(ang) * 5, np.sin(ang) * 5, np.zeros(360)], 1).astype(np.float32)
            self.bus.publish(f"/{r.id}/points", PointCloudMsg(Header(self.t, "base_link"), pts))

    def step(self):
        for r in self.robots:
            r.step(self.dt, self.env)
        self.t += self.dt
        self.step_count += 1
        if self.with_sensors and self.t + 1e-9 >= self._next_sensor:
            self._next_sensor += 0.1
            self._publish_sensors()
        for r in self.robots:
            b = self.brains[r.id]
            if self.t + 1e-9 >= self._next_act[r.id]:
                self._next_act[r.id] += 1.0 / b.control_hz
                cmd = b.act(self._obs(r))
                est = getattr(self.bus, "estopped", None)
                if est is not None and est(r.id):      # same contract as agsim.core.sim
                    cmd.stop = True
                r.apply_command(cmd)
                for ev in b.outbox:
                    self.env.events.append({"t": ev.t, "kind": ev.kind, "robot_id": ev.robot_id,
                                            "task_id": ev.task_id, **ev.data})
                b.outbox.clear()
        self.bus.spin_once()

    def run(self, duration, callback=None):
        n = int(round(duration / self.dt))
        for _ in range(n):
            self.step()
            if callback:
                callback(self)

    def set_brain(self, robot_id: str, brain_cfg: dict):
        r = self.robot_by_id[robot_id]
        old = self.brains.get(robot_id)
        if old is not None:
            old.close()
        self.brains[robot_id] = build("brain", brain_cfg, robot_id=robot_id, spec=r.spec)
        self._next_act[robot_id] = self.t

    def set_allocator(self, name: str):
        self.allocator = name

    def snapshot(self) -> dict:
        return {"t": self.t, "step": self.step_count, "wall_fps": 0.0,
                "robots": [{"id": r.id, "kind": r.kind, "index": r.index,
                            "pose": np.array([r.state.pose.x, r.state.pose.y, r.state.pose.z,
                                              r.state.pose.roll, r.state.pose.pitch, r.state.pose.yaw]),
                            "link_tf": r.link_transforms()} for r in self.robots]}

    def metrics(self) -> dict:
        return {"t": self.t, "picked": 0, "distance": sum(r.state.distance_travelled for r in self.robots)}

    def close(self):
        self.bus.close()


def make_sim(cfg: dict, bus=None):
    """Real Simulation if available (runtime team) else FakeSimulation."""
    try:
        from agsim.core.sim import Simulation
    except ImportError:
        return FakeSimulation(cfg, bus=bus)
    return Simulation(cfg)


__all__ = ["FakeSimulation", "FakeRobot", "CircleBrain", "make_sim", "lookup", "rpy_to_matrix"]
