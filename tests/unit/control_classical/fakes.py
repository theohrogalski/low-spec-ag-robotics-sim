"""Lightweight fakes for closed-loop tests of the classical skills/brains.

Independent of the real world/robots/sensors packages: kinematic unicycle /
bicycle (Ackermann) bases, first-order-lag point-mass drone, ideal arm
(ee moves toward ee_target at bounded speed inside its reach sphere), a toy
fruit/tool model and a perfect detector.  Only the *contracts*
(Observation, Command, msgs, FruitBelief, Task) are shared with the real code.
"""
from __future__ import annotations

import math

import numpy as np

from agsim.control.base import Observation
from agsim.coordination.base import BeliefStatus, FruitBelief
from agsim.core.types import Pose, Task, Twist
from agsim.robots.base import RobotSpec
from agsim.sensors.msgs import (DetectionsMsg, Detection, ForceTorqueMsg, Header, LaserScanMsg)

KIND_CAPS = {
    "drone": frozenset({"fly", "scout"}),
    "tank": frozenset({"harvest"}),
    "small_4w": frozenset({"harvest"}),
    "large_4w": frozenset({"harvest", "transport"}),
}


def make_spec(kind="small_4w", caps=None, arm_reach=1.3, payload_capacity=20, max_speed=1.0, params=None,
              footprint=None, n_arms=1, name=None):
    if footprint is None:
        footprint = {"drone": (0.6, 0.6), "tank": (1.0, 0.7), "small_4w": (1.0, 0.7), "large_4w": (2.5, 1.6)}[kind]
    prm = {"arm_mount": (0.0, 0.0, 0.7)}
    if kind == "large_4w":
        prm.update({"wheelbase": 1.8, "max_steer": 0.45})        # Rmin = 1.8/tan(.45) = 3.73 m
    prm.update(params or {})
    sf = {"camera": ((0.2, 0.0, 1.0), (0.0, 0.0, 0.0)), "lidar": ((0.5, 0.0, 0.3), (0.0, 0.0, 0.0))}
    return RobotSpec(name=name or kind, kind=kind, urdf_path="", mass=50.0, footprint=footprint,
                     max_speed=max_speed, max_yaw_rate=1.2,
                     capabilities=caps if caps is not None else KIND_CAPS[kind], n_arms=n_arms,
                     arm_reach=arm_reach, payload_capacity=payload_capacity, sensor_frames=sf, params=prm)


# ------------------------------------------------------------------ orchard
class FakeOrchard:
    """rows along +x at y = row_y[k]; trees every `spacing` m; lanes between rows
    and outside the first/last row; bins & chargers in the west headland."""

    def __init__(self, rows=3, trees_per_row=6, row_spacing=3.6, spacing=1.2, x0=5.0, canopy_r=0.7,
                 height=3.0, headland=8.0):
        self.trees = []
        tid = 0
        self.row_y = [k * row_spacing for k in range(rows)]
        for k, y in enumerate(self.row_y):
            for j in range(trees_per_row):
                self.trees.append({"id": tid, "pos": (x0 + j * spacing, y, 0.0), "height": height,
                                   "canopy_radius": canopy_r, "row": k, "architecture": "v_trellis"})
                tid += 1
        x1 = x0 + (trees_per_row - 1) * spacing
        self.lanes = []
        ys = [self.row_y[0] - row_spacing / 2] + [y + row_spacing / 2 for y in self.row_y]
        for i, y in enumerate(ys):
            self.lanes.append({"id": i, "p0": (x0 - 1.0, y), "p1": (x1 + 1.0, y), "width": row_spacing - 2 * 0.5,
                               "trees_left": [], "trees_right": []})
        self.bins = [{"id": 0, "pos": (x0 - 5.0, 0.0, 0.0), "capacity": 400, "count": 0},
                     {"id": 1, "pos": (x0 - 5.0, ys[-1], 0.0), "capacity": 400, "count": 0}]
        self.charging = [{"id": 0, "pos": (x0 - 6.0, ys[0], 0.0)}]
        self.bounds = (x0 - headland - 2, x1 + headland + 2, ys[0] - 3, ys[-1] + 3)
        self.prior_map = {"lanes": self.lanes, "trees": self.trees, "bins": self.bins,
                          "charging": self.charging, "bounds": self.bounds}
        self.lane_y = ys


# ------------------------------------------------------------------ fruit
class FakeFruits:
    def __init__(self, pos, tree_id=None, detach_force=None, swing_amp=0.0, swing_period=1.3,
                 blocked=None, slippery=None):
        self.anchor = np.asarray(pos, float).reshape(-1, 3).copy()
        n = self.anchor.shape[0]
        self.pos = self.anchor.copy()
        self.on_tree = np.ones(n, bool)
        self.tree_id = np.zeros(n, int) if tree_id is None else np.asarray(tree_id, int)
        self.detach_force = np.full(n, 15.0) if detach_force is None else np.asarray(detach_force, float)
        self.swing_amp = swing_amp
        self.swing_w = 2 * math.pi / swing_period
        self.blocked = np.zeros(n, bool) if blocked is None else np.asarray(blocked, bool)
        self.slippery = np.zeros(n, bool) if slippery is None else np.asarray(slippery, bool)

    def step(self, t):
        if self.swing_amp > 0:
            ph = np.arange(self.pos.shape[0]) * 0.7
            off = self.swing_amp * np.sin(self.swing_w * t + ph)
            sw = self.on_tree
            self.pos[sw, 0] = self.anchor[sw, 0] + off[sw]
            self.pos[sw, 2] = self.anchor[sw, 2] + 0.5 * off[sw] ** 2 / 0.08


# ------------------------------------------------------------------ belief
def make_belief(pos, tree_id=None, status=None, cov=1e-5):
    pos = np.asarray(pos, float).reshape(-1, 3)
    m = pos.shape[0]
    return FruitBelief(est_pos=pos.copy(), cov=np.repeat(np.eye(3)[None] * cov, m, axis=0),
                       n_obs=np.full(m, 3), last_seen=np.zeros(m),
                       status=np.full(m, BeliefStatus.CONFIRMED, np.int8) if status is None else np.asarray(status, np.int8),
                       ripeness=np.full(m, 0.9), score=np.full(m, 0.9),
                       tree_id=np.zeros(m, int) if tree_id is None else np.asarray(tree_id, int),
                       gt_id=np.arange(m, dtype=np.int32), attempts=np.zeros(m, int), best_visibility=np.ones(m))


def belief_add(b: FruitBelief, dets, gate=0.08, tree_of=None):
    """Toy data association: append detections farther than gate from all entries."""
    for d in dets:
        p = np.asarray(d.position, float)
        if b.m and np.min(np.linalg.norm(b.est_pos - p, axis=1)) < gate:
            continue
        tid = tree_of(p) if tree_of else 0
        for name, val in (("est_pos", p[None]), ("cov", np.eye(3)[None] * 1e-4), ("n_obs", [1]), ("last_seen", [0.0]),
                          ("status", np.array([BeliefStatus.CONFIRMED], np.int8)), ("ripeness", [0.9]),
                          ("score", [0.9]), ("tree_id", [tid]), ("gt_id", [d.fruit_id]), ("attempts", [0]),
                          ("best_visibility", [1.0])):
            setattr(b, name, np.concatenate([getattr(b, name), np.asarray(val, dtype=getattr(b, name).dtype)]))


# ------------------------------------------------------------------ robot
class FakeRobot:
    def __init__(self, spec: RobotSpec, pose: Pose, battery=1.0):
        self.spec = spec
        self.pose = pose.copy()
        self.vel = np.zeros(3)         # drone world velocity / ground (v, 0, w)
        self.battery = battery
        self.payload = 0
        self.tool_state = "open"
        self.held = -1
        self.attached = False
        self.grasp_pt = None
        self.force = 0.0
        self.drone = spec.kind == "drone"
        self.ee = self._rest_ee()
        self.cmd_log = []              # (vx, wz) ground commands
        self.R = 0.0
        if spec.kind == "large_4w":
            p = spec.params
            self.R = p["wheelbase"] / math.tan(p["max_steer"])
        self.collided = False

    def shoulder(self):
        m = np.asarray(self.spec.params.get("arm_mount", (0, 0, 0.5)), float)
        c, s = math.cos(self.pose.yaw), math.sin(self.pose.yaw)
        return np.array([self.pose.x + c * m[0] - s * m[1], self.pose.y + s * m[0] + c * m[1], self.pose.z + m[2]])

    def _rest_ee(self):
        if self.drone:
            c, s = math.cos(self.pose.yaw), math.sin(self.pose.yaw)
            return self.pose.position + np.array([0.35 * c, 0.35 * s, -0.1])
        return self.shoulder() + np.array([0.0, 0.0, 0.3])

    def step(self, cmd, dt, fruits: FakeFruits | None, t, chargers=(), bins=()):
        tw = cmd.twist or Twist()
        if self.drone:
            vcmd = np.array([tw.vx, tw.vy, tw.vz])
            self.vel += (vcmd - self.vel) * min(1.0, dt / 0.3)          # first-order lag
            p = self.pose.position + self.vel * dt
            self.pose.x, self.pose.y, self.pose.z = p
            self.pose.z = max(self.pose.z, 0.0)
            self.pose.yaw = float((self.pose.yaw + tw.wz * dt + math.pi) % (2 * math.pi) - math.pi)
            self.battery -= 2e-4 * dt
        else:
            v, w = float(tw.vx), float(tw.wz)
            v = float(np.clip(v, -self.spec.max_speed, self.spec.max_speed))
            self.cmd_log.append((v, w))
            if self.R > 0:
                w = float(np.clip(w, -abs(v) / self.R, abs(v) / self.R))
            if cmd.stop:
                v = w = 0.0
            self.pose.x += v * math.cos(self.pose.yaw) * dt
            self.pose.y += v * math.sin(self.pose.yaw) * dt
            self.pose.yaw = float((self.pose.yaw + w * dt + math.pi) % (2 * math.pi) - math.pi)
            self.vel = np.array([v, 0.0, w])
            self.battery -= 1e-4 * dt
        for c in chargers:
            if np.linalg.norm(np.asarray(c["pos"][:2]) - [self.pose.x, self.pose.y]) < 0.6 and \
                    np.linalg.norm(self.vel[:2]) < 0.05:
                self.battery = min(1.0, self.battery + 0.05 * dt)
        self._arm(cmd, dt, fruits)
        self._tool(cmd, fruits, bins)

    def _arm(self, cmd, dt, fruits):
        self.force = 0.0
        if self.drone:
            c, s = math.cos(self.pose.yaw), math.sin(self.pose.yaw)
            self.ee = self.pose.position + np.array([0.35 * c, 0.35 * s, -0.1])
            if self.attached and self.grasp_pt is not None:
                r = self.ee - self.grasp_pt
                n = np.linalg.norm(r)
                if n > 0.02:                                           # tethered by the stem
                    back = r / n * (n - 0.02)
                    self.pose.x -= back[0]; self.pose.y -= back[1]; self.pose.z -= back[2]
                    self.ee = self.ee - back
                    self.vel[:] = 0.0
                    self.force = float(cmd.pull_force)
            return
        if cmd.ee_target is None:
            return
        tgt = np.asarray(cmd.ee_target, float)
        sh = self.shoulder()
        d = tgt - sh
        n = np.linalg.norm(d)
        if n > self.spec.arm_reach:
            tgt = sh + d / n * self.spec.arm_reach
        if fruits is not None:
            for i in np.nonzero(fruits.blocked & fruits.on_tree)[0]:
                r = tgt - fruits.pos[i]
                if np.linalg.norm(r) < 0.10:
                    tgt = fruits.pos[i] + (r / max(np.linalg.norm(r), 1e-9)) * 0.10
                    self.force = 20.0
        if self.attached and self.grasp_pt is not None:
            r = tgt - self.grasp_pt
            if np.linalg.norm(r) > 0.02:
                tgt = self.grasp_pt + r / np.linalg.norm(r) * 0.02
                self.force = max(self.force, float(cmd.pull_force))
        step = tgt - self.ee
        sn = np.linalg.norm(step)
        vmax = 0.6
        self.ee = tgt if sn < vmax * dt else self.ee + step / sn * vmax * dt

    def _tool(self, cmd, fruits, bins):
        tool = cmd.tool
        if fruits is not None and self.held >= 0 and not self.attached:
            fruits.pos[self.held] = self.ee
        if tool == "close" and self.tool_state == "open":
            if fruits is not None:
                d = np.linalg.norm(fruits.pos - self.ee, axis=1)
                d[~fruits.on_tree] = np.inf
                i = int(np.argmin(d))
                if d[i] < 0.045:
                    self.tool_state, self.held, self.attached, self.grasp_pt = "holding", i, True, self.ee.copy()
                    return
            self.tool_state = "closed"
        elif tool == "pull" and self.attached:
            i = self.held
            if fruits.slippery[i] and cmd.pull_force > 8.0:
                self.tool_state, self.held, self.attached = "closed", -1, False
                return
            if cmd.pull_force >= fruits.detach_force[i]:
                self.attached = False
                fruits.on_tree[i] = False
        elif tool == "release":
            if self.held >= 0 and not self.attached:
                self.payload += 1
                fruits.pos[self.held] = np.nan
                self.held = -1
                self.tool_state = "open"
            elif self.held < 0 and self.payload > 0:
                p = np.array([self.pose.x, self.pose.y])
                if any(np.linalg.norm(np.asarray(b["pos"][:2]) - p) < 2.5 for b in bins):
                    self.payload = 0
            elif self.held < 0:
                self.tool_state = "open"
        elif tool == "open":
            if self.held >= 0 and not self.attached:
                fruits.on_tree[self.held] = False
            self.tool_state, self.held, self.attached = "open", -1, False


# ------------------------------------------------------------------ harness
class Harness:
    """Closed loop: controller (skill or brain) <-> FakeRobot (+fruit, camera, lidar)."""

    def __init__(self, robot: FakeRobot, orchard: FakeOrchard | None = None, fruits: FakeFruits | None = None,
                 belief: FruitBelief | None = None, dt=0.05, cam_rate=10.0, cam_range=2.5,
                 obstacles=None, lidar=False, tasks=None, scan_belief=False):
        self.r, self.o, self.f, self.b = robot, orchard, fruits, belief
        self.dt, self.t = dt, 0.0
        self.cam_period, self.cam_range = 1.0 / cam_rate, cam_range
        self._next_cam = 0.0
        self.obstacles = obstacles or []           # [(x, y, r)]
        self.lidar = lidar
        self.tasks = tasks if tasks is not None else []
        self.sensors: dict = {}
        self.scan_belief = scan_belief
        self.traj = []

    def tree_of(self, p):
        if self.o is None:
            return 0
        xy = np.array([t["pos"][:2] for t in self.o.trees])
        return int(self.o.trees[int(np.argmin(np.linalg.norm(xy - p[:2], axis=1)))]["id"])

    def _camera(self):
        r = self.r
        dets = []
        if self.f is not None:
            cam = r.pose.position + np.array([0, 0, 0.0 if r.drone else 1.0])
            ok = self.f.on_tree & (np.linalg.norm(self.f.pos - cam, axis=1) < self.cam_range)
            for i in np.nonzero(ok)[0]:
                dets.append(Detection(fruit_id=int(i), bbox=(0, 0, 1, 1), score=0.95, position=self.f.pos[i].copy(),
                                      position_cov=np.eye(3) * 1e-6, visibility=1.0, ripeness_est=0.9))
        # gimbal camera looking at the nearest tree / fruit cloud (fake)
        if self.o is not None:
            xy = np.array([t["pos"][:2] for t in self.o.trees])
            k = int(np.argmin(np.linalg.norm(xy - [r.pose.x, r.pose.y], axis=1)))
            look = np.array([xy[k][0], xy[k][1], 1.5]) - r.pose.position
        else:
            look = np.array([1.0, 0.0, 0.0])
        if self.b is not None and self.b.m:
            d = np.linalg.norm(self.b.est_pos - r.pose.position, axis=1)
            look = self.b.est_pos[int(np.argmin(d))] - (r.pose.position + np.array([0, 0, 0.0 if r.drone else 1.0]))
        yaw = math.atan2(look[1], look[0])
        pitch = -math.atan2(look[2], math.hypot(look[0], look[1]))
        cp = np.array([r.pose.x, r.pose.y, r.pose.z + (0 if r.drone else 1.0), 0.0, pitch, yaw])
        return DetectionsMsg(Header(self.t, "camera"), dets, cp)

    def _scan(self):
        r = self.r
        n = 181
        ang = np.linspace(-math.pi / 2, math.pi / 2, n)
        rng = np.full(n, np.inf)
        o = np.array([r.pose.x + 0.5 * math.cos(r.pose.yaw), r.pose.y + 0.5 * math.sin(r.pose.yaw)])
        for (x, y, rad) in self.obstacles:
            c = np.array([x, y]) - o
            dirs = np.stack([np.cos(ang + r.pose.yaw), np.sin(ang + r.pose.yaw)], 1)
            b = dirs @ c
            disc = b ** 2 - (c @ c - rad ** 2)
            hit = (disc >= 0) & (b > 0)
            tt = b - np.sqrt(np.maximum(disc, 0))
            rng = np.where(hit & (tt > 0) & (tt < rng), tt, rng)
        return LaserScanMsg(Header(self.t, "lidar"), -math.pi / 2, math.pi / 2, math.pi / 180, 0.05, 20.0,
                            rng.astype(np.float32))

    def obs(self) -> Observation:
        r = self.r
        new = {}
        if self.t + 1e-9 >= self._next_cam:
            self._next_cam += self.cam_period
            new["camera"] = self._camera()
            if self.scan_belief and self.b is not None:
                belief_add(self.b, new["camera"].detections, tree_of=self.tree_of)
        if self.lidar:
            new["lidar"] = self._scan()
        new["ft"] = ForceTorqueMsg(Header(self.t, "ft"), np.array([0.0, 0.0, r.force]), np.zeros(3))
        self.sensors.update(new)
        if r.drone:
            tw = Twist(vx=r.vel[0], vy=r.vel[1], vz=r.vel[2])
        else:
            tw = Twist(vx=r.vel[0], wz=r.vel[2])
        return Observation(t=self.t, robot_id="r0", spec=r.spec, pose_est=r.pose.copy(), pose_cov=np.eye(6) * 1e-4,
                           twist_est=tw, battery=r.battery, payload=r.payload,
                           payload_capacity=r.spec.payload_capacity, joint_pos=np.zeros(6), ee_pos=r.ee.copy(),
                           tool_state=r.tool_state, held_fruit=r.held, sensors=dict(self.sensors), new_msgs=new,
                           tasks=list(self.tasks), belief=self.b,
                           prior_map=self.o.prior_map if self.o else {}, peers={})

    def run(self, ctrl, T, until=None, on_step=None):
        """ctrl: Skill (tick) or Brain (act). Runs until skill finishes / until(h) / T."""
        is_skill = hasattr(ctrl, "tick")
        n = int(round(T / self.dt))
        for _ in range(n):
            if self.f is not None:
                self.f.step(self.t)
            o = self.obs()
            cmd = ctrl.tick(o) if is_skill else ctrl.act(o)
            if on_step:
                on_step(self, o, cmd, ctrl)
            self.r.step(cmd, self.dt, self.f, self.t,
                        chargers=self.o.charging if self.o else (), bins=self.o.bins if self.o else ())
            self.traj.append(self.r.pose.position.copy())
            self.t += self.dt
            if is_skill and ctrl.status != "running":
                return ctrl
            if until is not None and until(self):
                break
        return ctrl
