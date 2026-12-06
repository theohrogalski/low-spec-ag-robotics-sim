"""Tiny fake env / robots / sensor / brain implementing the contracts, for runtime tests ONLY.

Registered under names starting with ``_fake`` so they never collide with real plugins.
"""
from __future__ import annotations

import numpy as np

from agsim.control.base import Brain
from agsim.core.registry import register
from agsim.core.types import FruitState, Pose, Twist
from agsim.coordination.base import BeliefStatus
from agsim.robots.base import Command, Robot, RobotSpec
from agsim.sensors.base import Sensor
from agsim.sensors.msgs import Detection, DetectionsMsg, Header
from agsim.world.base import Environment, FruitField, PickOutcome, PickRequest


@register("environment", "_fake_orchard")
class FakeOrchard(Environment):
    def reset(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        c = self.cfg
        rows, tpr = int(c.get("rows", 2)), int(c.get("trees_per_row", 4))
        self.row_spacing, self.tree_spacing = float(c.get("row_spacing", 3.6)), float(c.get("tree_spacing", 1.5))
        self._trees = []
        pos = []
        tid = []
        for r in range(rows):
            for k in range(tpr):
                i = len(self._trees)
                xy = (k * self.tree_spacing, r * self.row_spacing)
                self._trees.append({"id": i, "pos": (xy[0], xy[1], 0.0), "height": 3.0,
                                    "canopy_radius": 0.6, "row": r, "architecture": "fake"})
                nf = int(c.get("fruits_per_tree", 10))
                ang = rng.uniform(0, 2 * np.pi, nf)
                rad = rng.uniform(0.3, 0.6, nf)
                z = rng.uniform(0.6, 3.0, nf)
                pos.append(np.c_[xy[0] + rad * np.cos(ang), xy[1] + rad * np.sin(ang), z])
                tid += [i] * nf
        P = np.vstack(pos)
        n = P.shape[0]
        z = np.zeros(n)
        self.fruits = FruitField(pos=P, vel=np.zeros((n, 3)), anchor=P.copy(), stem_len=z + 0.03,
                                 radius=z + 0.04, mass=z + 0.15, ripeness=rng.uniform(0.5, 1, n),
                                 detach_force=z + 15, bend_factor=z + 0.6,
                                 state=np.zeros(n, np.int8), tree_id=np.array(tid, np.int32),
                                 cluster_id=np.full(n, -1, np.int32), bruise=z.copy(),
                                 holder=np.full(n, -1, np.int32), branch_id=np.full(n, -1, np.int32))
        self.rng = rng
        self.events = []
        self.t = 0.0

    def step(self, dt):
        self.t += dt

    def bounds(self):
        return (-12.0, 4 * self.tree_spacing + 12, -6.0, self.row_spacing * 2 + 6)

    def lanes(self):
        rows = int(self.cfg.get("rows", 2))
        x1 = (int(self.cfg.get("trees_per_row", 4)) - 1) * self.tree_spacing
        out = []
        for i in range(rows + 1):
            y = (i - 0.5) * self.row_spacing
            out.append({"id": i, "p0": (-0.5, y), "p1": (x1 + 0.5, y), "width": 2.5,
                        "trees_left": [], "trees_right": []})
        return out

    def trees(self):
        return self._trees

    def bins(self):
        return [{"id": 0, "pos": (-6.0, 1.8, 0.0), "capacity": 1000, "count": 0}]

    def fruit_visibility(self, eye, fruit_ids, n_samples=8):
        return np.ones(len(fruit_ids))

    def interact(self, req: PickRequest) -> PickOutcome:
        f = self.fruits
        i = req.fruit_id
        if req.phase == "detach":
            if f.state[i] != FruitState.ON_TREE:
                return PickOutcome(False, "missed")
            u = self.rng.random()
            if u < 0.8:
                f.state[i] = FruitState.DETACHED_HELD
                f.holder[i] = req.robot_index
                self.events.append({"t": self.t, "type": "detached", "fruit_id": i, "robot_id": req.robot_id})
                return PickOutcome(True, "detached")
            if u < 0.9:
                f.state[i] = FruitState.DROPPED
                self.events.append({"t": self.t, "type": "dropped", "fruit_id": i, "robot_id": req.robot_id})
                return PickOutcome(False, "dropped")
            return PickOutcome(False, "slipped")
        if req.phase == "release":
            if f.state[i] != FruitState.DETACHED_HELD:
                return PickOutcome(False, "missed")
            f.state[i] = FruitState.IN_BIN if req.at_bin else FruitState.DROPPED
            if req.at_bin and self.rng.random() < 0.1:
                f.state[i] = FruitState.DAMAGED
            f.holder[i] = -1
            self.events.append({"t": self.t, "type": "binned" if req.at_bin else "dropped", "fruit_id": i})
            return PickOutcome(True, "binned")
        return PickOutcome(True, "moving")


class FakeCamera(Sensor):
    msg_type = DetectionsMsg
    topic_suffix = "camera/detections"

    def update(self, t, robot, env):
        f = env.fruits
        p = robot.state.pose.position
        ids = np.nonzero((np.sum((f.pos - p) ** 2, axis=1) < 3.5 ** 2) & (f.state == 0))[0]
        sig = float(self.cfg.get("sigma", 0.01))
        dets = []
        for i in ids:
            if self.rng.random() < 0.8:
                z = f.pos[i] + self.rng.normal(0, sig, 3)
                dets.append(Detection(int(i), (0, 0, 1, 1), 0.9, z, np.eye(3) * sig ** 2, 1.0, 0.8))
        if self.rng.random() < float(self.cfg.get("fp_rate", 0.2)):
            z = p + self.rng.uniform(-2, 2, 3)
            dets.append(Detection(-1, (0, 0, 1, 1), 0.5, z, np.eye(3) * sig ** 2, 0.0, 0.5))
        return DetectionsMsg(Header(t, self.frame_id), dets, np.zeros(6))


class _FakeRobot(Robot):
    KIND = "small_4w"
    CAPS = frozenset({"harvest"})
    FLY = False

    def __init__(self, cfg, robot_id, index):
        super().__init__(cfg, robot_id, index)
        self.spec = RobotSpec(name=robot_id, kind=self.KIND, urdf_path="", mass=50, footprint=(0.8, 0.6),
                              max_speed=1.0, max_yaw_rate=1.0, capabilities=self.CAPS,
                              payload_capacity=int(cfg.get("capacity", 20)), params={"max_pick_z": 2.5})
        rng = np.random.default_rng(index + 1000 * int(cfg.get("sensor_seed", 0)))
        self.sensors = {"camera": FakeCamera({"rate_hz": 5.0, **cfg.get("camera", {})}, "camera", rng=rng)}
        self._carried: list[int] = []

    def step(self, dt, env):
        st = self.state
        c = self.command
        v = np.array([c.twist.vx, c.twist.vy, c.twist.vz if self.FLY else 0.0])
        if c.stop:
            v[:] = 0
        sp = np.linalg.norm(v)
        if sp > self.spec.max_speed:
            v *= self.spec.max_speed / sp
            sp = self.spec.max_speed
        st.pose.x += v[0] * dt
        st.pose.y += v[1] * dt
        st.pose.z = max(0.0, st.pose.z + v[2] * dt)
        st.twist = Twist(*v)
        st.distance_travelled += sp * dt
        st.energy_used_j += (20 * sp + 5) * dt
        st.battery = max(0.0, 1.0 - st.energy_used_j / 3.6e6)
        if c.tool == "pull" and c.ee_target is not None and st.payload < st.payload_capacity:
            near = env.fruits_near(np.asarray(c.ee_target), 0.1)
            if near.size:
                i = int(near[np.argmin(np.sum((env.fruits.pos[near] - c.ee_target) ** 2, axis=1))])
                out = env.interact(PickRequest(self.id, self.index, i, "detach", np.asarray(c.ee_target)))
                if out.status == "detached":
                    self._carried.append(i)
                    st.payload = len(self._carried)
            self.command = Command()
        elif c.tool == "release":
            for i in self._carried:
                env.interact(PickRequest(self.id, self.index, i, "release", st.pose.position, at_bin=True))
            self._carried = []
            st.payload = 0
            self.command = Command()
        st.ee_pos = st.pose.position + np.array([0, 0, 1.0])


@register("robot", "_fake_ground")
class FakeGround(_FakeRobot):
    pass


@register("robot", "_fake_drone")
class FakeDrone(_FakeRobot):
    KIND = "drone"
    CAPS = frozenset({"fly", "harvest"})
    FLY = True


@register("robot", "_fake_scout")
class FakeScout(_FakeRobot):
    KIND = "drone"
    CAPS = frozenset({"fly", "scout"})
    FLY = True


@register("brain", "_fake_brain")
class FakeBrain(Brain):
    """Executes tasks[0]: goto target; harvest = pull at each fruit estimate; unload = release."""
    control_hz = 10.0

    def reset(self, obs):
        self._pending = None
        self._cur = None

    def _goto(self, obs, tgt, fly):
        p = obs.pose_est
        d = np.asarray(tgt, float)[:3] - np.array([p.x, p.y, p.z])
        if not fly:
            d[2] = 0
        n = np.linalg.norm(d)
        v = d / n * min(1.0, 2 * n) if n > 1e-6 else np.zeros(3)
        return Command(twist=Twist(*v)), n

    def act(self, obs):
        fly = "fly" in obs.spec.capabilities
        if self._pending is not None:
            bid, payload0, tid = self._pending
            self._pending = None
            if obs.payload > payload0:
                self.emit(obs, "fruit_picked", tid, belief_id=bid)
            else:
                self.emit(obs, "pick_failed", tid, belief_id=bid)
        if not obs.tasks:
            self.status_text = "idle"
            return Command()
        tk = obs.tasks[0]
        self.status_text = tk.kind
        if tk.kind == "scout_tree":
            cmd, d = self._goto(obs, tk.target, fly)
            if d < 0.3:
                self.emit(obs, "task_done", tk.id)
            return cmd
        if tk.kind.startswith("harvest"):
            b = obs.belief
            todo = [i for i in tk.fruit_ids if b.status[i] in (BeliefStatus.CONFIRMED, BeliefStatus.ASSIGNED)
                    and not (self._cur and i in self._cur.get("tried", set()))]
            if self._cur is None or self._cur["task"] != tk.id:
                self._cur = {"task": tk.id, "tried": set()}
                todo = list(tk.fruit_ids)
                todo = [i for i in todo if b.status[i] in (BeliefStatus.CONFIRMED, BeliefStatus.ASSIGNED)]
            if not todo:
                self.emit(obs, "task_done", tk.id)
                return Command()
            i = todo[0]
            tgt = b.est_pos[i]
            stand = tgt - np.array([0, 0, 1.0])
            cmd, d = self._goto(obs, stand if not fly else tgt - np.array([0, 0, 1.0]), fly)
            if d < 0.15 or (not fly and np.linalg.norm(stand[:2] - [obs.pose_est.x, obs.pose_est.y]) < 0.15):
                self._cur["tried"].add(i)
                self._pending = (i, obs.payload, tk.id)
                return Command(tool="pull", ee_target=tgt.copy())
            return cmd
        if tk.kind == "unload":
            cmd, d = self._goto(obs, tk.target, fly)
            if d < 0.5:
                if obs.payload == 0:
                    self.emit(obs, "task_done", tk.id)
                    return Command()
                return Command(tool="release")
            return cmd
        cmd, d = self._goto(obs, tk.target, fly)
        if d < 0.3:
            self.emit(obs, "task_done", tk.id)
        return cmd


def fake_cfg(**over) -> dict:
    """Small fake scenario: 2 rows x 4 trees, 1 scout + 2 harvesters (ground + drone)."""
    cfg = {
        "name": "fake_small", "seed": 7,
        "sim": {"dt": 0.05, "bus": "local"},
        "environment": {"type": "_fake_orchard", "rows": 2, "trees_per_row": 4, "fruits_per_tree": 10},
        "fleet": [
            {"name": "scout", "robot": "_fake_scout", "count": 1, "brain": "b"},
            {"name": "ground", "robot": "_fake_ground", "count": 1, "brain": "b"},
            {"name": "drone", "robot": "_fake_drone", "count": 1, "brain": "b"},
        ],
        "brains": {"b": {"type": "_fake_brain", "control_hz": 10}},
        "coordination": {"type": "market", "allocator": "hungarian", "replan_period": 2.0,
                         "update_hz": 2.0, "task_timeout": 60.0, "unload_frac": 0.5,
                         "comm": {"range": 100.0, "latency": 0.05, "drop_prob": 0.0}},
        "belief": {"gate_dist": 0.08, "min_obs": 2, "miss_model": False},
        "recording": {"enabled": False},
        "plugins": ["runtime_fakes"],
    }
    from agsim.core.config import deep_merge
    return deep_merge(cfg, over)
