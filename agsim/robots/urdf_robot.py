"""Common URDF-driven robot implementation. OWNER: robots team.

``URDFRobot`` loads ``agsim/robots/urdf/<type>.urdf`` and provides everything
except the base dynamics (``_reset_base`` / ``_step_base`` implemented by
``drone.Multirotor`` and ``ground.SkidSteer`` / ``ground.Ackermann``):

* ``spec`` (``RobotSpec``) from URDF + ``<agsim>`` params; ``cfg['params']``
  overrides any ``<param>`` (e.g. ``{'drag_cda': 0}``).
* arms (``SerialArm``) tracking ``Command.ee_target`` (world) or
  ``Command.joint_target`` for arm ``Command.arm``; other arms hold.
  ``state.joint_pos`` / ``joint_vel`` = concatenation of every arm's joints
  in arm order (``self.arm_slices[i]`` selects arm i). ``state.ee_pos`` = tip
  of the commanded arm (world).
* tool / pick handling -> ``env.interact(PickRequest)`` (see ``_step_tool``).
* battery & energy, collision flag (static rigid obstacles + other robots),
  ``visuals()``, ``link_transforms()``, ``sensor_pose(frame)``.

Tool protocol (per physics tick, driven by the *current* Command):
  tool None/'open', target_fruit>=0, nothing held -> phase 'approach'
  (target_fruit < 0 = identity unknown to the brain: 'close' acts on the nearest on-tree
   fruit within r_fruit + grasp_margin of the tcp, 'pull' on the held fruit, approach on the
   nearest fruit within 0.3 m of ee_target.)
  tool 'close', target>=0, open    -> 'approach' until |ee - fruit| <= r_fruit + grasp_margin,
                                      then 'grasp'; ok -> tool_state 'closed', held_fruit=target
  tool 'pull',  closed on target   -> 'detach' (pull_dir default = away from stem anchor,
                                      pull_force default = arm param); 'detached' -> 'holding'
                                      'slipped' -> 'open', held=-1
  tool 'release'/'open' while holding/closed -> 'release' with at_bin:
        ground robots: onboard bin via tube/conveyor -> at_bin = payload < capacity;
                       'binned' -> payload += 1
        drones:        hold one fruit (payload_capacity 0, no storage); at_bin = tcp OR
                       drone body inside the xy footprint (+ bin_margin 0.3 m) of an
                       ``env.bins()`` bin (bin 'pos' = top centre, 'size' default 1.2x1.2x0.75 m),
                       between the bin floor and 3 m above its top
  tool 'release', target<0, payload>0, nothing held, base within ``unload_radius``
        of an env bin or a transport_cart -> unload (``env.unload(robot_id, bin_id, n)``
        if the env implements it, plus an 'unload' event); payload -> 0.
The last PickOutcome is kept in ``self.last_outcome`` and its status in
``state.last_tool_status``.
"""
from __future__ import annotations

import math

import numpy as np

from agsim.core.types import FruitState, Pose
from agsim.robots.base import Robot, RobotSpec, RobotState
from agsim.robots.collision import fleet_of, obstacles_of, robot_penetration
from agsim.robots.manipulator import SerialArm
from agsim.robots.urdf_model import load_urdf, make_tf, matrix_to_rpy

G = 9.81
DEFAULT_BIN_SIZE = (1.2, 1.2, 0.75)


def pose_matrix(p: Pose) -> np.ndarray:
    return make_tf((p.x, p.y, p.z), (p.roll, p.pitch, p.yaw))


class URDFRobot(Robot):
    TYPE = ""            # URDF / registry name, set by subclasses

    def __init__(self, cfg: dict | None, robot_id: str, index: int):
        cfg = dict(cfg or {})
        super().__init__(cfg, robot_id, index)
        type_name = cfg.get("urdf") or self.TYPE or cfg.get("type")
        self.model = load_urdf(type_name)
        ag = self.model.agsim
        self.params = dict(ag["params"])
        self.params.update(cfg.get("params") or {})
        P = self.params
        # ---------------------------------------------------------- arms
        self.arms: list[SerialArm] = []
        self.arm_params: list[dict] = []
        self.arm_slices: list[slice] = []
        k = 0
        for a in ag["arms"]:
            home = a.get("home", 0.0)
            home = list(home) if isinstance(home, tuple) else [home]
            arm = SerialArm(self.model, a["base"], a["tip"], a.get("name", f"arm{len(self.arms)}"), home,
                            {**P, **a})
            self.arms.append(arm)
            self.arm_params.append(a)
            self.arm_slices.append(slice(k, k + arm.n_joints))
            k += arm.n_joints
        self.n_arm_joints = k
        # ---------------------------------------------------------- spec
        mass, com, inertia = self.model.mass_properties()
        self.mass0, self.inertia0 = mass, inertia
        sensor_frames = {}
        T0 = self.model.fk(self._default_q())
        for ln in self.model.link_order:
            if ln.endswith(("camera_link", "_optical_frame")) or ln in ("imu_link", "gnss_link", "lidar_link") \
                    or ln.endswith("_tcp"):
                T = T0[ln]
                sensor_frames[ln] = (tuple(float(v) for v in T[:3, 3]), matrix_to_rpy(T[:3, :3]))
        bin_el = ag.get("bin")
        if bin_el:
            Tb = T0[bin_el["link"]]
            bsz = bin_el.get("size", (0.4, 0.4, 0.3))
            P.setdefault("bin_offset", (float(Tb[0, 3]), float(Tb[1, 3]), float(Tb[2, 3] + bsz[2])))
            P.setdefault("bin_transfer", bin_el.get("transfer", "tube"))
        if self.arms:
            mounts = []
            for a in self.arms:          # shoulder = first joint frame (xyz, rpy) in base_link
                Tm = a.T_mount @ a.origins[0]
                mounts.append(tuple(float(v) for v in a.shoulder_local) + tuple(matrix_to_rpy(Tm[:3, :3])))
            P.setdefault("arm_mounts", mounts)
            P.setdefault("arm_mount", P["arm_mounts"][0])
            P.setdefault("arm_reaches", [float(a.reach) for a in self.arms])
            P.setdefault("arm_names", [a.name for a in self.arms])
            P.setdefault("max_pick_z", float(max(a.shoulder_local[2] + 0.9 * a.reach for a in self.arms))
                         if ag["kind"] != "drone" else 6.0)
        P.setdefault("steering", {"drone": "multirotor"}.get(ag["kind"], P.get("drive", "skid")))
        if P.get("drive") == "ackermann":
            P.setdefault("min_turn_radius", float(P["wheelbase"]) / math.tan(float(P["max_steer"])))
        P["sensors"] = list(ag["sensors"])
        P["sources"] = list(ag["sources"])
        caps = set(ag["capabilities"]) | set(cfg.get("capabilities", ()))
        cap = int(cfg.get("payload_capacity", P.get("payload_capacity", 0)))
        self.spec = RobotSpec(
            name=self.model.name, kind=ag["kind"], urdf_path=self.model.path, mass=float(mass),
            footprint=(float(P.get("footprint_length", 1.0)), float(P.get("footprint_width", 1.0))),
            max_speed=float(P.get("max_speed", 1.0)), max_yaw_rate=float(P.get("max_yaw_rate", 1.0)),
            capabilities=frozenset(caps), n_arms=len(self.arms),
            arm_reach=float(min((a.reach for a in self.arms), default=0.0)),
            payload_capacity=cap, battery_wh=float(P.get("battery_wh", 100.0)),
            sensor_frames=sensor_frames, params=P)
        # collision shape: drones one vertical cylinder; ground robots a chain of k
        # cylinders along body x covering the rectangular footprint (L x W).
        if ag["kind"] == "drone":
            self.col_offsets = np.zeros(1)
            self.collision_radius = float(P.get("collision_radius", self.footprint_radius()))
        else:
            L, W = self.spec.footprint
            k = max(1, int(math.ceil(2.5 * L / W)))
            self.col_offsets = -L / 2 + L / (2 * k) + np.arange(k) * (L / k)
            self.collision_radius = float(math.hypot(W / 2, L / (2 * k)))
        self.body_height = float(P.get("body_height", 1.0))
        self._visuals = None
        self._tf_cache = None
        self._tick = 0
        self.last_outcome = None
        self.wheel_speeds = np.zeros(2)       # left/right rim speeds (m/s) before slip (encoders)
        self.gimbal_cmd = (float((ag.get("gimbal") or {}).get("default_pitch", 0.0)),
                           float((ag.get("gimbal") or {}).get("default_yaw", 0.0)))
        self.reset(Pose(*cfg.get("pose", (0, 0, 0, 0, 0, 0))))

    # ------------------------------------------------------------------ setup
    def _default_q(self) -> dict:
        q = {}
        for arm in self.arms:
            q.update(dict(zip(arm.joint_names, arm.home)))
        return q

    def reset(self, pose: Pose) -> None:
        self.state = RobotState(pose=pose.copy(), payload_capacity=self.spec.payload_capacity)
        self.state.joint_pos = np.concatenate([a.home for a in self.arms]) if self.arms else np.zeros(0)
        self.state.joint_vel = np.zeros_like(self.state.joint_pos)
        self.command = type(self.command)()
        self.payload_mass = 0.0
        self.last_outcome = None
        self._held_mass = 0.0
        self._env_ref = None
        self._collided_with = ""
        self._power_w = 0.0
        self._dt = 0.01
        self._ee_cache = [None] * len(self.arms)
        self._stored_j = 3600.0 * self.spec.battery_wh
        self._Rbase = None
        self._reset_base(pose)
        self._Rbase = None
        self._update_ee()
        self._ee_prev = self.state.ee_pos.copy()
        self._tf_cache = None

    def _reset_base(self, pose: Pose) -> None:
        raise NotImplementedError

    def _step_base(self, dt: float, env) -> float:
        """Integrate base dynamics; return base electrical power (W)."""
        raise NotImplementedError

    # ------------------------------------------------------------------ step
    def step(self, dt: float, env) -> None:
        if self._env_ref is not env:
            fl = fleet_of(env)
            if not any(r is self for r in fl):
                fl.append(self)
            self._env_ref = env
        self._tick += 1
        self._tf_cache = None
        p_base = self._step_base(dt, env)
        p_arm = self._step_arms(dt)
        self._update_ee()
        self._step_tool(dt, env)
        self._ee_prev = self.state.ee_pos.copy()
        self._power_w = p_base + p_arm + float(self.params.get("idle_power_w", 0.0))
        st = self.state
        st.energy_used_j += self._power_w * dt
        cap = 3600.0 * self.spec.battery_wh
        if self.params.get("tethered", 0):
            return
        p_chg = self._charge_power(env)
        if p_chg > 0 and not st.charging:
            env.events.append({"t": float(getattr(env, "t", 0.0)), "type": "charging_started",
                               "fruit_id": -1, "robot_id": self.id})
        st.charging = p_chg > 0
        self._stored_j = min(cap, self._stored_j - self._power_w * dt + p_chg * dt)
        if self._stored_j < 0.0:
            self._stored_j = 0.0
        st.battery = self._stored_j / cap

    def _charge_power(self, env) -> float:
        """Charging power (W) into the battery: robot stationary (|v| < 0.05 m/s,
        |wz| < 0.05 rad/s; drones landed) with base_link within max(station
        'radius', charge_radius) horizontally of an ``env.charging_stations()``
        station whose 'kinds' (if given) include this robot's kind.
        P = min(station 'power_w' (default 500 W), max_charge_c * battery_wh) * charge_efficiency."""
        st = self.state
        stations = env.charging_stations() if hasattr(env, "charging_stations") else []
        if not stations:
            return 0.0
        tw = st.twist
        if abs(tw.vx) > 0.05 or abs(tw.vy) > 0.05 or abs(tw.wz) > 0.05:
            return 0.0
        if self.kind == "drone" and not getattr(self, "landed", False):
            return 0.0
        x, y = st.pose.x, st.pose.y
        cr = float(self.params.get("charge_radius", 0.6))
        for s in stations:
            kinds = s.get("kinds")
            if kinds and self.kind not in kinds:
                continue
            sp = s["pos"]
            if math.hypot(x - sp[0], y - sp[1]) <= max(cr, float(s.get("radius", 0.0))):
                p = min(float(s.get("power_w", 500.0)),
                        float(self.params.get("max_charge_c", 1.0)) * self.spec.battery_wh)
                return p * float(self.params.get("charge_efficiency", 0.9))
        return 0.0

    # ------------------------------------------------------------------ arms
    def _step_arms(self, dt: float) -> float:
        if not self.arms:
            return 0.0
        st, cmd = self.state, self.command
        i = min(max(int(cmd.arm), 0), len(self.arms) - 1)
        st.joint_vel[:] = 0.0
        if cmd.stop or st.battery <= 0.0:
            return 0.0
        arm, sl = self.arms[i], self.arm_slices[i]
        q = st.joint_pos[sl]
        if cmd.joint_target is not None:
            q_new, qd = arm.track_joints(q, cmd.joint_target, dt)
        elif cmd.ee_target is not None:
            tl = st.pose.inverse_transform_point(np.asarray(cmd.ee_target, float))
            q_new, qd = arm.track(q, tl, dt)
        else:
            return 0.0
        st.joint_pos[sl] = q_new
        st.joint_vel[sl] = qd
        frac = float(np.max(np.abs(qd) / arm.joint_vmax)) if arm.n_joints else 0.0
        return float(self.arm_params[i].get("power_w", 100.0)) * (0.2 + 0.8 * min(frac, 1.0))

    def _update_ee(self) -> None:
        if not self.arms:
            self.state.ee_pos = self.state.pose.position
            return
        i = min(max(int(self.command.arm), 0), len(self.arms) - 1)
        self.state.ee_pos = self.ee_world(i)

    def ee_local(self, i: int = 0) -> np.ndarray:
        """Tool-centre point of arm i in base_link (cached until the joints move)."""
        q = self.state.joint_pos[self.arm_slices[i]]
        c = self._ee_cache[i]
        if c is None or not np.array_equal(c[0], q):
            c = (q.copy(), self.arms[i].fk_local(q)[:3, 3].copy())
            self._ee_cache[i] = c
        return c[1]

    def ee_world(self, i: int = 0) -> np.ndarray:
        """Tool-centre point of arm i, world frame."""
        p = self.state.pose
        R = self._Rbase if self._Rbase is not None else p.rotation_matrix()
        return R @ self.ee_local(i) + np.array((p.x, p.y, p.z))

    def arm_q(self, i: int = 0) -> np.ndarray:
        return self.state.joint_pos[self.arm_slices[i]]

    # ------------------------------------------------------------------ tool
    def _arm_cfg(self) -> dict:
        i = min(max(int(self.command.arm), 0), max(len(self.arms) - 1, 0))
        return self.arm_params[i] if self.arm_params else {}

    def _interact(self, env, phase, fid, **kw):
        from agsim.world.base import PickRequest
        st = self.state
        a = self._arm_cfg()
        ee = st.ee_pos.copy()
        req = PickRequest(robot_id=self.id, robot_index=self.index, fruit_id=int(fid), phase=phase, ee_pos=ee,
                          ee_vel=(ee - self._ee_prev) / max(self._dt, 1e-6),
                          tool=str(a.get("tool", "gripper")), grip_force=float(a.get("grip_force", 10.0)),
                          approach_path=np.stack([self._ee_prev, ee]), **kw)
        out = env.interact(req)
        self.last_outcome = out
        st.last_tool_status = getattr(out, "status", "")
        st.last_pick = {"t": float(getattr(env, "t", 0.0)), "phase": phase, "fruit_id": int(fid),
                        "ok": bool(getattr(out, "ok", False)), "status": st.last_tool_status,
                        "applied_force": float(getattr(out, "applied_force", 0.0)),
                        "bruise_added": float(getattr(out, "bruise_added", 0.0)),
                        "blocked_by": int(getattr(out, "blocked_by", -1)),
                        "knocked_off": list(getattr(out, "knocked_off", []) or []),
                        "detail": str(getattr(out, "detail", ""))}
        return out

    def _step_tool(self, dt: float, env) -> None:
        self._dt = dt
        st, cmd = self.state, self.command
        if not self.arms or getattr(env, "fruits", None) is None:
            return
        tool, fid = cmd.tool, int(cmd.target_fruit)
        fr = env.fruits
        if st.held_fruit >= 0:
            self._follow_held(env)
        if tool in ("release", "open"):
            if st.held_fruit >= 0:
                self._release(env)
            elif tool == "release" and fid < 0 and st.payload > 0 and self.kind != "drone":
                self._unload(env)
            st.tool_state = "open"
            return
        if st.held_fruit >= 0 and fid >= 0 and fid != st.held_fruit:
            return                       # busy with another fruit
        if fid < 0 or fid >= fr.n:
            # brain does not know the fruit's identity (no detection matched it):
            # the tool acts physically on whatever fruit is at / near the TCP.
            if tool == "pull" and st.held_fruit >= 0:
                fid = st.held_fruit
            elif tool == "close" and st.tool_state == "open":
                fid = self._fruit_at(env, st.ee_pos, float(self.params.get("grasp_margin", 0.03)))
            elif tool is None and cmd.ee_target is not None and st.tool_state == "open":
                fid = self._fruit_at(env, np.asarray(cmd.ee_target, float), 0.3)
            if fid < 0:
                return
        if tool == "pull":
            if st.tool_state == "closed" and st.held_fruit == fid:
                pd = cmd.pull_dir
                if pd is None:
                    v = fr.pos[fid] - fr.anchor[fid]
                    n = float(np.linalg.norm(v))
                    pd = v / n if n > 1e-9 else np.array([0.0, 0.0, -1.0])
                else:
                    pd = np.asarray(pd, float)
                    pd = pd / max(float(np.linalg.norm(pd)), 1e-9)
                force = float(cmd.pull_force) if cmd.pull_force > 0 else float(self._arm_cfg().get("pull_force", 25.0))
                out = self._interact(env, "detach", fid, pull_dir=pd, pull_force=force,
                                     twist_torque=float(cmd.twist_torque))
                if out.status == "detached" or (out.ok and int(fr.state[fid]) == FruitState.DETACHED_HELD):
                    st.tool_state = "holding"
                    self._held_mass = float(fr.mass[fid])
                elif out.status in ("slipped", "dropped", "missed"):
                    st.tool_state, st.held_fruit = "open", -1
            return
        if st.tool_state != "open":
            return
        if tool == "close":
            d = float(np.linalg.norm(st.ee_pos - fr.pos[fid]))
            margin = float(self.params.get("grasp_margin", 0.03))
            if d <= float(fr.radius[fid]) + margin:
                out = self._interact(env, "grasp", fid)
                if out.ok or out.status == "grasped":
                    st.tool_state, st.held_fruit = "closed", fid
                else:
                    # gripper/suction closed on nothing: one attempt per close, the
                    # brain must 'open' before retrying (no per-tick re-rolls).
                    st.tool_state, st.held_fruit = "closed", -1
            else:
                self._interact(env, "approach", fid)
        elif tool is None and cmd.ee_target is not None:
            self._interact(env, "approach", fid)

    def _fruit_at(self, env, p: np.ndarray, margin: float) -> int:
        """Nearest ON_TREE fruit whose surface is within ``margin`` of point p, else -1."""
        fr = env.fruits
        near = env.fruits_near(p, margin + 0.1) if hasattr(env, "fruits_near") else np.arange(fr.n)
        near = np.asarray(near, int)
        if near.size == 0:
            return -1
        near = near[fr.state[near] == FruitState.ON_TREE]
        if near.size == 0:
            return -1
        d = np.linalg.norm(fr.pos[near] - p, axis=1) - fr.radius[near]
        k = int(np.argmin(d))
        return int(near[k]) if d[k] <= margin else -1

    def _follow_held(self, env) -> None:
        """Detached fruit in the tool moves with the tcp (unless the env does it)."""
        st, fr = self.state, env.fruits
        fid = st.held_fruit
        if st.tool_state != "holding" or int(fr.state[fid]) != FruitState.DETACHED_HELD:
            return
        if hasattr(env, "set_held_pose"):
            env.set_held_pose(fid, st.ee_pos)
        elif int(fr.holder[fid]) in (self.index, -1):
            fr.vel[fid] = (st.ee_pos - fr.pos[fid]) / max(getattr(self, "_dt", 0.01), 1e-6)
            fr.pos[fid] = st.ee_pos

    def _at_bin(self, env) -> bool:
        st = self.state
        if self.kind != "drone" and self.params.get("bin_offset") is not None:
            return st.payload < st.payload_capacity
        for b in env.bins() or []:
            bp = np.asarray(b["pos"], float)
            sx, sy, sz = b.get("size", DEFAULT_BIN_SIZE)
            m = float(self.params.get("bin_margin", 0.3))   # same margin as the orchard env
            for pt in (st.ee_pos, st.pose.position):       # tcp or drone body over the bin
                if abs(pt[0] - bp[0]) <= sx / 2 + m and abs(pt[1] - bp[1]) <= sy / 2 + m \
                        and bp[2] - sz <= pt[2] <= bp[2] + 3.0:
                    return True
        return False

    def _release(self, env) -> None:
        st = self.state
        fid = st.held_fruit
        at_bin = self._at_bin(env) if st.tool_state == "holding" else False
        out = self._interact(env, "release", fid, at_bin=at_bin)
        if st.tool_state == "holding":
            if self.kind != "drone" and (out.status == "binned" or (at_bin and int(env.fruits.state[fid]) in
                                             (FruitState.IN_BIN, FruitState.DAMAGED))):
                st.payload += 1
                self.payload_mass += self._held_mass
        self._held_mass = 0.0
        st.held_fruit, st.tool_state = -1, "open"

    def _unload(self, env) -> None:
        st = self.state
        R = float(self.params.get("unload_radius", 3.0))
        p = st.pose.position
        best, bd = None, R
        for b in env.bins() or []:
            d = float(np.hypot(*(np.asarray(b["pos"], float)[:2] - p[:2])))
            if d <= bd and b.get("count", 0) < b.get("capacity", 10 ** 9):
                best, bd = ("bin", b), d
        for o in fleet_of(env):
            if o is not self and o.spec.name == "transport_cart" and self.spec.name != "transport_cart":
                d = float(np.hypot(*(o.state.pose.position[:2] - p[:2])))
                if d <= bd and o.state.payload < o.state.payload_capacity:
                    best, bd = ("cart", o), d
        if best is None:
            st.last_tool_status = "no_bin_in_range"
            return
        kind, tgt = best
        if kind == "bin":
            n = min(st.payload, int(tgt.get("capacity", 10 ** 9) - tgt.get("count", 0)))
            if hasattr(env, "unload"):
                env.unload(self.id, tgt["id"], n)
            env.events.append({"t": float(getattr(env, "t", 0.0)), "type": "unload", "fruit_id": -1,
                               "robot_id": self.id, "bin_id": tgt["id"], "n": int(n)})
        else:
            n = min(st.payload, tgt.state.payload_capacity - tgt.state.payload)
            tgt.state.payload += n
            tgt.payload_mass += self.payload_mass * n / max(st.payload, 1)
            env.events.append({"t": float(getattr(env, "t", 0.0)), "type": "unload_to_cart", "fruit_id": -1,
                               "robot_id": self.id, "cart_id": tgt.id, "n": int(n)})
        self.payload_mass *= (st.payload - n) / max(st.payload, 1)
        st.payload -= n
        st.last_tool_status = "unloaded"

    # ------------------------------------------------------------------ collision
    def collision_circles(self, x=None, y=None, z=None, yaw=None):
        """List of (cx, cy, z_lo, z_hi, r) world vertical cylinders approximating the body
        at the given (or current) base position / yaw."""
        p = self.state.pose
        x = p.x if x is None else x
        y = p.y if y is None else y
        z = p.z if z is None else z
        yaw = p.yaw if yaw is None else yaw
        if self.kind == "drone":
            h = 0.5 * self.body_height
            zl, zh = z - h, z + h
        else:
            zl, zh = z + 0.05, z + self.body_height
        c, s = math.cos(yaw), math.sin(yaw)
        r = self.collision_radius
        return [(x + c * o, y + s * o, zl, zh, r) for o in self.col_offsets]

    def collision_cylinder(self):
        """(x, y, z_lo, z_hi, radius) single bounding cylinder (coarse)."""
        cs = self.collision_circles()
        x, y = self.state.pose.x, self.state.pose.y
        R = max(math.hypot(c[0] - x, c[1] - y) + c[4] for c in cs)
        return x, y, cs[0][2], cs[0][3], R

    def _penetration(self, env, x, y, z, yaw=None) -> tuple[float, str]:
        obs = obstacles_of(env)
        fleet = fleet_of(env)
        best, what = 0.0, ""
        for cx, cy, zl, zh, r in self.collision_circles(x, y, z, yaw):
            if obs is not None:
                pen, w = obs.penetration(cx, cy, r, zl, zh)
                if pen > best:
                    best, what = pen, w
            p2, w2 = robot_penetration(self, cx, cy, zl, zh, r, fleet)
            if p2 > best:
                best, what = p2, w2
        return best, what

    def _collision_gate(self, env, old_xyz, new_xyz, old_yaw=None, new_yaw=None) -> bool:
        """True if the move old->new must be blocked. Sets state.collided and
        emits a 'collision' event on the rising edge."""
        if self.params.get("collisions", 1) == 0:
            self.state.collided = False
            return False
        if (old_xyz[0] == new_xyz[0] and old_xyz[1] == new_xyz[1] and old_xyz[2] == new_xyz[2]
                and old_yaw == new_yaw):
            return False      # no motion: penetration can not increase (perf: idle robots)
        pen_new, what = self._penetration(env, *new_xyz, new_yaw)
        if pen_new <= 0.0:
            self.state.collided = False
            return False
        pen_old, _ = self._penetration(env, *old_xyz, old_yaw)
        # moving out of an overlap or sliding along it (penetration not increasing) is
        # allowed; requiring a strict decrease wedged drones against leaders/wires forever
        block = pen_new > pen_old + 1e-9
        if not self.state.collided:
            env.events.append({"t": float(getattr(env, "t", 0.0)), "type": "collision", "fruit_id": -1,
                               "robot_id": self.id, "with": what, "depth": float(pen_new)})
        self.state.collided = True
        self._collided_with = what
        return block

    # ------------------------------------------------------------------ render / TF
    def visuals(self) -> list[dict]:
        if self._visuals is None:
            out = []
            for ln in self.model.link_order:
                for v in self.model.links[ln].visuals:
                    out.append({"link": ln, "type": v.geometry.type, "size": tuple(v.geometry.size),
                                "origin": v.origin.copy(), "color": tuple(v.color), "material": v.material})
            self._visuals = out
        return self._visuals

    def joint_positions(self) -> dict[str, float]:
        """All URDF movable joint positions (arms, rotors, wheels, steering, gimbal)."""
        q = {}
        for arm, sl in zip(self.arms, self.arm_slices):
            q.update(zip(arm.joint_names, self.state.joint_pos[sl].tolist()))
        q.update(self._extra_joint_positions())
        return q

    def _extra_joint_positions(self) -> dict:
        return {}

    def link_transforms(self) -> dict[str, np.ndarray]:
        if self._tf_cache is None:
            self._tf_cache = self.model.fk(self.joint_positions(), pose_matrix(self.state.pose))
        return self._tf_cache

    def sensor_pose(self, frame: str) -> Pose:
        """True world pose of any URDF frame (includes gimbal / arm motion)."""
        T = self.link_transforms()[frame]
        return Pose(*T[:3, 3], *matrix_to_rpy(T[:3, :3]))

    @property
    def power_w(self) -> float:
        """Total electrical power drawn in the last step (W)."""
        return self._power_w
