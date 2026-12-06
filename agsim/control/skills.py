"""Skill library. OWNER: control-classical.

``SKILLS: dict[name, SkillClass]`` implements the catalog of ARCHITECTURE.md
exactly (names and parameter names).  Skills are closed-loop behaviours that
map an :class:`~agsim.control.base.Observation` to a
:class:`~agsim.robots.base.Command`; they never touch ``env``.

Using a skill (FSM / BT / LLM / VLA brains)::

    from agsim.control.skills import SKILLS, make_skill, tool_specs
    sk = make_skill("goto", {"x": 3.0, "y": 1.5}, spec=obs.spec, ctx={"home": home_pose})
    sk.start(obs)                     # optional, tick() starts lazily
    cmd = sk.tick(obs)                # every control step
    if sk.status != SkillStatus.RUNNING: print(sk.result)
    cmd = sk.halt(obs)                # when pre-empted: safe hold command

    tool_specs(spec)  -> [{'name','description','input_schema'}]  (Anthropic tool format)

Every result dict contains ``reason`` ('ok' on success) plus the
skill-specific keys of the catalog table:

=============  =====================================================  =============================
skill          result keys                                            failure reasons
=============  =====================================================  =============================
goto           reached, dist, phase                                   blocked, timeout, no_path
scan_tree      n_detections, new_fruit, viewpoints, skipped           invalid, + goto reasons
pick_fruit     picked, belief_id, fruit_id, attempts, approach,       missing, unreachable, blocked,
               pull_mode                                              missed, slipped, knocked_off,
                                                                      detach_failed, payload_full,
                                                                      timeout
pick_visible   picked, failed, details [(belief_id, reason)]          (never fails unless goto fails)
unload         unloaded, bin_id                                       no_bin, timeout, + goto reasons
recharge       soc, station_id                                        no_station, not_charging,
                                                                      timeout, + goto reasons
hover_or_wait  waited                                                 -
return_home    reached, home                                          no_home, + goto reasons
=============  =====================================================  =============================

``ctx`` (optional dict) carries non-LLM tuning and brain-provided facts, e.g.
``home`` (Pose or xyz), ``tracker`` ('pure_pursuit'|'stanley'|'mppi'),
``ee_controller`` ('servo'|'mppi'); see ``DEFAULT_CTX``.
"""
from __future__ import annotations

import math

import numpy as np

from agsim.control.base import Observation, Skill, SkillStatus
from agsim.control.nav import (
    TRANSIT_PHASES, PathTracker, TrackerParams, drone_safe_altitude, drone_velocity,
    lidar_obstacle_ahead, map_view, plan_drone_route, plan_ground_path, unit, wrap, _get,
)
from agsim.control.planning import (
    PULL_SEQUENCE, FruitTracker, approach_candidates, body_to_world, ground_standoff,
    pull_direction, stem_axis_estimate,
)
from agsim.core.types import Pose, Twist
from agsim.robots.base import Command

ALL_KINDS = ("drone", "tank", "small_4w", "large_4w")

DEFAULT_CTX = {
    "home": None,                 # Pose | (3,) ; return_home target (brains fill it at reset)
    "tracker": "pure_pursuit",    # ground goto tracker: pure_pursuit | stanley | mppi
    "ee_controller": "servo",     # pick_fruit ee motion: servo | mppi
    "goal_tol": 0.2,              # m ground goal tolerance (Ackermann: max(goal_tol, 0.4))
    "drone_goal_tol": 0.1,        # m
    "yaw_tol": 0.08,              # rad
    "headland_offset": 2.5,       # m beyond lane ends for headland corridor
    "blocked_timeout": 8.0,       # s continuously obstructed -> goto fails 'blocked'
    "drone_safe_margin": 1.0,     # m above highest canopy for transit
    "drone_canopy_inflate": 0.6,  # m added to canopy radius for the no-fly-low zone
    "drone_work_alt": 2.0,        # m default z for drone goto without z
    "drone_speed": 2.0,           # m/s default
    "ground_speed": 0.8,          # m/s default
    "scan_standoff": 0.9,         # m from canopy edge
    "scan_levels": 3,             # drone heights per side
    "scan_along": 0.45,           # m along-row offsets (-a, 0, +a)
    "scan_dwell": 0.8,            # s per viewpoint
    "pregrasp_dist": 0.12,        # m
    "approach_speed": 0.10,       # m/s final approach
    "grasp_tol": 0.03,            # m ee-to-fruit-centre distance to close
    "grasp_max_speed": 0.12,      # m/s ee speed above which we wait before closing
    "max_attempts": 3,
    "pull_f0": 5.0, "pull_rate": 15.0, "pull_fmax": 40.0,   # N, N/s, N
    "detach_disp": 0.06,          # m ee displacement while holding => detached
    "block_force": 15.0,          # N F/T magnitude during approach => blocked
    "stall_time": 1.5,            # s without ee progress => blocked
    "missing_frames": 6,          # camera frames that should contain the fruit w/o a match
    "stall_timeout": 8.0,         # s without 5 cm progress toward a ground goto goal
    "stall_accept_dist": 0.4,     # m: a stalled goto this close counts as arrived (reached=False)
    "missing_time": 2.0,          # s without any sighting before a fruit is declared missing
    "latency": 0.08,              # s detection->command latency compensation
    "recharge_soc": 0.95,
    "recharge_timeout": 3600.0,
    "unload_timeout": 15.0,
    "bin_drop_height": 0.8,       # m above bin for drones
    "drone_arm_ext": 0.25,        # m drone body stands back; the arm extends this much to the fruit
}


class SkillParamError(ValueError):
    """Parameters do not satisfy the skill's params_schema."""


class SkillUnavailable(ValueError):
    """The robot cannot run this skill (kind / capability)."""


# ------------------------------------------------------------------ schema validation
_JSON_TYPES = {"number": (int, float), "integer": (int,), "string": (str,), "boolean": (bool,)}


def validate_params(schema: dict, params: dict | None) -> dict:
    """Strict validation of the subset of JSON schema used by skill
    schemas (type object, properties of type number/integer/string/boolean,
    enum, minimum/maximum/exclusiveMinimum, required, additionalProperties
    false).  Integral floats are accepted for integers (LLM JSON).  Returns a
    cleaned copy; raises :class:`SkillParamError`."""
    params = dict(params or {})
    props = schema.get("properties", {})
    errs = []
    for k in schema.get("required", []):
        if k not in params or params[k] is None:
            errs.append(f"missing required parameter '{k}'")
    if schema.get("additionalProperties", True) is False:
        for k in params:
            if k not in props:
                errs.append(f"unknown parameter '{k}' (allowed: {sorted(props)})")
    out = {}
    for k, v in params.items():
        if k not in props:
            continue
        if v is None and k not in schema.get("required", []):
            continue
        p = props[k]
        t = p.get("type")
        if t:
            if isinstance(v, bool) and t != "boolean":
                errs.append(f"'{k}' must be {t}, got bool")
                continue
            if t == "integer" and isinstance(v, float) and float(v).is_integer():
                v = int(v)
            if not isinstance(v, _JSON_TYPES[t]):
                errs.append(f"'{k}' must be {t}, got {type(v).__name__}")
                continue
            if t == "number":
                v = float(v)
                if not math.isfinite(v):
                    errs.append(f"'{k}' must be finite")
                    continue
        if "enum" in p and v not in p["enum"]:
            errs.append(f"'{k}' must be one of {p['enum']}")
        if "minimum" in p and v < p["minimum"]:
            errs.append(f"'{k}' must be >= {p['minimum']}")
        if "maximum" in p and v > p["maximum"]:
            errs.append(f"'{k}' must be <= {p['maximum']}")
        if "exclusiveMinimum" in p and v <= p["exclusiveMinimum"]:
            errs.append(f"'{k}' must be > {p['exclusiveMinimum']}")
        out[k] = v
    if errs:
        raise SkillParamError("; ".join(errs))
    return out


def _schema(props: dict, required: list) -> dict:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


# ------------------------------------------------------------------ observation helpers
def _msgs(obs: Observation, new_only: bool = True):
    src = obs.new_msgs if new_only else obs.sensors
    for v in (src or {}).values():
        if isinstance(v, (list, tuple)):
            yield from v
        elif v is not None:
            yield v


def _of_type(obs, cls, new_only=True):
    return [m for m in _msgs(obs, new_only) if isinstance(m, cls)]


def is_drone(spec) -> bool:
    return spec is not None and (spec.kind == "drone" or "fly" in (spec.capabilities or ()))


def min_turn_radius(spec) -> float:
    """>0 for Ackermann robots: spec.params['min_turn_radius'] or
    wheelbase / tan(max_steer); default 3.0 m for kind large_4w."""
    if spec is None:
        return 0.0
    prm = spec.params or {}
    ack = spec.kind == "large_4w" or str(prm.get("steering", "")).lower() == "ackermann"
    if not ack:
        return 0.0
    if "min_turn_radius" in prm:
        return float(prm["min_turn_radius"])
    if "wheelbase" in prm and "max_steer" in prm:
        return float(prm["wheelbase"]) / max(math.tan(float(prm["max_steer"])), 1e-3)
    return 3.0


def _half_width(spec) -> float:
    try:
        return 0.5 * float(spec.footprint[1])
    except Exception:
        return 0.4


def _front(spec) -> float:
    try:
        return 0.5 * float(spec.footprint[0])
    except Exception:
        return 0.5


def camera_yaw_offset(spec) -> float:
    """Yaw of the main (detector) camera frame relative to base_link, 0 if unknown.

    Same frame choice as the sensors factory: exact ``camera_link`` first, then
    the first non-optical, non-wrist frame containing 'cam'. (Optical frames
    have a -pi/2 yaw by REP-103 convention and wrist cameras move with the arm,
    so neither says where the base camera looks.)"""
    sf = (getattr(spec, "sensor_frames", None) or {})
    keys = ["camera_link"] if "camera_link" in sf else \
        [k for k in sorted(sf) if "cam" in k.lower() and "optical" not in k.lower() and "wrist" not in k.lower()]
    for k in keys:
        try:
            return float(sf[k][1][2])
        except Exception:
            return 0.0
    return 0.0


def has_side_cameras(spec) -> bool:
    """Armed ground robots carry side-looking pick detectors (sensors factory
    default ``detector_left/right``) that see the canopy on both sides of the lane."""
    return spec is not None and not is_drone(spec) and int(getattr(spec, "n_arms", 0) or 0) > 0


def has_camera(spec) -> bool:
    if spec is None:
        return True
    caps = spec.capabilities or ()
    sf = spec.sensor_frames or {}
    return "scout" in caps or "harvest" in caps or any("cam" in k.lower() for k in sf)


def _xyz(p) -> np.ndarray:
    if isinstance(p, Pose):
        return p.position
    a = np.asarray(p, float).ravel()
    return np.concatenate([a, np.zeros(max(0, 3 - a.size))])[:3]


def _yaw_rate(err: float, wmax: float, k: float = 1.5) -> float:
    return float(np.clip(k * err, -wmax, wmax))


def _ft_force(obs) -> float | None:
    from agsim.sensors.msgs import ForceTorqueMsg
    ms = _of_type(obs, ForceTorqueMsg, new_only=False)
    if not ms:
        return None
    return float(max(np.linalg.norm(np.asarray(m.force, float)) for m in ms))


def _tool_feedback(obs) -> str | None:
    """Status string of an optional tool feedback message (PickOutcome-like
    object or dict with 'status') published under sensors 'tool' /
    'pick_outcome' (contract request to robots team)."""
    for key in ("tool", "pick_outcome", "tool_feedback"):
        m = (obs.new_msgs or {}).get(key)
        if m is None:
            continue
        st = m.get("status") if isinstance(m, dict) else getattr(m, "status", None)
        if isinstance(st, str):
            return st
    return None


def holding(obs) -> bool:
    return obs.tool_state == "holding" or int(obs.held_fruit) >= 0


# ------------------------------------------------------------------ base class
class BaseSkill(Skill):
    """Common machinery: param validation, lazy start, timeouts, hold command."""

    requires: frozenset = frozenset()     # needed spec.capabilities (any-of semantics handled in supports)

    def __init__(self, ctx: dict | None = None, **params):
        params = validate_params(self.params_schema, params)
        super().__init__(**params)
        self.ctx = dict(DEFAULT_CTX)
        if ctx:
            self.ctx.update({k: v for k, v in ctx.items() if v is not None or k not in self.ctx})
        self._started = False
        self.t0 = 0.0
        self.phase = "init"
        self._hold_pt: np.ndarray | None = None

    @classmethod
    def supports(cls, spec) -> tuple[bool, str]:
        if spec is None:
            return True, ""
        if spec.kind not in cls.kinds:
            return False, f"{cls.name} not available for kind {spec.kind}"
        missing = set(cls.requires) - set(spec.capabilities or ())
        if missing:
            return False, f"{cls.name} needs capabilities {sorted(missing)}"
        return True, ""

    # lifecycle ---------------------------------------------------------
    def start(self, obs: Observation) -> None:
        self._started = True
        self.t0 = float(obs.t)
        self.on_start(obs)

    def on_start(self, obs: Observation) -> None:
        pass

    def tick(self, obs: Observation) -> Command:
        if not self._started:
            self.start(obs)
        if self.status != SkillStatus.RUNNING:
            return self.hold(obs)
        return self.step(obs)

    def step(self, obs: Observation) -> Command:          # pragma: no cover - abstract
        raise NotImplementedError

    def halt(self, obs: Observation) -> Command:
        """Abort (pre-emption). Subclasses stop children. Returns a hold command."""
        if self.status == SkillStatus.RUNNING:
            self.status = SkillStatus.FAILURE
            self.result = {**self.result, "reason": "preempted"}
        return self.hold(obs)

    def succeed(self, **result) -> None:
        self.status = SkillStatus.SUCCESS
        self.result = {"reason": "ok", **result}

    def fail(self, reason: str, **result) -> None:
        self.status = SkillStatus.FAILURE
        self.result = {**result, "reason": reason}

    def elapsed(self, obs) -> float:
        return float(obs.t) - self.t0

    def hold(self, obs: Observation) -> Command:
        """Stand still: zero twist (ground) or position hold (drone)."""
        if is_drone(obs.spec):
            p = obs.pose_est.position
            if self._hold_pt is None:
                self._hold_pt = p.copy()
            v = np.clip(1.0 * (self._hold_pt - p), -0.5, 0.5)
            return Command(twist=Twist(vx=v[0], vy=v[1], vz=v[2]))
        return Command(twist=Twist())

    def describe(self) -> str:
        return f"{self.name}({', '.join(f'{k}={v}' for k, v in self.params.items())})"


# ------------------------------------------------------------------ goto
class GotoSkill(BaseSkill):
    name = "goto"
    description = (
        "Drive or fly to a world-frame position (map frame, metres). Ground robots plan a route on the "
        "orchard lane graph (row lanes + headlands) and track it with pure pursuit, stopping for LiDAR "
        "obstacles; Ackermann platforms respect their minimum turning radius. Drones climb above the "
        "canopy for transit between aisles, then descend outside the canopy to the requested height. "
        "Result: reached (bool), dist (m to goal); fails with reason 'blocked' (obstacle for > 8 s) or "
        "'timeout'.")
    params_schema = _schema({
        "x": {"type": "number", "description": "target x in map frame (m, east)"},
        "y": {"type": "number", "description": "target y in map frame (m, north)"},
        "z": {"type": "number", "minimum": 0.0, "maximum": 30.0,
              "description": "target height above ground (m); drones only, default 2.0 or current"},
        "yaw": {"type": "number", "minimum": -6.3, "maximum": 6.3,
                "description": "final heading (rad, about +z, 0 = east); optional"},
        "speed": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 5.0,
                  "description": "cruise speed (m/s), capped by the robot's max speed"},
    }, ["x", "y"])
    kinds = ALL_KINDS

    def on_start(self, obs):
        spec = obs.spec
        self.mv = map_view(obs.prior_map)
        self.drone = is_drone(spec)
        pos = obs.pose_est.position
        vmax = float(getattr(spec, "max_speed", 1.0) or 1.0)
        default_v = self.ctx["drone_speed"] if self.drone else self.ctx["ground_speed"]
        self.speed = min(float(self.params.get("speed", default_v)), vmax)
        self.wmax = float(getattr(spec, "max_yaw_rate", 1.0) or 1.0)
        self.yaw_goal = self.params.get("yaw")
        self.blocked_since = None
        self.min_obstacle = float("inf")
        if self.drone:
            gz = float(self.params.get("z", max(pos[2], self.ctx["drone_work_alt"])
                                       if pos[2] > 0.3 else self.ctx["drone_work_alt"]))
            self.goal = np.array([self.params["x"], self.params["y"], gz])
            self.safe_alt = drone_safe_altitude(self.mv, self.ctx["drone_safe_margin"])
            r = 0.5 * float(spec.footprint[0]) if spec is not None else 0.3
            self.legs = plan_drone_route(self.mv, pos, self.goal, self.safe_alt,
                                         inflate=self.ctx["drone_canopy_inflate"] + r,
                                         final_tol=self.ctx["drone_goal_tol"])
            self.leg = 0
            self.phase = self.legs[0].phase
            length = float(np.sum(np.linalg.norm(np.diff(np.vstack([pos] + [l.target for l in self.legs]), axis=0),
                                                 axis=1)))
            self.yaw_hold = float(obs.pose_est.yaw) if self.yaw_goal is None else float(self.yaw_goal)
        else:
            self.goal = np.array([self.params["x"], self.params["y"], pos[2]])
            self.R = min_turn_radius(spec)
            ho = self.ctx["headland_offset"]
            if self.R > 0:
                ho = max(ho, self.R + 1.0)
            self.path = plan_ground_path(self.mv, pos[:2], self.goal[:2], _half_width(spec), ho)
            if self.R > 0:
                self.path = self._ackermann_turnaround(obs, self.path, ho)
                if self.path.shape[0] > 2:
                    self.path = self._lane_leadins(self.path)
            tp = TrackerParams(max_speed=self.speed, max_yaw_rate=self.wmax, min_turn_radius=self.R,
                               mode="stanley" if self.ctx["tracker"] == "stanley" else "pure_pursuit")
            if self.ctx["tracker"] == "mppi":
                from agsim.control.brains.mpc import MPPIPathTracker
                self.tracker = MPPIPathTracker(self.path, tp, obstacles=self.mv.ground_obstacles(_half_width(spec)))
            else:
                self.tracker = PathTracker(self.path, tp)
            self.tol = max(self.ctx["goal_tol"], 0.5 if self.R > 0 else 0.0)
            self.phase = "track"
            length = float(np.sum(np.linalg.norm(np.diff(self.path, axis=0), axis=1)))
        self.timeout = 30.0 + 4.0 * length / max(self.speed, 0.05)
        self.path_length = length

    def _ackermann_turnaround(self, obs, path, ho):
        """Ackermann bases cannot turn on the spot: if the route starts behind
        the robot, first drive forward out of the current lane into the
        headland (lane end + ho) and re-plan from there (headland turn)."""
        P = obs.pose_est
        hd = np.array([math.cos(P.yaw), math.sin(P.yaw)])
        if path.shape[0] < 2 or unit(path[1] - path[0]) @ hd > -0.2:
            return path
        mv = self.mv
        li, _proj, _t, d = mv.nearest_lane(path[0])
        if li >= 0 and d < 0.5 * float(mv.lane_w[li]) + 0.5:
            a, b = mv.lane_p0[li], mv.lane_p1[li]
            u = unit(b - a)
            end, u = (b, u) if u @ hd >= 0 else (a, -u)
            hp = end + u * ho
        else:
            hp = path[0] + hd * 2.0 * self.R
        if mv.bounds is not None:
            xmin, xmax, ymin, ymax = mv.bounds
            hp = np.clip(hp, [xmin + 0.5, ymin + 0.5], [xmax - 0.5, ymax - 0.5])
        rest = plan_ground_path(mv, hp, self.goal[:2], _half_width(obs.spec), ho)
        return self._lane_leadins(np.vstack([path[:1], hp[None], rest[1:]]))

    def _lane_leadins(self, path):
        """Ackermann: before entering a lane at one of its ends, insert a lead-in
        point on the lane axis R + 0.5 m outside the lane so the robot is aligned
        with the lane when it passes between the first trees."""
        mv = self.mv
        out = [path[0]]
        for k in range(1, path.shape[0]):
            p = path[k]
            for i in range(mv.lane_p0.shape[0]):
                for end, other in ((mv.lane_p0[i], mv.lane_p1[i]), (mv.lane_p1[i], mv.lane_p0[i])):
                    if np.linalg.norm(p - end) < 1e-3 and k + 1 < path.shape[0]:
                        uo = unit(end - other)                      # outward along the lane axis
                        prev = out[-1]
                        if abs(float(unit(p - prev) @ uo)) < 0.95:  # not already aligned
                            lead = end + uo * (self.R + 0.5)
                            if mv.bounds is not None:
                                xmin, xmax, ymin, ymax = mv.bounds
                                lead = np.clip(lead, [xmin + 0.5, ymin + 0.5], [xmax - 0.5, ymax - 0.5])
                            out.append(lead)
            out.append(p)
        return np.array(out)

    # ---- obstacles
    def _obstacle_dist(self, obs, v_fwd: float) -> float:
        spec = obs.spec
        d = lidar_obstacle_ahead(_msgs(obs, new_only=False), spec, v_fwd, _half_width(spec), _front(spec))
        # peers (comm-shared estimated poses) as circular obstacles
        P = obs.pose_est
        c, s = math.cos(P.yaw), math.sin(P.yaw)
        for pid, info in (obs.peers or {}).items():
            pp = info.get("pose") if isinstance(info, dict) else None
            if pp is None:
                continue
            q = _xyz(pp)
            dx, dy = q[0] - P.x, q[1] - P.y
            bx, by = c * dx + s * dy, -s * dx + c * dy
            if self.drone:
                continue
            if abs(q[2] - P.z) > 1.5:          # drone overhead
                continue
            if bx > 0 and abs(by) < _half_width(spec) + 0.5:
                d = min(d, bx - _front(spec) - 0.5)
        return d

    def step(self, obs):
        if self.elapsed(obs) > self.timeout:
            self.fail("timeout", reached=False, dist=self._dist(obs), phase=self.phase)
            return self.hold(obs)
        return self._step_drone(obs) if self.drone else self._step_ground(obs)

    def _dist(self, obs) -> float:
        p = obs.pose_est.position
        return float(np.linalg.norm((p - self.goal)[: 3 if self.drone else 2]))

    def _step_ground(self, obs):
        P = obs.pose_est
        dgoal = self._dist(obs)
        if self.phase == "track":
            # progress watchdog: some trackers (mpc near the goal of a non-holonomic base)
            # dither forever ~0.3 m short; pick skills then never ended (mpc harvested 0).
            # (armed only near the goal: on long routes the straight-line distance can grow)
            pr = getattr(self, "_gprog", None)
            if dgoal > 1.0:
                self._gprog = None
            elif pr is None or dgoal < pr[0] - 0.05:
                self._gprog = (dgoal, obs.t)
            elif obs.t - pr[1] > self.ctx["stall_timeout"]:
                if dgoal < self.ctx["stall_accept_dist"]:
                    # close enough: callers check reach themselves (pick settle phase)
                    self.succeed(reached=False, dist=dgoal, phase="stalled_near",
                                 yaw_error=abs(wrap(float(self.yaw_goal) - P.yaw)) if self.yaw_goal is not None else 0.0)
                else:
                    self.fail("blocked", reached=False, dist=dgoal, phase=self.phase)
                return Command(twist=Twist())
            v, w, info = self.tracker.step(P.x, P.y, P.yaw, self.speed)
            behind = (math.cos(P.yaw) * (self.goal[0] - P.x) + math.sin(P.yaw) * (self.goal[1] - P.y)) < 0
            done = dgoal < self.tol or (self.R > 0 and behind and info["remaining"] < self.tol
                                        and dgoal < 1.5 * self.tol)
            if done:
                if self.yaw_goal is not None and self.R <= 0:
                    self.phase = "align"
                else:
                    err = wrap(float(self.yaw_goal) - P.yaw) if self.yaw_goal is not None else 0.0
                    self.succeed(reached=True, dist=dgoal, phase="done", yaw_error=abs(err))
                    return Command(twist=Twist())
            else:
                dob = self._obstacle_dist(obs, v)
                self.min_obstacle = min(self.min_obstacle, dob)
                if v > 0 and dob < 0.35 + 1.0 * v:
                    v = 0.0
                    if self.R > 0:
                        w = 0.0
                    if self.blocked_since is None:
                        self.blocked_since = obs.t
                    if obs.t - self.blocked_since > self.ctx["blocked_timeout"]:
                        self.fail("blocked", reached=False, dist=dgoal, phase=self.phase)
                        return Command(twist=Twist())
                else:
                    self.blocked_since = None
                return Command(twist=Twist(vx=v, wz=w))
        # align final yaw (skid steer only)
        err = wrap(float(self.yaw_goal) - P.yaw)
        if abs(err) < self.ctx["yaw_tol"]:
            self.succeed(reached=True, dist=dgoal, phase="done", yaw_error=abs(err))
            return Command(twist=Twist())
        return Command(twist=Twist(wz=_yaw_rate(err, self.wmax)))

    def _step_drone(self, obs):
        P = obs.pose_est
        pos = P.position
        leg = self.legs[self.leg]
        while np.linalg.norm(leg.target - pos) < leg.tol and self.leg < len(self.legs) - 1:
            self.leg += 1
            leg = self.legs[self.leg]
        self.phase = leg.phase
        yaw_t = self.yaw_hold
        # stall detection (rigid branches / trellis block the airframe; the drone can not
        # see its own contact): no 5 cm progress toward the current leg for blocked_timeout
        dleg = float(np.linalg.norm(leg.target - pos))
        best = getattr(self, "_prog", None)
        if best is None or best[0] != self.leg or dleg < best[1] - 0.05:
            self._prog = (self.leg, dleg, obs.t)
        elif dleg > leg.tol and obs.t - best[2] > self.ctx["blocked_timeout"]:
            from agsim.control.nav import DroneLeg, _aisle_point
            ap = None if getattr(self, "_escaped", False) else _aisle_point(self.mv, pos[:2])
            if ap is not None and np.linalg.norm(ap - pos[:2]) > 0.1:
                # wedged against rigid wood: back out horizontally to the aisle centreline first
                self._escaped = True
                self.legs.insert(self.leg, DroneLeg(np.array([ap[0], ap[1], pos[2]]), "egress", 0.15))
                self._prog = None
                return self.hold(obs)
            self.fail("blocked", reached=False, dist=self._dist(obs), phase=self.phase)
            return self.hold(obs)
        if self.leg == len(self.legs) - 1 and np.linalg.norm(leg.target - pos) < leg.tol:
            err = wrap(yaw_t - P.yaw)
            if abs(err) < self.ctx["yaw_tol"] or self.yaw_goal is None:
                self.succeed(reached=True, dist=self._dist(obs), phase="done")
                return self.hold(obs)
            # keep holding position while yawing (zero velocity alone lets wind push
            # the drone out of tolerance -> approach/yaw limit cycle, scans timed out)
            v = np.clip(1.0 * (leg.target - pos), -0.5, 0.5)
            return Command(twist=Twist(vx=v[0], vy=v[1], vz=v[2], wz=_yaw_rate(err, self.wmax)))
        if leg.phase in ("approach", "direct") and np.linalg.norm(leg.target - pos) < 1.5:
            # final metres: lower gain / speed so the (lagging) velocity loop does not overshoot
            v = drone_velocity(pos, leg.target, min(self.speed, 0.6), gain=0.8, phase=leg.phase)
        else:
            v = drone_velocity(pos, leg.target, self.speed, phase=leg.phase)
        # peer avoidance: hold if another robot is close ahead in 3-D
        for info in (obs.peers or {}).values():
            pp = info.get("pose") if isinstance(info, dict) else None
            if pp is None:
                continue
            rel = _xyz(pp) - pos
            if np.linalg.norm(rel) < 1.2 and rel @ v > 0:
                if self.blocked_since is None:
                    self.blocked_since = obs.t
                if obs.t - self.blocked_since > self.ctx["blocked_timeout"]:
                    self.fail("blocked", reached=False, dist=self._dist(obs), phase=self.phase)
                v = np.zeros(3)
                break
        else:
            self.blocked_since = None
        return Command(twist=Twist(vx=v[0], vy=v[1], vz=v[2], wz=_yaw_rate(wrap(yaw_t - P.yaw), self.wmax)))

    @property
    def in_transit(self) -> bool:
        return self.phase in TRANSIT_PHASES


# ------------------------------------------------------------------ scan_tree
class ScanTreeSkill(BaseSkill):
    name = "scan_tree"
    description = (
        "Survey one side of a tree with the camera to detect fruit (adds/updates entries in the shared "
        "fruit belief map). Drones hover at several heights and along-row offsets facing the canopy; ground "
        "robots stop at several points in the adjacent lane. side=+1 is the face toward the row's left normal "
        "(north face for east-west rows), -1 the opposite face. Result: n_detections (raw detections seen), "
        "new_fruit (new belief entries created during the scan).")
    params_schema = _schema({
        "tree_id": {"type": "integer", "minimum": 0, "description": "tree id from the prior map"},
        "side": {"type": "integer", "enum": [1, -1], "description": "+1 or -1 side of the row"},
    }, ["tree_id", "side"])
    kinds = ALL_KINDS

    @classmethod
    def supports(cls, spec):
        ok, why = super().supports(spec)
        if ok and not has_camera(spec):
            return False, "scan_tree needs a camera"
        return ok, why

    def on_start(self, obs):
        from agsim.sensors.msgs import DetectionsMsg  # noqa: F401
        self.mv = mv = map_view(obs.prior_map)
        try:
            k = mv.tree_index(self.params["tree_id"])
        except KeyError:
            self.fail("invalid", n_detections=0, new_fruit=0, detail="unknown tree_id")
            return
        side = self.params["side"]
        lane_pt, n, li = mv.side_point(self.params["tree_id"], side, self.ctx["scan_standoff"])
        c = mv.tree_xy[k]
        u = np.array([n[1], -n[0]]) * (1 if side >= 0 else -1)
        u = mv.row_dir_at(c)
        cam = camera_yaw_offset(obs.spec)
        face = math.atan2(-n[1], -n[0])         # heading that looks at the tree
        a = self.ctx["scan_along"]
        offs = [-a, 0.0, a]
        self.views = []
        if is_drone(obs.spec):
            lat = mv.tree_r[k] + self.ctx["scan_standoff"]
            if li >= 0:
                lat = min(lat, float(np.linalg.norm(lane_pt - c)))
            base = c + n * lat
            zb, h = mv.tree_zbase[k], mv.tree_h[k]
            nl = max(int(self.ctx["scan_levels"]), 1)
            zs = np.linspace(zb + 0.35 * h, zb + 0.95 * h, nl) if nl > 1 else [zb + 0.6 * h]
            for j, z in enumerate(zs):
                for o in (offs if j % 2 == 0 else offs[::-1]):
                    p = base + u * o
                    self.views.append((p[0], p[1], float(max(z, 0.8)), wrap(face - cam)))
        else:
            want = wrap(face - cam)
            yaw_opts = [math.atan2(u[1], u[0]), math.atan2(-u[1], -u[0])]
            if has_side_cameras(obs.spec):
                want = min(yaw_opts, key=lambda y: abs(wrap(y - obs.pose_est.yaw)))   # no spin
            if min_turn_radius(obs.spec) > 0 or abs(wrap(cam)) > math.pi / 4 or has_side_cameras(obs.spec):
                yaw = min(yaw_opts, key=lambda y: abs(wrap(y - want)))
            else:
                yaw = want
            for o in offs:
                p = lane_pt + u * o
                self.views.append((p[0], p[1], None, yaw if min_turn_radius(obs.spec) <= 0 else None))
        self.vi = 0
        self.sub = None
        self.dwell_t = None
        self.n_det = 0
        self.skipped = 0
        self.m0 = int(obs.belief.m) if obs.belief is not None else 0
        self.phase = "move"

    def _count(self, obs):
        from agsim.sensors.msgs import DetectionsMsg
        for m in _of_type(obs, DetectionsMsg):
            self.n_det += len(m.detections)

    def _result(self, obs):
        # new CONFIRMED-like tracks on THIS tree only (the belief is shared: counting all new
        # entries reported every robot's detections and every unconfirmed FP as 'new fruit')
        new = 0
        b = obs.belief
        if b is not None and b.m > self.m0:
            from agsim.coordination.base import BeliefStatus as BS
            st = np.asarray(b.status)[self.m0:]
            tid = np.asarray(b.tree_id)[self.m0:]
            new = int(np.sum((tid == self.params["tree_id"]) & np.isin(st, [BS.CONFIRMED, BS.ASSIGNED, BS.PICKED])))
        return dict(n_detections=self.n_det, new_fruit=new, viewpoints=len(self.views),
                    skipped=self.skipped)

    def step(self, obs):
        self._count(obs)
        if self.vi >= len(self.views):
            self.succeed(**self._result(obs))
            return self.hold(obs)
        if self.phase == "move":
            if self.sub is None:
                x, y, z, yaw = self.views[self.vi]
                p = {"x": float(x), "y": float(y)}
                if z is not None:
                    p["z"] = float(z)
                if yaw is not None:
                    p["yaw"] = float(yaw)
                self.sub = GotoSkill(ctx=self.ctx, **p)
            cmd = self.sub.tick(obs)
            if self.sub.status == SkillStatus.RUNNING:
                return cmd
            if self.sub.status == SkillStatus.FAILURE:
                self.skipped += 1          # unreachable viewpoint (e.g. aisle too narrow up high)
                if self.skipped >= len(self.views):
                    self.fail(self.sub.result.get("reason", "blocked"), **self._result(obs))
                    return self.hold(obs)
                self.vi += 1
                self.sub = None
                return self.hold(obs)
            self.phase = "dwell"
            self.dwell_t = obs.t
            self._hold_pt = None
        if self.phase == "dwell":
            if obs.t - self.dwell_t >= self.ctx["scan_dwell"]:
                self.vi += 1
                self.sub = None
                self.phase = "move"
            return self.hold(obs)
        return self.hold(obs)

    def halt(self, obs):
        if self.sub is not None:
            self.sub.halt(obs)
        return super().halt(obs)


# ------------------------------------------------------------------ pick_fruit
class PickFruitSkill(BaseSkill):
    name = "pick_fruit"
    description = (
        "Harvest one fruit from the shared belief map. Moves the base to a stand-off pose from which the arm "
        "reaches the fruit (drones hover-stabilise), chooses an approach direction that avoids neighbouring "
        "fruit and prefers approaching from outside/below, visually servos the gripper onto the (possibly "
        "swinging) fruit using fresh detections, grasps, detaches by pulling along the estimated stem axis "
        "with a force ramp (then twist, then bend on retries) and stows it (drones without storage carry it "
        "to the nearest bin). Result: picked (bool), reason: ok | missing | unreachable | blocked | missed | "
        "slipped | knocked_off | detach_failed | payload_full | timeout.")
    params_schema = _schema({
        "belief_id": {"type": "integer", "minimum": 0, "description": "index into the fleet fruit belief map"},
    }, ["belief_id"])
    kinds = ALL_KINDS
    requires = frozenset({"harvest"})

    # ---------------------------------------------------------------- setup
    def on_start(self, obs):
        from agsim.coordination.base import BeliefStatus as BS
        self.attempts = 0
        self.app_idx = 0
        self.pull_idx = 0
        self.fruit_id = -1
        self.sub = None
        self.ph_t = obs.t
        self.drone = is_drone(obs.spec)
        self.timeout = 240.0
        b = obs.belief
        bid = int(self.params["belief_id"])
        if b is None or bid >= b.m:
            return self._fail_now("missing", detail="no such belief entry")
        if int(b.status[bid]) in (BS.PICKED, BS.REJECTED):
            return self._fail_now("missing", detail="belief entry already picked/rejected")
        cap = int(obs.payload_capacity)
        if cap > 0 and int(obs.payload) >= cap:
            return self._fail_now("payload_full")
        self.mv = mv = map_view(obs.prior_map)
        fruit = np.asarray(b.est_pos[bid], float).copy()
        cov = np.asarray(b.cov[bid], float) if getattr(b, "cov", None) is not None else np.eye(3) * 1e-4
        self.cov = cov
        self.tracker = FruitTracker(fruit, obs.t, gate=max(0.06, 3.0 * math.sqrt(max(np.trace(cov), 1e-6) / 3)))
        # neighbours
        alive = ~np.isin(np.asarray(b.status), [BS.PICKED, BS.REJECTED])
        d = np.linalg.norm(np.asarray(b.est_pos) - fruit, axis=1)
        nb = np.nonzero(alive & (d < 0.3) & (d > 1e-4))[0]
        neighbors = np.asarray(b.est_pos)[nb]
        # where the robot works from
        tid = int(b.tree_id[bid]) if getattr(b, "tree_id", None) is not None else -1
        if self.drone:
            if tid >= 0 and tid in mv._id2idx:
                outward = unit(fruit[:2] - mv.tree_xy[mv.tree_index(tid)])
            else:
                outward = mv.left_normal_at(fruit[:2])
                pos = obs.pose_est.position
                if outward @ (pos[:2] - fruit[:2]) < 0:
                    outward = -outward
            if np.linalg.norm(outward) < 1e-6:
                outward = unit(obs.pose_est.position[:2] - fruit[:2])
            self.stand = None
        else:
            st, why = ground_standoff(mv, fruit, obs.spec, obs.pose_est.yaw, base_z=float(obs.pose_est.z))
            if st is None:
                return self._fail_now("unreachable", detail="no base pose within arm reach")
            self.stand = st
            outward = unit(st.xy - fruit[:2])
        self.outward = outward
        self.approaches = approach_candidates(fruit, outward, cov, neighbors, allow_below=not self.drone)
        pre = self.ctx["pregrasp_dist"] + 3.0 * math.sqrt(max(float(np.max(np.linalg.eigvalsh(cov))), 0.0))
        self.pre_dist = float(min(pre, 0.25))
        if not self.drone:
            reach = float(obs.spec.arm_reach) * 0.97
            ok = [a for a in self.approaches
                  if np.linalg.norm(fruit + a.direction * self.pre_dist - self.stand.shoulder) <= reach]
            if not ok:
                return self._fail_now("unreachable", detail="no pre-grasp pose within reach")
            self.approaches = ok
        self.fruit0 = fruit
        self.phase = "navigate"
        self.ph_t = obs.t
        self.bin_payload0 = int(obs.payload)

    def _fail_now(self, reason, **kw):
        self.fail(reason, picked=False, belief_id=int(self.params["belief_id"]), fruit_id=-1,
                  attempts=getattr(self, "attempts", 0), **kw)

    @property
    def approach(self) -> np.ndarray:
        return self.approaches[min(self.app_idx, len(self.approaches) - 1)].direction

    def _set_phase(self, obs, ph):
        self.phase = ph
        self.ph_t = obs.t
        self._ee_best = float("inf")
        self._ee_best_t = obs.t

    def _done(self, obs, ok: bool, reason: str = "ok", **kw):
        res = dict(picked=ok, belief_id=int(self.params["belief_id"]), fruit_id=int(self.tracker.fruit_id),
                   attempts=self.attempts, approach=self.approaches[min(self.app_idx, len(self.approaches) - 1)]
                   .terms.get("name", ""), pull_mode=PULL_SEQUENCE[min(self.pull_idx, 2)].name, **kw)
        if ok:
            self.succeed(**res)
        else:
            self.fail(reason, **res)
        return self._cmd(obs, tool="open" if not ok and holding(obs) else None)

    # ---------------------------------------------------------------- commands
    def _cmd(self, obs, ee=None, tool=None, **kw) -> Command:
        """Manipulation command. Ground: base still + ee_target. Drone: body
        velocity servo so the measured ee goes to ``ee`` (no arm IK needed)."""
        if ee is None:
            c = self.hold(obs)
        elif self.drone and obs.spec.n_arms > 0 and getattr(self, "body_hold", None) is not None:
            c = self._drone_arm_cmd(obs, np.asarray(ee, float))
        elif self.drone:
            e = np.asarray(ee, float) - np.asarray(obs.ee_pos, float)
            if not np.any(obs.ee_pos):
                e = np.asarray(ee, float) - obs.pose_est.position
            # PI on the ee position: steady wind (2-4 m/s here) leaves the drone's velocity
            # loop a constant offset, so P alone parked the tcp ~5 cm off -> pregrasp stalled.
            ph_key = (getattr(self, "phase", ""), getattr(self, "app_idx", 0))
            if getattr(self, "_ei_key", None) != ph_key or np.linalg.norm(e) > 0.3:
                self._ei, self._ei_key, self._ei_t = np.zeros(3), ph_key, obs.t
            dti = float(np.clip(obs.t - self._ei_t, 0.0, 0.1))
            self._ei_t = obs.t
            self._ei = np.clip(self._ei + e * dti, -0.1, 0.1)
            v = 1.5 * e + 1.0 * self._ei
            n = np.linalg.norm(v)
            close = getattr(self, "phase", "") in ("servo", "grasp")
            vmax = 0.15 if close else 0.35      # suction needs < ~0.15 m/s relative speed
            if n > vmax:
                v *= vmax / n
            yaw_t = math.atan2(-self.approach[1], -self.approach[0])
            yerr = wrap(yaw_t - obs.pose_est.yaw)
            # the tcp sits ~0.7 m ahead of the body: yawing near the fruit swings it sideways
            wz = 0.0 if close and abs(yerr) < 0.2 else _yaw_rate(yerr, 0.3 if close else 0.8)
            c = Command(twist=Twist(vx=v[0], vy=v[1], vz=v[2], wz=wz))
        else:
            c = Command(twist=Twist(), ee_target=np.asarray(ee, float).copy(),
                        arm=self.stand.arm if self.stand else 0)
        c.tool = tool
        c.target_fruit = int(self.tracker.fruit_id) if hasattr(self, "tracker") else -1
        for k, v in kw.items():
            setattr(c, k, v)
        return c

    def _update_tracker(self, obs):
        from agsim.sensors.msgs import DetectionsMsg
        should = 0
        for m in _of_type(obs, DetectionsMsg):
            seen = self.tracker.update(m, obs.t)
            if not seen and self._in_view(m):
                should += 1
            if seen:
                self._unseen_should = 0
                self._seen_t = obs.t
        self._unseen_should = getattr(self, "_unseen_should", 0) + should

    def _is_missing(self, obs) -> bool:
        """Fruit declared gone: >= missing_frames in-view frames without a match AND no
        sighting for missing_time s. (Frame count alone = 0.6 s at the 10 Hz wrist camera;
        a 20 %-visible fruit is legitimately missed that long.)"""
        if self._unseen_should < self.ctx["missing_frames"]:
            return False
        t0 = getattr(self, "_seen_t", None)
        if t0 is None:
            t0 = getattr(self, "_t_start_miss", None)
            if t0 is None:
                self._t_start_miss = t0 = obs.t
        return obs.t - t0 >= self.ctx["missing_time"]

    def _in_view(self, m) -> bool:
        cp = np.asarray(getattr(m, "camera_pose", np.zeros(6)), float)
        if cp.shape[0] < 6:
            return False
        from agsim.core.types import rpy_to_matrix
        R = rpy_to_matrix(*cp[3:6])
        rel = self.tracker.predict(float(m.header.stamp)) - cp[:3]
        dist = float(np.linalg.norm(rel))
        if dist < 0.1 or dist > 3.0:
            return False
        d = rel / dist
        # DetectionsMsg.camera_pose is the camera LINK frame (x forward, z up; sensors
        # contract). Testing the link z axis too made fruit straight above the camera
        # count as 'should be visible' -> false 'missing'.
        return bool(d @ R[:, 0] > math.cos(math.radians(30)))

    def _drone_arm_cmd(self, obs, ee_goal: np.ndarray) -> Command:
        """Drone manipulation: PI position hold of the body at ``body_hold`` (shifted
        toward the goal only when the arm would run out of reach) + arm ee_target.
        The arm (resolved-rate IK in the robot) also rejects body wobble."""
        from agsim.control.planning import arm_mounts
        P = obs.pose_est
        pos = P.position
        reach = float(obs.spec.arm_reach) * 0.88
        sh = body_to_world(pos[0], pos[1], P.yaw, pos[2], arm_mounts(obs.spec)[0])
        d = float(np.linalg.norm(ee_goal - sh))
        if d > reach:                       # move the body in just enough
            self.body_hold = self.body_hold + (ee_goal - sh) * min((d - reach) / d, 0.05)
        dti = float(np.clip(obs.t - (getattr(self, "_bi_t", None) or obs.t), 0.0, 0.1))
        # whatever ee error the arm does not remove (joint limits, rigid tool) is
        # handed to the body slowly (0.8 1/s): arm = fast loop, body = slow loop
        ee_err = ee_goal - self._ee(obs)
        self.body_hold = self.body_hold + np.clip(0.8 * dti * ee_err, -0.03, 0.03)
        e = self.body_hold - pos
        if getattr(self, "_bi_t", None) is None or np.linalg.norm(e) > 0.5:
            self._bi, self._bi_t = np.zeros(3), obs.t
        self._bi_t = obs.t
        self._bi = np.clip(self._bi + e * dti, -0.15, 0.15)
        v = 1.2 * e + 0.8 * self._bi
        n = float(np.linalg.norm(v))
        if n > 0.3:
            v *= 0.3 / n
        yaw_t = math.atan2(-self.approach[1], -self.approach[0])
        yerr = wrap(yaw_t - P.yaw)
        wz = 0.0 if abs(yerr) < 0.05 else _yaw_rate(yerr, 0.3)
        return Command(twist=Twist(vx=v[0], vy=v[1], vz=v[2], wz=wz), ee_target=ee_goal.copy(), arm=0)

    def _ee_speed(self, obs, ee) -> float:
        """Low-pass ee speed (m/s) from successive observations (drone wobble, arm motion)."""
        prev = getattr(self, "_ee_last", None)
        self._ee_last = (obs.t, ee.copy())
        if prev is None or obs.t - prev[0] <= 1e-6:
            return getattr(self, "_ee_v", 1.0)
        v = float(np.linalg.norm(ee - prev[1])) / (obs.t - prev[0])
        self._ee_v = 0.5 * getattr(self, "_ee_v", v) + 0.5 * v
        return self._ee_v

    def _target(self, obs) -> np.ndarray:
        return self.tracker.predict(obs.t + self.ctx["latency"])

    def _ee(self, obs) -> np.ndarray:
        e = np.asarray(obs.ee_pos, float)
        return e if np.any(e) else obs.pose_est.position

    def _progress(self, obs, dist) -> bool:
        """True if ee made progress (>1 cm) within stall_time."""
        if dist < self._ee_best - 0.01:
            self._ee_best = dist
            self._ee_best_t = obs.t
        return obs.t - self._ee_best_t < self.ctx["stall_time"]

    def _next_approach(self, obs, why):
        self.app_idx += 1
        if self.app_idx >= len(self.approaches):
            self.app_idx = len(self.approaches) - 1
            return self._done(obs, False, why)
        self._set_phase(obs, "retreat")
        return self._cmd(obs, self._ee(obs), tool="open")

    # ---------------------------------------------------------------- main loop
    def _compensate_pose_jump(self, obs):
        """Keep the fruit tracker in the brain's (estimated) map frame when that frame
        jumps: a GNSS fix change (RTK fixed <-> float) moves pose_est by up to ~0.3 m in
        a second; detections and obs.ee_pos move with it, the low-pass tracker lagged ->
        gate miss / false 'knocked_off'. Jump = pose_est change minus dead reckoning
        (twist_est). Equivalent to servoing in a continuous odom frame (REP-105)."""
        P = obs.pose_est
        prev = getattr(self, "_pe_prev", None)
        self._pe_prev = (obs.t, P.position.copy(), P.rotation_matrix())
        if prev is None or obs.twist_est is None:
            return
        t0, p0, R0 = prev
        dt = obs.t - t0
        if dt <= 0 or dt > 0.5:
            return
        v = np.asarray(obs.twist_est.as_array()[:3], float) if hasattr(obs.twist_est, "as_array") \
            else np.array([obs.twist_est.vx, obs.twist_est.vy, obs.twist_est.vz])
        jump = P.position - (p0 + R0 @ v * dt)
        if float(np.linalg.norm(jump)) > 0.005:
            self.tracker.x = self.tracker.x + jump
            self.fruit0 = self.fruit0 + jump

    def step(self, obs):
        if self.elapsed(obs) > self.timeout:
            return self._done(obs, False, "timeout")
        if getattr(self, "phase", "navigate") != "navigate":
            self._compensate_pose_jump(obs)
        else:
            self._pe_prev = None
        self._update_tracker(obs)
        fb = _tool_feedback(obs)
        ph = self.phase
        T = obs.t - self.ph_t
        fruit = self._target(obs)
        a = self.approach

        # knocked off: tracked fruit dropped well below its first estimate / fast downward
        if ph in ("settle", "pregrasp", "servo") and self.tracker.n_seen > 0:
            if self.tracker.x[2] < self.fruit0[2] - 0.15 or self.tracker.v[2] < -1.0:
                return self._done(obs, False, "knocked_off")

        if ph == "navigate":
            if self.sub is None:
                if self.drone:
                    pre = self.fruit0 + a * self.pre_dist
                    yaw = math.atan2(-a[1], -a[0])
                    off = self._ee_offset_body(obs)
                    # stand back by drone_arm_ext and let the (telescopic) arm reach in:
                    # with the arm at home the tcp is ~1 cm ahead of the rotor disk, so
                    # servoing the whole body put the rotors into the rigid branches.
                    ext = self.ctx["drone_arm_ext"] if obs.spec.n_arms > 0 else 0.0
                    body = pre + a * ext - body_to_world(0, 0, yaw, 0, off)
                    self.body_hold = body.copy()
                    self.sub = GotoSkill(ctx=self.ctx, x=float(body[0]), y=float(body[1]),
                                         z=float(max(body[2], 0.5)), yaw=float(yaw))
                else:
                    p = {"x": float(self.stand.xy[0]), "y": float(self.stand.xy[1])}
                    if min_turn_radius(obs.spec) <= 0:
                        p["yaw"] = float(wrap(self.stand.yaw))
                    self.sub = GotoSkill(ctx=self.ctx, **p)
            cmd = self.sub.tick(obs)
            if self.sub.status == SkillStatus.RUNNING:
                return cmd
            if self.sub.status == SkillStatus.FAILURE:
                why = self.sub.result.get("reason", "")
                near = (self.drone and obs.spec.n_arms > 0 and getattr(self, "body_hold", None) is not None
                        and float(np.linalg.norm(self.body_hold - obs.pose_est.position)) < 0.35)
                if not near:
                    # report WHY navigation failed (Agent B saw many 'unreachable' picks that were
                    # really goto stalls/timeouts with the base still en route); reachability
                    # itself is only judged once the base has settled at its stand-off.
                    return self._done(obs, False, why if why in ("blocked", "timeout") else "unreachable",
                                      detail="navigation " + why)
                # drone stopped short by foliage: hold here, the arm covers the last few dm
                self.body_hold = obs.pose_est.position.copy()
            self.sub = None
            self._set_phase(obs, "settle")
            self._hold_pt = None
            return self.hold(obs)

        if ph == "settle":
            if self._is_missing(obs):
                return self._done(obs, False, "knocked_off" if self.tracker.n_seen > 0 else "missing")
            speed = float(np.linalg.norm(obs.twist_est.as_array()[:3])) if obs.twist_est is not None else 0.0
            if (speed < 0.08 and T > (0.6 if self.drone else 0.3)) or T > 4.0:
                if not self.drone:
                    sh = body_to_world(obs.pose_est.x, obs.pose_est.y, obs.pose_est.yaw, obs.pose_est.z,
                                       _arm_mount(obs.spec, self.stand.arm))
                    if np.linalg.norm(fruit - sh) > float(obs.spec.arm_reach) * 1.02:
                        return self._done(obs, False, "unreachable", detail="out of reach after navigation")
                self._set_phase(obs, "pregrasp")
            return self.hold(obs)

        if ph == "pregrasp":
            if self._is_missing(obs):
                return self._done(obs, False, "knocked_off" if self.tracker.n_seen > 0 else "missing")
            tgt = fruit + a * self.pre_dist
            ee = self._ee(obs)
            dist = float(np.linalg.norm(ee - tgt))
            f = _ft_force(obs)
            if fb == "blocked" or (f is not None and f > self.ctx["block_force"]):
                return self._next_approach(obs, "blocked")
            if dist < 0.03:
                self._set_phase(obs, "servo")
                self.d_along = self.pre_dist
            elif T > 8.0 or (T > 2.0 and not self._progress(obs, dist)):
                return self._next_approach(obs, "unreachable")
            return self._cmd(obs, tgt, tool="open")

        if ph == "servo":
            ee = self._ee(obs)
            dist = float(np.linalg.norm(ee - fruit))
            f = _ft_force(obs)
            if fb in ("blocked",) or (f is not None and f > self.ctx["block_force"]):
                return self._next_approach(obs, "blocked")
            if fb == "out_of_reach":
                return self._next_approach(obs, "unreachable")
            cur_t = fruit + a * self.d_along
            if np.linalg.norm(ee - cur_t) < 0.03:
                dt = float(np.clip(obs.t - getattr(self, "_servo_t", obs.t - 0.05), 0.0, 0.2))
                self.d_along = max(self.d_along - self.ctx["approach_speed"] * dt, -0.005)
            self._servo_t = obs.t
            ee_speed = self._ee_speed(obs, ee)
            if (dist < self.ctx["grasp_tol"] + 0.005 or (self.d_along <= -0.004 and dist < 0.05)) \
                    and ee_speed < self.ctx["grasp_max_speed"]:
                self._set_phase(obs, "grasp")
                self.grasp_pt = ee.copy()
                return self._cmd(obs, fruit, tool="close")
            if T > 1.0 and not self._progress(obs, dist):
                return self._next_approach(obs, "blocked")
            if T > 10.0:
                self.attempts += 1
                if self.attempts >= self.ctx["max_attempts"]:
                    return self._done(obs, False, "missed")
                self._set_phase(obs, "retreat")
            if self.ctx["ee_controller"] == "mppi" and not self.drone:
                from agsim.control.brains.mpc import mppi_ee_step
                # slow down on the final cm: the grasp needs tcp speed < grasp_max_speed
                vm = float(np.clip(2.0 * dist, 0.05, 0.3))
                cur_t = mppi_ee_step(ee, cur_t, getattr(self, "_nb", None), vmax=vm)
            return self._cmd(obs, cur_t, tool="open")

        if ph == "grasp":
            if holding(obs) or fb == "grasped":
                if self.tracker.fruit_id < 0 and int(obs.held_fruit) >= 0:
                    self.tracker.fruit_id = int(obs.held_fruit)   # tool tells what it closed on
                self._set_phase(obs, "detach")
                self.grasp_pt = self._ee(obs).copy()
                self.f_peak = 0.0
                return self._cmd(obs, self.grasp_pt, tool="close")
            if (obs.tool_state == "closed" and T > 0.15) or fb == "missed" or T > 1.5:
                self.attempts += 1
                if self.attempts >= self.ctx["max_attempts"]:
                    return self._done(obs, False, "missed")
                self._set_phase(obs, "retreat")
                return self._cmd(obs, self._ee(obs), tool="open")
            return self._cmd(obs, fruit, tool="close")

        if ph == "detach":
            mode = PULL_SEQUENCE[self.pull_idx]
            if fb == "detached":
                return self._to_stow(obs)
            if not holding(obs) or fb == "slipped":
                self.attempts += 1
                self.pull_idx = min(self.pull_idx + 1, len(PULL_SEQUENCE) - 1)
                if self.attempts >= self.ctx["max_attempts"]:
                    return self._done(obs, False, "slipped")
                self._set_phase(obs, "retreat")
                return self._cmd(obs, self._ee(obs), tool="open")
            ee = self._ee(obs)
            disp = float(np.linalg.norm(ee - self.grasp_pt))
            f = _ft_force(obs)
            F = min(self.ctx["pull_fmax"], self.ctx["pull_f0"] + self.ctx["pull_rate"] * T)
            if f is not None and T > 0.15:
                self.f_peak = max(self.f_peak, f)
            # detached: ee moved away while holding, or wrist force collapsed although we still pull
            if disp > self.ctx["detach_disp"] or (f is not None and self.f_peak > 5.0 and T > 0.3
                                                  and f < 0.3 * min(self.f_peak, F)):
                return self._to_stow(obs)
            axis = stem_axis_estimate(self.tracker.history)
            pdir = pull_direction(axis, a, mode)
            ramp_T = (self.ctx["pull_fmax"] - self.ctx["pull_f0"]) / self.ctx["pull_rate"] + 1.0
            if T > ramp_T:
                if self.pull_idx + 1 < len(PULL_SEQUENCE):
                    self.pull_idx += 1
                    self._set_phase(obs, "detach")
                    self.grasp_pt = ee.copy()
                    self.f_peak = 0.0
                else:
                    return self._done(obs, False, "detach_failed")
            self.pull_dir = pdir
            return self._cmd(obs, self.grasp_pt + pdir * 0.15, tool="pull", pull_dir=pdir, pull_force=F,
                             twist_torque=mode.twist)

        if ph == "retreat":
            tgt = self.tracker.x + self.approach * (self.pre_dist + 0.03)
            if np.linalg.norm(self._ee(obs) - tgt) < 0.03 or T > 2.5:
                self._set_phase(obs, "pregrasp")
            return self._cmd(obs, tgt, tool="open")

        if ph == "stow":
            return self._step_stow(obs, T)
        return self.hold(obs)

    def _ee_offset_body(self, obs) -> np.ndarray:
        e = np.asarray(obs.ee_pos, float)
        P = obs.pose_est
        if not np.any(e):
            return np.array([0.3, 0.0, 0.0])
        off = e - P.position
        c, s = math.cos(P.yaw), math.sin(P.yaw)
        return np.array([c * off[0] + s * off[1], -s * off[0] + c * off[1], off[2]])

    # ---------------------------------------------------------------- stow / carry
    def _to_stow(self, obs):
        self._set_phase(obs, "stow")
        self.stow_mode = "carry" if (self.drone and int(obs.payload_capacity) <= 0) else "onboard"
        self.payload_before = int(obs.payload)
        self.released = False
        return self._cmd(obs, self._ee(obs), tool=None)

    def _step_stow(self, obs, T):
        if self.stow_mode == "onboard":
            if self.drone:
                tgt = self._ee(obs)
            else:
                off = np.asarray((obs.spec.params or {}).get("bin_offset", (-0.25, 0.0, 0.5)), float)
                P = obs.pose_est
                tgt = body_to_world(P.x, P.y, P.yaw, P.z, off)
            near = self.drone or np.linalg.norm(self._ee(obs) - tgt) < 0.05 or T > 4.0
            if near:
                self.released = True
            if self.released and (not holding(obs) or obs.payload > self.payload_before):
                return self._done(obs, True)
            if T > 8.0:
                return self._done(obs, not holding(obs) or obs.payload > self.payload_before,
                                  "slipped" if holding(obs) else "ok")
            return self._cmd(obs, tgt, tool="release" if self.released else None)
        # carry to nearest bin (drones without storage)
        if not holding(obs) and not self.released:
            return self._done(obs, False, "slipped", detail="dropped during carry")
        if self.sub is None and not self.released:
            mv = self.mv
            pos = obs.pose_est.position
            b = mv.nearest(mv.bins, pos)
            if b is None:
                return self._done(obs, True, holding=True, detail="no bin known; still holding fruit")
            bp = _xyz(_get(b, "pos"))
            self.sub = GotoSkill(ctx=self.ctx, x=float(bp[0]), y=float(bp[1]),
                                 z=float(bp[2] + self.ctx["bin_drop_height"]))
        if not self.released:
            cmd = self.sub.tick(obs)
            if self.sub.status == SkillStatus.RUNNING:
                cmd.tool = None
                return cmd
            if self.sub.status == SkillStatus.FAILURE:
                return self._done(obs, True, holding=True, detail="could not reach bin")
            self.released = True
            self.ph_t = obs.t
            return self._cmd(obs, None, tool="release")
        if not holding(obs):
            return self._done(obs, True)
        if obs.t - self.ph_t > 3.0:
            return self._done(obs, True, holding=True, detail="release not confirmed")
        return self._cmd(obs, None, tool="release")

    def halt(self, obs):
        if self.sub is not None:
            self.sub.halt(obs)
        return super().halt(obs)

    @property
    def holding_fruit_phase(self) -> bool:
        return self.phase in ("detach", "stow")


def _arm_mount(spec, k: int) -> np.ndarray:
    from agsim.control.planning import arm_mounts
    m = arm_mounts(spec)
    return m[min(k, len(m) - 1)]


# ------------------------------------------------------------------ pick_visible
class PickVisibleSkill(BaseSkill):
    name = "pick_visible"
    description = (
        "Harvest the fruit currently known on one side of a tree: moves to the side, looks for 1 s to "
        "refresh detections, then repeatedly runs pick_fruit on the lowest/outermost known fruit of that "
        "tree side (belief status confirmed/assigned) until max_fruits were attempted, none are "
        "left, or the payload is full. Result: picked (count), failed (count), details [[belief_id, reason]].")
    params_schema = _schema({
        "tree_id": {"type": "integer", "minimum": 0, "description": "tree id from the prior map"},
        "side": {"type": "integer", "enum": [1, -1], "description": "+1 or -1 side of the row"},
        "max_fruits": {"type": "integer", "minimum": 1, "maximum": 100,
                       "description": "maximum number of pick attempts"},
    }, ["tree_id", "side", "max_fruits"])
    kinds = ALL_KINDS
    requires = frozenset({"harvest"})

    def on_start(self, obs):
        self.mv = mv = map_view(obs.prior_map)
        try:
            k = mv.tree_index(self.params["tree_id"])
        except KeyError:
            self.fail("invalid", picked=0, failed=0, details=[], detail="unknown tree_id")
            return
        self.k = k
        lane_pt, n, li = mv.side_point(self.params["tree_id"], self.params["side"], self.ctx["scan_standoff"])
        self.n_side = n
        c = mv.tree_xy[k]
        if is_drone(obs.spec):
            lat = mv.tree_r[k] + 0.6
            if li >= 0:
                lat = min(lat, float(np.linalg.norm(lane_pt - c)))
            p = c + n * lat
            z = mv.tree_zbase[k] + 0.6 * mv.tree_h[k]
            self.look = {"x": float(p[0]), "y": float(p[1]), "z": float(z),
                         "yaw": float(wrap(math.atan2(-n[1], -n[0]) - camera_yaw_offset(obs.spec)))}
        else:
            self.look = {"x": float(lane_pt[0]), "y": float(lane_pt[1])}
        self.sub = None
        self.phase = "goto"
        self.tried: set = set()
        self.picked = 0
        self.failed = 0
        self.details: list = []
        self.fruit_results: list = []          # finished pick_fruit results not yet reported

    def _candidates(self, obs):
        from agsim.coordination.base import BeliefStatus as BS
        b = obs.belief
        if b is None or b.m == 0:
            return []
        tid = self.params["tree_id"]
        c = self.mv.tree_xy[self.k]
        st = np.asarray(b.status)
        # confirmed tracks only: single-sighting CANDIDATE tracks are mostly detector false
        # positives on foliage (precision ~0.2) and each costs a full approach to reject.
        ok = (np.asarray(b.tree_id) == tid) & np.isin(st, [BS.CONFIRMED, BS.ASSIGNED])
        idx = [int(i) for i in np.nonzero(ok)[0] if int(i) not in self.tried]
        idx = [i for i in idx if (np.asarray(b.est_pos[i][:2]) - c) @ self.n_side > -0.05]
        # lowest first, then outermost
        idx.sort(key=lambda i: (round(float(b.est_pos[i][2]) / 0.15), -float((b.est_pos[i][:2] - c) @ self.n_side)))
        return idx

    def _res(self):
        return dict(picked=self.picked, failed=self.failed, details=self.details)

    def step(self, obs):
        if self.phase == "goto":
            if self.sub is None:
                self.sub = GotoSkill(ctx=self.ctx, **self.look)
            cmd = self.sub.tick(obs)
            if self.sub.status == SkillStatus.RUNNING:
                return cmd
            if self.sub.status == SkillStatus.FAILURE:
                self.fail(self.sub.result.get("reason", "blocked"), **self._res())
                return self.hold(obs)
            self.sub = None
            self.phase = "look"
            self.ph_t = obs.t
            return self.hold(obs)
        if self.phase == "look":
            if obs.t - self.ph_t > 1.0:
                self.phase = "pick"
            return self.hold(obs)
        # pick loop
        if self.sub is None:
            cap = int(obs.payload_capacity)
            if cap > 0 and int(obs.payload) >= cap:
                self.succeed(**self._res(), stopped="payload_full")
                return self.hold(obs)
            if len(self.tried) >= self.params["max_fruits"]:
                self.succeed(**self._res())
                return self.hold(obs)
            cands = self._candidates(obs)
            if not cands:
                self.succeed(**self._res())
                return self.hold(obs)
            bid = cands[0]
            self.tried.add(bid)
            self.sub = PickFruitSkill(ctx=self.ctx, belief_id=bid)
        cmd = self.sub.tick(obs)
        if self.sub.status != SkillStatus.RUNNING:
            r = self.sub.result
            if self.sub.status == SkillStatus.SUCCESS and r.get("picked"):
                self.picked += 1
            else:
                self.failed += 1
            self.details.append([int(self.sub.params["belief_id"]), r.get("reason", "")])
            self.fruit_results.append(dict(r))     # drained by the executive -> immediate fruit events
            self.last_pick_result = r
            self.sub = None
        return cmd

    def halt(self, obs):
        if self.sub is not None:
            self.sub.halt(obs)
        return super().halt(obs)

    @property
    def holding_fruit_phase(self) -> bool:
        return self.sub is not None and getattr(self.sub, "holding_fruit_phase", False)


# ------------------------------------------------------------------ unload
class UnloadSkill(BaseSkill):
    name = "unload"
    description = (
        "Go to a collection bin (nearest one if bin_id is omitted) and empty the robot's fruit payload into "
        "it (drones release a carried fruit above the bin). Result: unloaded (number of fruit), bin_id; fails "
        "with 'no_bin' or 'timeout' if the payload does not decrease.")
    params_schema = _schema({
        "bin_id": {"type": "integer", "minimum": 0, "description": "bin id from the prior map; nearest if omitted"},
    }, [])
    kinds = ALL_KINDS

    @classmethod
    def supports(cls, spec):
        ok, why = super().supports(spec)
        if ok and spec is not None:
            caps = spec.capabilities or ()
            if not (spec.payload_capacity > 0 or "transport" in caps or "fly" in caps or spec.kind == "drone"):
                return False, "unload needs a payload (carrier or drone)"
        return ok, why

    def on_start(self, obs):
        self.mv = mv = map_view(obs.prior_map)
        pos = obs.pose_est.position
        b = mv.nearest(mv.bins, pos, self.params.get("bin_id"))
        self.payload0 = int(obs.payload) + (1 if holding(obs) else 0)
        if b is None:
            self.fail("no_bin", unloaded=0, bin_id=self.params.get("bin_id", -1))
            return
        self.bin_id = int(_get(b, "id", -1))
        bp = _xyz(_get(b, "pos"))
        if self.payload0 == 0:
            self.succeed(unloaded=0, bin_id=self.bin_id)
            return
        if is_drone(obs.spec):
            self.sub = GotoSkill(ctx=self.ctx, x=float(bp[0]), y=float(bp[1]), z=float(bp[2] + self.ctx["bin_drop_height"]))
        else:
            d = unit(pos[:2] - bp[:2])
            if np.linalg.norm(d) < 1e-6:
                d = np.array([1.0, 0.0])
            stand = bp[:2] + d * (_front(obs.spec) + 0.6)
            yaw = math.atan2(-d[1], -d[0])
            p = {"x": float(stand[0]), "y": float(stand[1])}
            if min_turn_radius(obs.spec) <= 0:
                p["yaw"] = float(yaw)
            self.sub = GotoSkill(ctx=self.ctx, **p)
        self.phase = "goto"

    def step(self, obs):
        if self.phase == "goto":
            cmd = self.sub.tick(obs)
            if self.sub.status == SkillStatus.RUNNING:
                return cmd
            if self.sub.status == SkillStatus.FAILURE:
                self.fail(self.sub.result.get("reason", "blocked"), unloaded=0, bin_id=self.bin_id)
                return self.hold(obs)
            self.phase = "release"
            self.ph_t = obs.t
            self._hold_pt = None
        cur = int(obs.payload) + (1 if holding(obs) else 0)
        if cur == 0:
            self.succeed(unloaded=self.payload0, bin_id=self.bin_id)
            return self.hold(obs)
        if obs.t - self.ph_t > self.ctx["unload_timeout"]:
            self.fail("timeout", unloaded=self.payload0 - cur, bin_id=self.bin_id)
            return self.hold(obs)
        c = self.hold(obs)
        c.tool = "release"
        return c

    def halt(self, obs):
        if getattr(self, "sub", None) is not None:
            self.sub.halt(obs)
        return super().halt(obs)


# ------------------------------------------------------------------ recharge
class RechargeSkill(BaseSkill):
    name = "recharge"
    description = (
        "Go to a charging station (nearest if station_id is omitted), park (drones land on the pad) and wait "
        "until the battery state of charge reaches 95 %. Result: soc (0..1), station_id; fails with "
        "'no_station', 'not_charging' (SoC not rising for 30 s) or 'timeout'.")
    params_schema = _schema({
        "station_id": {"type": "integer", "minimum": 0, "description": "charging station id; nearest if omitted"},
    }, [])
    kinds = ALL_KINDS

    def on_start(self, obs):
        mv = map_view(obs.prior_map)
        pos = obs.pose_est.position
        s = mv.nearest(mv.charging, pos, self.params.get("station_id"))
        if s is None:
            self.fail("no_station", soc=float(obs.battery), station_id=-1)
            return
        self.station_id = int(_get(s, "id", -1))
        sp = _xyz(_get(s, "pos"))
        p = {"x": float(sp[0]), "y": float(sp[1])}
        if is_drone(obs.spec):
            p["z"] = float(sp[2] + 0.15)
        self.sub = GotoSkill(ctx=self.ctx, **p)
        self.phase = "goto"

    def step(self, obs):
        if self.phase == "goto":
            cmd = self.sub.tick(obs)
            if self.sub.status == SkillStatus.RUNNING:
                return cmd
            if self.sub.status == SkillStatus.FAILURE:
                self.fail(self.sub.result.get("reason", "blocked"), soc=float(obs.battery), station_id=self.station_id)
                return self.hold(obs)
            self.phase = "charge"
            self.ph_t = obs.t
            self.best = float(obs.battery)
            self.best_t = obs.t
            self._hold_pt = None
        soc = float(obs.battery)
        if soc >= self.ctx["recharge_soc"]:
            self.succeed(soc=soc, station_id=self.station_id)
            return self.hold(obs)
        if soc > self.best + 1e-4:
            self.best, self.best_t = soc, obs.t
        if obs.t - self.best_t > 30.0:
            self.fail("not_charging", soc=soc, station_id=self.station_id)
        elif obs.t - self.ph_t > self.ctx["recharge_timeout"]:
            self.fail("timeout", soc=soc, station_id=self.station_id)
        c = self.hold(obs)
        c.stop = not is_drone(obs.spec)
        return c

    def halt(self, obs):
        if getattr(self, "sub", None) is not None:
            self.sub.halt(obs)
        return super().halt(obs)


# ------------------------------------------------------------------ hover_or_wait
class HoverOrWaitSkill(BaseSkill):
    name = "hover_or_wait"
    description = ("Hold the current position for a number of seconds (drones hover with position hold, "
                   "ground robots stop). Always succeeds.")
    params_schema = _schema({
        "seconds": {"type": "number", "minimum": 0.0, "maximum": 3600.0, "description": "duration (s)"},
    }, ["seconds"])
    kinds = ALL_KINDS

    def step(self, obs):
        if self.elapsed(obs) >= self.params["seconds"]:
            self.succeed(waited=self.elapsed(obs))
        return self.hold(obs)


# ------------------------------------------------------------------ return_home
class ReturnHomeSkill(BaseSkill):
    name = "return_home"
    description = ("Go back to the robot's home (spawn) position; drones land there. Result: reached, home "
                   "[x, y, z]; fails with 'no_home' if no home is known.")
    params_schema = _schema({}, [])
    kinds = ALL_KINDS

    def on_start(self, obs):
        home = self.ctx.get("home")
        pm = obs.prior_map or {}
        if home is None:
            homes = pm.get("homes") or {}
            home = homes.get(obs.robot_id) if isinstance(homes, dict) else None
        if home is None and pm.get("charging"):
            mv = map_view(pm)
            s = mv.nearest(mv.charging, obs.pose_est.position)
            home = _get(s, "pos")
        if home is None:
            self.fail("no_home", reached=False, home=None)
            return
        self.home = _xyz(home)
        p = {"x": float(self.home[0]), "y": float(self.home[1])}
        if is_drone(obs.spec):
            p["z"] = float(max(self.home[2], 0.15))
        if isinstance(home, Pose) and min_turn_radius(obs.spec) <= 0:
            p["yaw"] = float(wrap(home.yaw))
        self.sub = GotoSkill(ctx=self.ctx, **p)

    def step(self, obs):
        cmd = self.sub.tick(obs)
        if self.sub.status == SkillStatus.SUCCESS:
            self.succeed(reached=True, home=self.home.tolist())
        elif self.sub.status == SkillStatus.FAILURE:
            self.fail(self.sub.result.get("reason", "blocked"), reached=False, home=self.home.tolist())
        return cmd

    def halt(self, obs):
        if getattr(self, "sub", None) is not None:
            self.sub.halt(obs)
        return super().halt(obs)


# ------------------------------------------------------------------ registry & tool API
SKILLS: dict[str, type[BaseSkill]] = {
    cls.name: cls for cls in (GotoSkill, ScanTreeSkill, PickFruitSkill, PickVisibleSkill, UnloadSkill,
                              RechargeSkill, HoverOrWaitSkill, ReturnHomeSkill)
}


def make_skill(name: str, params: dict | None = None, spec=None, ctx: dict | None = None,
               skills: dict | None = None) -> BaseSkill:
    """Validate and instantiate a skill. Raises KeyError (unknown name),
    SkillParamError (bad params) or SkillUnavailable (robot can't run it)."""
    lib = skills if skills is not None else SKILLS
    if name not in lib:
        raise KeyError(f"unknown skill {name!r}; available: {sorted(lib)}")
    cls = lib[name]
    if spec is not None and hasattr(cls, "supports"):
        ok, why = cls.supports(spec)
        if not ok:
            raise SkillUnavailable(why)
    return cls(ctx=ctx, **(params or {}))


def available_skills(spec) -> list[str]:
    return [n for n, c in SKILLS.items() if c.supports(spec)[0]]


def tool_specs(spec=None) -> list[dict]:
    """Anthropic-style tool definitions for the skills this robot can run."""
    out = []
    for n, c in SKILLS.items():
        if spec is not None and not c.supports(spec)[0]:
            continue
        out.append({"name": n, "description": c.description, "input_schema": c.params_schema})
    return out


__all__ = ["SKILLS", "BaseSkill", "make_skill", "tool_specs", "available_skills", "validate_params",
           "SkillParamError", "SkillUnavailable", "DEFAULT_CTX", "is_drone", "min_turn_radius"]
