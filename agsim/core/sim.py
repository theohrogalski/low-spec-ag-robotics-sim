"""The Simulation loop.  OWNER: runtime team.

    sim = Simulation("configs/scenarios/orchard_default.yaml", overrides=["seed=3"])
    sim.run(60.0)                  # headless
    print(sim.metrics())
    sim.close()

Build (``Simulation(cfg)`` -> ``reset()``), everything through the plugin registry:

* bus           ``build("bus", cfg.sim.bus)`` (``local`` | ``ros``); ``bus.attach(sim)`` if present
* environment   ``build("environment", cfg.environment, rng_hub=hub)``
* robots        one per ``fleet[*].count``; id ``<entry.name>_<k>``; dense ``index``;
                cfg = ``{type: entry.robot} <- cfg.robot_types[entry.robot] <- entry.robot_cfg``
* sensors       ``agsim.sensors.build_sensors_for(robot, entry.get('sensors'), hub)``
* estimators    ``agsim.sensors.estimation.Estimator`` (see ``_EstimatorAdapter``);
                ground-truth pass-through if that module is missing (``sim.info``)
* brains        ``build("brain", cfg.brains[entry.brain] | entry.brain, robot_id, spec)``
* belief        ``agsim.coordination.belief.BeliefManager(cfg.belief)``
* coordinator   ``build("coordinator", cfg.coordination + {seed})``
* comm          ``CommModel(cfg.coordination.comm)`` for ``Observation.peers``
* recorder      ``build("recorder", cfg.recording)`` if ``recording.enabled``

``reset(seed)`` rebuilds every stochastic component from ``RNGHub(seed)`` so a
run is bit-for-bit reproducible from (config, seed).

Per step (ARCHITECTURE.md order)::

    env.step(dt) -> robot.step(dt, env) for all -> t += dt
    -> due sensors update() -> bus.publish(/<rid>/<topic_suffix>) -> estimator
       -> DetectionsMsg into belief
    -> comm broadcast/delivery (peer table, broadcast_hz)
    -> due brains act(obs) -> (e-stop override) -> robot.apply_command
    -> drain brain.outbox + env.events (belief lifecycle, coordinator queue, log)
    -> collision bookkeeping -> due coordinator.update -> belief.maintain (1 Hz)
    -> recorder -> bus.spin_once()

Multi-rate scheduling uses ``RateTimer`` (same rule as ``Sensor.due``): a
component with rate f fires at the first step with t >= k/f, so over T s it
fires floor(T*f)+1 times (+-1) for any dt <= 1/f; sim time is
``t = step * dt`` (no float accumulation).

Spawn: ground robots at the min-s headland in front of the lane centres
facing into the rows (then the opposite headland, then further back), drones
on the same grid; every pose keeps ``clearance`` m to tree canopies and to
other robots' footprint circles, inside ``env.bounds()``. Explicit poses via
``fleet[i].spawn: [[x, y, yaw], ...]``.
"""
from __future__ import annotations

import copy
import dataclasses
import importlib
import inspect
import time
import warnings
from collections import deque

import numpy as np

from agsim.core.config import deep_merge, load_config
from agsim.core.registry import build
from agsim.core.rng import RNGHub
from agsim.core.types import FruitState, Pose, Twist

_DEFAULT_MAX_PICK_Z = {"drone": 6.0, "tank": 2.0, "small_4w": 2.2, "large_4w": 3.2}


class RateTimer:
    """Fires at the first query with t >= next scheduled time (period 1/hz).
    hz <= 0 never fires. Exact average rate for any dt <= period."""

    __slots__ = ("period", "next_t", "count")

    def __init__(self, hz: float, t0: float = 0.0):
        self.period = 1.0 / hz if hz and hz > 0 else float("inf")
        self.next_t = t0
        self.count = 0

    def due(self, t: float) -> bool:
        if t + 1e-9 >= self.next_t:
            self.next_t += self.period
            if self.next_t < t:          # fell behind (dt > period): resync
                self.next_t = t + self.period
            self.count += 1
            return True
        return False


# --------------------------------------------------------------- estimators
class TruthEstimator:
    """Fallback when ``agsim.sensors.estimation`` is unavailable: reports the
    TRUE pose (flagged in ``sim.info['estimator_fallback']``)."""

    def __init__(self, robot):
        self.robot = robot
        self.cov = np.eye(6) * 1e-6

    @property
    def pose(self) -> Pose:
        return self.robot.state.pose.copy()

    @property
    def twist(self) -> Twist:
        return self.robot.state.twist

    def reset(self, pose=None):
        pass


def _call_by_name(fn, avail: dict):
    """Call ``fn`` filling parameters by name from ``avail`` (aliases allowed)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn()
    args, kwargs = [], {}
    for name, p in sig.parameters.items():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        if name in avail:
            val = avail[name]
        elif p.default is not p.empty:
            continue
        else:
            raise TypeError(f"cannot supply parameter {name!r} of {fn}")
        if p.kind == p.POSITIONAL_ONLY:
            args.append(val)
        else:
            kwargs[name] = val
    return fn(*args, **kwargs)


def _binder(fn, *groups):
    """Resolve once which positional / keyword slots of ``fn`` receive each of the
    values passed later (one alias group per value); returns a fast caller."""
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return lambda *v: fn(v[0])
    plan = []      # (kind, key or None, value index)
    for p in params:
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        idx = next((g for g, names in enumerate(groups) if p.name in names), None)
        if idx is None:
            if p.default is p.empty:
                raise TypeError(f"cannot supply parameter {p.name!r} of {fn}")
            continue
        plan.append((p.kind == p.POSITIONAL_ONLY, p.name, idx))
    pos = [i for po, _, i in plan if po]
    kw = [(n, i) for po, n, i in plan if not po]
    return lambda *v: fn(*[v[i] for i in pos], **{n: v[i] for n, i in kw})


class _EstimatorAdapter:
    """Duck-typed access to the sensors team's Estimator.

    Requested contract (docs/teams/runtime.md): ``Estimator(cfg, robot|spec, rng, init_pose)``,
    ``reset(pose)``, ``update(msg)`` / ``update(t, msg)`` / ``update(name, msg)`` for every
    sensor message, optional ``predict(t)`` once per brain tick, and read-outs
    ``pose`` (Pose or callable), ``cov`` (6,6), ``twist`` (Twist).
    """

    def __init__(self, est):
        self.est = est
        self._upd = None
        for m in ("update", "on_msg", "process", "feed"):
            if callable(getattr(est, m, None)):
                self._upd = getattr(est, m)
                break
        self._pred = getattr(est, "predict", None) if callable(getattr(est, "predict", None)) else None
        self._feed_fast = None

    def feed(self, t, name, msg, robot):
        if self._upd is None:
            return
        f = self._feed_fast
        if f is None:
            f = self._feed_fast = _binder(self._upd, ("msg", "message", "m"), ("t", "stamp"),
                                          ("name", "sensor", "sensor_name"), ("robot",))
        f(msg, t, name, robot)

    def predict(self, t, robot):
        if self._pred is not None:
            try:
                _call_by_name(self._pred, {"t": t, "stamp": t, "robot": robot})
            except TypeError:
                pass

    def _get(self, *names):
        for n in names:
            v = getattr(self.est, n, None)
            if v is not None:
                return v() if callable(v) else v
        return None

    def pose(self, robot) -> Pose:
        p = self._get("pose", "pose_est", "estimate")
        if isinstance(p, tuple):
            p = p[0]
        if p is None:
            return robot.state.pose.copy()
        if isinstance(p, Pose):
            return p
        a = np.asarray(p, float).ravel()
        return Pose(*a[:6]) if a.size >= 6 else robot.state.pose.copy()

    def cov(self) -> np.ndarray:
        c = self._get("cov", "pose_cov", "P")
        if c is None:
            return np.eye(6) * 1e-6
        c = np.asarray(c, float)
        return c[:6, :6] if c.shape[0] >= 6 else np.eye(6) * 1e-6

    def twist(self, robot) -> Twist:
        tw = self._get("twist", "twist_est", "velocity")
        if tw is None:
            return robot.state.twist
        if isinstance(tw, Twist):
            return tw
        a = np.asarray(tw, float).ravel()
        return Twist(*a[:6]) if a.size >= 6 else robot.state.twist


# --------------------------------------------------------------- simulation
class Simulation:
    """Headless-capable multi-robot simulation. See module docstring.

    Public attributes: ``t`` (s), ``step_count``, ``dt``, ``cfg``, ``seed``,
    ``env``, ``robots`` (list, by index), ``robot_by_id``, ``brains``,
    ``estimators`` (rid -> estimator object, exposes ``pose``/``cov``),
    ``belief`` (BeliefManager), ``coordinator``, ``bus``, ``recorder`` (or None),
    ``comm``, ``task_queues`` (rid -> [Task]), ``prior_map``, ``info``.
    """

    def __init__(self, cfg: dict | str, overrides: list[str] | None = None,
                 seed: int | None = None, record: bool | None = None):
        if isinstance(cfg, str):
            cfg = load_config(cfg, overrides)
        elif overrides:
            cfg = load_config(data=cfg, overrides=overrides)
        self.cfg = copy.deepcopy(cfg)
        for mod in self.cfg.get("plugins") or []:     # extra plugin modules to register
            importlib.import_module(mod)
        if record is not None:
            self.cfg.setdefault("recording", {})["enabled"] = bool(record)
        sim_cfg = self.cfg.setdefault("sim", {})
        self.dt = float(sim_cfg.get("dt", 0.01))
        self.seed = int(self.cfg.get("seed", 0) if seed is None else seed)
        self.info: dict = {"warnings": []}
        bus_cfg = sim_cfg.get("bus", "local")
        self.bus = build("bus", bus_cfg)
        self.env = None
        self.recorder = None
        rec = self.cfg.get("recording") or {}
        if rec.get("enabled", False):
            self.recorder = build("recorder", {"type": rec.get("type", "default"), **rec})
        self._prof = None
        if sim_cfg.get("profile", False):
            try:
                from agsim.perf import Profiler
                self._prof = Profiler(window=int(sim_cfg.get("profile_window", 200)))
            except ImportError:
                self._warn("agsim.perf.Profiler unavailable; profiling disabled")
        self._closed = False
        self.reset(self.seed)
        if hasattr(self.bus, "attach"):
            self.bus.attach(self)

    # ----------------------------------------------------------- building
    def _warn(self, msg: str) -> None:
        if msg not in self.info["warnings"]:
            self.info["warnings"].append(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)

    def _brain_cfg(self, ref) -> dict:
        if isinstance(ref, dict):
            return dict(ref)
        brains = self.cfg.get("brains") or {}
        if ref in brains:
            return dict(brains[ref])
        return {"type": ref}

    def _build_components(self) -> None:
        cfg = self.cfg
        hub = self.rng_hub
        if self.env is None:
            ecfg = dict(cfg["environment"])
            rc = (cfg.get("compute") or {}).get("raycaster")
            if rc and "raycaster" not in ecfg:
                ecfg["raycaster"] = rc       # fast raycaster for env.fruit_visibility
            self.env = build("environment", ecfg, rng_hub=hub)
        else:
            self.env.rng_hub = hub
        self.robots, self.robot_by_id, self._entries = [], {}, {}
        idx = 0
        rtypes = cfg.get("robot_types") or {}
        for entry in cfg.get("fleet") or []:
            for k in range(int(entry.get("count", 1))):
                rid = f"{entry['name']}_{k}"
                rcfg = deep_merge({"type": entry["robot"]}, rtypes.get(entry["robot"], {}) or {})
                rcfg = deep_merge(rcfg, entry.get("robot_cfg", {}) or {})
                robot = build("robot", rcfg, robot_id=rid, index=idx)
                self.robots.append(robot)
                self.robot_by_id[rid] = robot
                self._entries[rid] = entry
                idx += 1
        self._build_sensors()
        self.brains = {}
        for r in self.robots:
            self.brains[r.id] = build("brain", self._brain_cfg(self._entries[r.id].get("brain", "fsm")),
                                      robot_id=r.id, spec=r.spec)
        from agsim.coordination.belief import BeliefManager
        from agsim.coordination.comm import CommModel
        self.belief = BeliefManager(cfg.get("belief"))
        ccfg = dict(cfg.get("coordination") or {})
        ccfg.setdefault("type", "market")
        ccfg["seed"] = self.seed
        self.coordinator = build("coordinator", ccfg)
        self.comm = CommModel(ccfg.get("comm"), hub.get("comm"))

    def _build_sensors(self) -> None:
        try:
            from agsim.sensors import build_sensors_for
        except ImportError:
            build_sensors_for = None
            if not all(getattr(r, "sensors", None) for r in self.robots):
                self._warn("agsim.sensors.build_sensors_for missing: robots have no sensors")
        for r in self.robots:
            entry = self._entries[r.id]
            if getattr(r, "sensors", None) and "sensors" not in entry:
                continue        # robot attached its own sensors (e.g. test fakes)
            if build_sensors_for is None:
                r.sensors = {}
                continue
            rc = (self.cfg.get("compute") or {}).get("raycaster")
            try:
                s = build_sensors_for(r, self._entries[r.id].get("sensors"), self.rng_hub, raycaster=rc)
            except TypeError:                  # older factory signature
                s = build_sensors_for(r, self._entries[r.id].get("sensors"), self.rng_hub)
            if isinstance(s, dict):
                r.sensors = s
            elif s is not None:
                r.sensors = {getattr(x, "name", f"s{i}"): x for i, x in enumerate(s)}

    def _make_estimator(self, robot, pose: Pose):
        """sensors team's ``build_estimator_for`` (ES-EKF) when available; ground truth
        when ``estimation.type: truth``, when the module is missing, or when the robot
        has no IMU / odometry / GNSS to drive the filter (flagged in ``sim.info``)."""
        ecfg = deep_merge(self.cfg.get("estimation") or {}, self._entries[robot.id].get("estimator") or {})
        etype = ecfg.pop("type", "ekf")
        proprio = any(getattr(getattr(sn, "msg_type", None), "__name__", "")
                      in ("ImuMsg", "OdometryMsg", "NavSatMsg") for sn in robot.sensors.values())
        if etype == "truth" or not proprio:
            if etype != "truth":
                self._warn(f"{robot.id}: no IMU/odometry/GNSS sensors -> ground-truth pose estimate")
            self.info.setdefault("estimator_fallback", []).append(robot.id)
            est = TruthEstimator(robot)
            return est, _EstimatorAdapter(est)
        try:
            from agsim.sensors import build_estimator_for
        except ImportError:
            build_estimator_for = None
        if build_estimator_for is not None:
            est = build_estimator_for(robot, robot.sensors, ecfg)
            if callable(getattr(est, "reset", None)):
                est.reset(pose.copy())
            return est, _EstimatorAdapter(est)
        try:
            from agsim.sensors.estimation import Estimator
        except ImportError:
            self.info.setdefault("estimator_fallback", []).append(robot.id)
            self._warn("agsim.sensors.estimation.Estimator missing: using ground-truth pose")
            est = TruthEstimator(robot)
            return est, _EstimatorAdapter(est)
        avail = {"cfg": ecfg, "robot": robot, "spec": robot.spec, "robot_id": robot.id,
                 "rng": self.rng_hub.get(f"estimator/{robot.id}"), "rng_hub": self.rng_hub,
                 "init_pose": pose.copy(), "pose": pose.copy(), "pose0": pose.copy(),
                 "sensors": robot.sensors}
        est = _call_by_name(Estimator, avail)
        if callable(getattr(est, "reset", None)):
            try:
                _call_by_name(est.reset, {"pose": pose.copy(), "init_pose": pose.copy(), "t": 0.0,
                                          "robot": robot})
            except TypeError:
                pass
        return est, _EstimatorAdapter(est)

    # ----------------------------------------------------------- spawning
    def _spawn_poses(self) -> list[Pose]:
        env = self.env
        clearance = float(self.cfg["sim"].get("spawn_clearance", 0.3))
        margin = float(self.cfg["sim"].get("spawn_margin", 2.0))
        trees = env.trees()
        tree_xy = np.array([[t["pos"][0], t["pos"][1]] for t in trees]) if trees else np.zeros((0, 2))
        tree_r = np.array([float(t.get("canopy_radius", 1.0)) for t in trees]) if trees else np.zeros(0)
        b = env.bounds()
        lanes = env.lanes()
        if lanes:
            p0 = np.asarray(lanes[0]["p0"], float)[:2]
            p1 = np.asarray(lanes[0]["p1"], float)[:2]
            u = (p1 - p0) / (np.linalg.norm(p1 - p0) or 1.0)
            n = np.array([-u[1], u[0]])
            ss = [float(np.asarray(L[k], float)[:2] @ u) for L in lanes for k in ("p0", "p1")]
            centers = sorted({round(float(0.5 * (np.asarray(L["p0"], float)[:2]
                                                  + np.asarray(L["p1"], float)[:2]) @ n), 3) for L in lanes})
        else:
            u, n = np.array([1.0, 0.0]), np.array([0.0, 1.0])
            ss = [b[0] + margin, b[0] + margin]
            centers = list(np.arange(b[2] + 1.0, b[3] - 0.5, 2.0))
        if trees:
            ss += list(tree_xy @ u)
        s_lo, s_hi = min(ss), max(ss)
        if tree_xy.size:
            s_lo = min(s_lo, float((tree_xy @ u).min() - tree_r.max()))
            s_hi = max(s_hi, float((tree_xy @ u).max() + tree_r.max()))
        lat = list(centers)
        if len(centers) > 1:
            mids = [0.5 * (a + c) for a, c in zip(centers[:-1], centers[1:])]
            step = float(np.median(np.diff(centers)))
            lat += mids + [centers[0] - step, centers[-1] + step]
        else:
            lat += [c + d for c in centers for d in (-1.5, 1.5)]
        yaw_in = float(np.arctan2(u[1], u[0]))

        def candidates():
            for k in range(60):
                for end, sgn, yaw in ((s_lo, -1.0, yaw_in), (s_hi, 1.0, yaw_in + np.pi)):
                    s = end + sgn * (margin + 1.6 * k)
                    for l in lat:
                        xy = s * u + l * n
                        yield xy, float(np.arctan2(np.sin(yaw), np.cos(yaw)))

        placed: list[tuple[np.ndarray, float]] = []
        poses: list[Pose | None] = [None] * len(self.robots)
        explicit: dict[str, list] = {}
        for rid, entry in self._entries.items():
            sp = entry.get("spawn")
            if sp:
                k = int(rid.rsplit("_", 1)[1])
                if k < len(sp):
                    explicit[rid] = sp[k]
        for i, r in enumerate(self.robots):
            if r.id in explicit:
                x, y, yaw = (list(explicit[r.id]) + [0.0])[:3]
                poses[i] = Pose(float(x), float(y), float(env.terrain_height(x, y)), 0, 0, float(yaw))
                placed.append((np.array([x, y]), r.footprint_radius()))
        order = sorted(range(len(self.robots)), key=lambda i: (self.robots[i].kind == "drone",
                                                               -self.robots[i].footprint_radius(), i))
        for i in order:
            if poses[i] is not None:
                continue
            r = self.robots[i]
            rad = r.footprint_radius()
            for xy, yaw in candidates():
                if not (b[0] + rad <= xy[0] <= b[1] - rad and b[2] + rad <= xy[1] <= b[3] - rad):
                    continue
                if tree_xy.size and np.any(np.linalg.norm(tree_xy - xy, axis=1) < tree_r + rad + clearance):
                    continue
                if any(np.linalg.norm(q - xy) < rq + rad + clearance for q, rq in placed):
                    continue
                z = float(env.terrain_height(xy[0], xy[1]))
                poses[i] = Pose(float(xy[0]), float(xy[1]), z, 0.0, 0.0, yaw)
                placed.append((xy, rad))
                break
            if poses[i] is None:
                raise RuntimeError(f"no collision-free spawn pose for {r.id}")
        return poses

    # ----------------------------------------------------------- reset
    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = int(seed)
        self.cfg["seed"] = self.seed
        self.rng_hub = RNGHub(self.seed)
        if getattr(self, "brains", None):
            for b in self.brains.values():
                try:
                    b.close()
                except Exception:  # noqa: BLE001
                    pass
        self._build_components()
        env = self.env
        env.reset(self.seed)
        self.t = 0.0
        self.step_count = 0
        poses = self._spawn_poses()
        self.spawn_poses = {r.id: p.copy() for r, p in zip(self.robots, poses)}
        self.estimators, self._est = {}, {}
        for r, p in zip(self.robots, poses):
            r.reset(p)
            for s in r.sensors.values():
                s.reset()
            est, ad = self._make_estimator(r, p)
            self.estimators[r.id] = est
            self._est[r.id] = ad
            for s in r.sensors.values():       # detections expressed with the ESTIMATED pose
                if callable(getattr(s, "set_pose_provider", None)):
                    try:
                        s.set_pose_provider(lambda r=r, ad=ad: ad.pose(r), cov_fn=ad.cov)
                    except TypeError:          # provider without covariance support
                        s.set_pose_provider(lambda r=r, ad=ad: ad.pose(r))
        self.prior_map = {"lanes": env.lanes(), "trees": env.trees(), "bins": env.bins(),
                          "charging": env.charging_stations(), "bounds": env.bounds()}
        self.belief.set_trees(self.prior_map["trees"])
        self._robot_info = {}
        for r in self.robots:
            spec = r.spec
            self._robot_info[r.id] = {
                "id": r.id, "kind": spec.kind, "capabilities": frozenset(spec.capabilities),
                "spec": spec, "robot_type": self._entries[r.id]["robot"],
                "max_speed": float(spec.max_speed),
                "max_pick_z": float((spec.params or {}).get("max_pick_z",
                                                             _DEFAULT_MAX_PICK_Z.get(spec.kind, 2.2))),
                "home": self.spawn_poses[r.id].position,
            }
        self.coordinator.reset(self.prior_map, list(self._robot_info.values()))
        self.task_queues = {r.id: [] for r in self.robots}
        self._latest = {r.id: {} for r in self.robots}
        self._new = {r.id: {} for r in self.robots}
        self._peers = {r.id: {} for r in self.robots}
        self._instr = {}
        for r in self.robots:
            e = self._entries[r.id]
            self._instr[r.id] = str(e.get("instruction") or self.brains[r.id].cfg.get("instruction")
                                    or self.cfg.get("instruction") or "")
        sim_cfg = self.cfg["sim"]
        ccfg = self.cfg.get("coordination") or {}
        self._brain_timer = {r.id: RateTimer(self.brains[r.id].control_hz) for r in self.robots}
        self._coord_timer = RateTimer(float(ccfg.get("update_hz", 2.0)))
        self._maint_timer = RateTimer(1.0)
        self._comm_timer = RateTimer(self.comm.broadcast_hz)
        self._coll_timer = RateTimer(float(sim_cfg.get("collision_check_hz", 20.0)))
        self._coll_period = self._coll_timer.period
        self._pending_coord: list = []
        self._recent = deque(maxlen=50)
        n = len(self.robots)
        self._acc = {
            "idle_s": np.zeros(n), "collisions": np.zeros(n, np.int64), "prev_coll": np.zeros(n, bool),
            "robot_robot_collisions": 0, "rr_pairs": set(), "picked": np.zeros(n, np.int64),
            "pick_failed": np.zeros(n, np.int64), "lost": np.zeros(n, np.int64),
            "tasks_done": np.zeros(n, np.int64), "tasks_failed": np.zeros(n, np.int64),
            "world_events": {}, "brain_events": {}, "first_pick_t": np.full(n, np.nan),
            "last_pick_t": np.full(n, np.nan),
        }
        self._metrics_cache = (-1, None)
        self._wall0 = time.perf_counter()
        self._wall_last = self._wall0
        self._fps = 0.0
        self._wall_steps = 0
        for r in self.robots:
            self.brains[r.id].reset(self._observation(r))
        if self.recorder is not None:
            self.recorder.begin(self)

    # ----------------------------------------------------------- observation
    def _peer_info(self, r) -> dict:
        ad = self._est[r.id]
        brain = self.brains.get(r.id)
        return {"pose": ad.pose(r), "kind": r.kind,
                "status": getattr(brain, "status_text", "") if brain else ""}

    def _observation(self, r):
        from agsim.control.base import Observation
        ad = self._est[r.id]
        st = r.state
        pose_est = ad.pose(r)
        ee = st.ee_pos
        if ee is not None and np.size(ee) == 3:
            rel = st.pose.inverse_transform_point(np.asarray(ee, float))
            ee = pose_est.transform_point(rel)
        batt = st.battery
        for m in self._latest[r.id].values():
            if type(m).__name__ == "BatteryMsg":
                batt = float(m.percentage)
                break
        return Observation(
            t=self.t, robot_id=r.id, spec=r.spec, pose_est=pose_est, pose_cov=ad.cov(),
            twist_est=ad.twist(r), battery=batt, payload=st.payload,
            payload_capacity=st.payload_capacity, joint_pos=st.joint_pos, ee_pos=ee,
            tool_state=st.tool_state, held_fruit=st.held_fruit,
            sensors=self._latest[r.id], new_msgs=self._new[r.id],
            tasks=self.task_queues.get(r.id, []), belief=self.belief.view(),
            prior_map=self.prior_map, instruction=self._instr.get(r.id, ""),
            peers=dict(self._peers[r.id]))

    def observation(self, robot_id: str):
        """Build the Observation a brain would receive now (for tools/tests)."""
        return self._observation(self.robot_by_id[robot_id])

    # ----------------------------------------------------------- stepping
    def step(self) -> None:
        prof = self._prof
        dt = self.dt
        env = self.env
        if prof:
            t0 = prof.tic()
        env.step(dt)
        for r in self.robots:
            r.step(dt, env)
        self.step_count += 1
        t = self.t = self.step_count * dt
        if prof:
            t0 = prof.toc("physics", t0) and prof.tic()
        # sensors -> bus -> estimator -> belief
        bus = self.bus
        DetMsg = _detections_type()
        for r in self.robots:
            rid = r.id
            ad = None
            for name, s in r.sensors.items():
                if not s.due(t):
                    continue
                msg = s.update(t, r, env)
                if msg is None:
                    continue
                bus.publish(f"/{rid}/{s.topic_suffix}", msg)
                self._latest[rid][name] = msg
                self._new[rid][name] = msg
                extra = getattr(s, "extra_msgs", None)
                if extra:                       # e.g. rgbd_camera depth on camera/depth
                    for suffix, em in extra.items():
                        bus.publish(f"/{rid}/{suffix}", em)
                        self._latest[rid][suffix] = em
                        self._new[rid][suffix] = em
                ad = ad or self._est[rid]
                ad.feed(t, name, msg, r)
                if DetMsg is not None and isinstance(msg, DetMsg):
                    self.belief.ingest(msg, rid, t)
        if prof:
            t0 = prof.toc("sensors", t0) and prof.tic()
        # comm: peer state broadcast
        if self._comm_timer.due(t):
            self._comm_round(t)
        # brains
        estop = getattr(bus, "estopped", None)
        for r in self.robots:
            rid = r.id
            if not self._brain_timer[rid].due(t):
                continue
            ad = self._est[rid]
            ad.predict(t, r)
            lp = _last_pick(r)
            if lp is not None and self._latest[rid].get("tool") is not lp:
                self._latest[rid]["tool"] = lp       # last PickOutcome (control-classical request)
                self._new[rid]["tool"] = lp
            obs = self._observation(r)
            cmd = self.brains[rid].act(obs)
            if cmd is None:
                continue
            if estop is not None and estop(rid):
                cmd.stop = True
            r.apply_command(_cmd_est_to_true(cmd, obs.pose_est, r.state.pose))
            self._new[rid] = {}
            if self.recorder is not None:
                self.recorder.on_act(self, rid, obs, cmd)
        if prof:
            t0 = prof.toc("brains", t0) and prof.tic()
        # events
        self._drain_events(t)
        # bookkeeping: idle time, collisions
        acc = self._acc
        for i, r in enumerate(self.robots):
            if not self.task_queues.get(r.id):
                acc["idle_s"][i] += dt
        if self._coll_timer.due(t):
            self._collisions()
        # coordinator
        if self._coord_timer.due(t):
            self._coordinate(t)
        if self._maint_timer.due(t):
            self.belief.maintain(t)
        if prof:
            t0 = prof.toc("coordination", t0) and prof.tic()
        if self.recorder is not None:
            self.recorder.on_step(self)
        bus.spin_once()
        if prof:
            prof.toc("record_bus", t0)
        # wall-clock rate
        self._wall_steps += 1
        if self._wall_steps >= 50:
            now = time.perf_counter()
            el = now - self._wall_last
            if el > 0:
                fps = self._wall_steps / el
                self._fps = fps if self._fps == 0 else 0.8 * self._fps + 0.2 * fps
            self._wall_last, self._wall_steps = now, 0

    def _comm_round(self, t: float) -> None:
        comm = self.comm
        n = len(self.robots)
        if n > 1:
            infos = [(r.id, r.state.pose.position, self._peer_info(r)) for r in self.robots]
            for i in range(n):
                src, ps, info = infos[i]
                for j in range(n):
                    if i != j:
                        dst, pd, _ = infos[j]
                        comm.send(t, src, dst, ps, pd, dict(info, stamp=t))
        for dst, src, payload in comm.deliver(t):
            self._peers[dst][src] = payload

    def _drain_events(self, t: float) -> None:
        acc = self._acc
        out = []
        idx = {r.id: i for i, r in enumerate(self.robots)} if self.robots else {}
        for rid, b in self.brains.items():
            if not b.outbox:
                continue
            evs = list(b.outbox)
            b.outbox.clear()
            i = idx.get(rid, -1)
            for ev in evs:
                self.belief.apply_event(ev)
                self._pending_coord.append(ev)
                k = ev.kind
                acc["brain_events"][k] = acc["brain_events"].get(k, 0) + 1
                data = ev.data or {}
                if i >= 0:
                    if k == "fruit_picked":
                        acc["picked"][i] += int(data.get("n", 1))
                        if np.isnan(acc["first_pick_t"][i]):
                            acc["first_pick_t"][i] = ev.t
                        acc["last_pick_t"][i] = ev.t
                    elif k == "pick_failed" or (k == "task_failed" and "belief_id" in data):
                        acc["pick_failed"][i] += 1
                    elif k == "fruit_lost":
                        acc["lost"][i] += 1
                    elif k == "task_done":
                        acc["tasks_done"][i] += 1
                    elif k == "task_failed":
                        acc["tasks_failed"][i] += 1
                d = {"t": float(ev.t), "src": "brain", "type": k, "robot_id": rid,
                     "task_id": int(ev.task_id)}
                d.update({kk: vv for kk, vv in data.items() if kk not in d})
                out.append(d)
        env = self.env
        if env.events:
            evs = list(env.events)
            env.events.clear()
            for e in evs:
                d = dict(e)
                d.setdefault("t", t)
                d["src"] = "world"
                typ = str(d.get("type", "?"))
                acc["world_events"][typ] = acc["world_events"].get(typ, 0) + 1
                out.append(d)
        if out:
            self._recent.extend(out)
            if self.recorder is not None:
                self.recorder.on_events(out)

    def _collisions(self) -> None:
        acc = self._acc
        n = len(self.robots)
        if n == 0:
            return
        coll = np.array([bool(r.state.collided) for r in self.robots])
        acc["collisions"] += coll & ~acc["prev_coll"]
        acc["prev_coll"] = coll
        if n > 1:
            P = np.array([r.state.pose.position for r in self.robots])
            R = np.array([r.footprint_radius() for r in self.robots])
            d = np.linalg.norm(P[:, None] - P[None], axis=-1)
            hit = d < 0.9 * (R[:, None] + R[None])
            iu = np.triu_indices(n, 1)
            pairs = {(int(a), int(b)) for a, b in zip(*iu) if hit[a, b]}
            acc["robot_robot_collisions"] += len(pairs - acc["rr_pairs"])
            acc["rr_pairs"] = pairs

    def robot_status(self) -> dict[str, dict]:
        """Status dicts the coordinator receives (estimated poses)."""
        out = {}
        for r in self.robots:
            q = self.task_queues.get(r.id) or []
            st = r.state
            info = self._robot_info[r.id]
            out[r.id] = {"pose": self._est[r.id].pose(r), "battery": float(st.battery),
                         "payload": int(st.payload), "payload_capacity": int(st.payload_capacity),
                         "kind": r.kind, "busy": bool(q), "current_task": q[0].id if q else -1,
                         "capabilities": info["capabilities"], "max_speed": info["max_speed"],
                         "max_pick_z": info["max_pick_z"], "home": info["home"]}
        return out

    def _coordinate(self, t: float) -> None:
        ev, self._pending_coord = self._pending_coord, []
        queues = self.coordinator.update(t, self.belief, self.robot_status(), ev)
        if queues is not None:
            self.task_queues = {r.id: list(queues.get(r.id, [])) for r in self.robots}
        drain = getattr(self.coordinator, "drain_events", None)
        if drain is not None:
            cev = drain()
            if cev:
                for e in cev:
                    e["src"] = "coord"
                self._recent.extend(cev)
                if self.recorder is not None:
                    self.recorder.on_events(cev)

    def run(self, duration: float | None = None, callback=None) -> dict:
        """Advance ``duration`` sim seconds (default cfg.sim.duration).
        ``callback(sim)`` is called after every step; returning False stops.
        ``cfg.sim.realtime_factor > 0`` paces to that multiple of real time."""
        if duration is None:
            duration = float(self.cfg["sim"].get("duration", 60.0))
        n = int(round(duration / self.dt))
        rtf = float(self.cfg["sim"].get("realtime_factor", 0) or 0)
        w0, s0 = time.perf_counter(), self.t
        for _ in range(n):
            self.step()
            if callback is not None and callback(self) is False:
                break
            if rtf > 0:
                ahead = (self.t - s0) / rtf - (time.perf_counter() - w0)
                if ahead > 0.002:
                    time.sleep(ahead)
        return self.metrics()

    # ----------------------------------------------------------- hot swap
    def set_brain(self, robot_id: str, brain_cfg) -> None:
        """Replace one robot's brain (name in cfg.brains, a type name or a cfg dict)."""
        r = self.robot_by_id[robot_id]
        old = self.brains.get(robot_id)
        if old is not None:
            try:
                old.close()
            except Exception:  # noqa: BLE001
                pass
        b = build("brain", self._brain_cfg(brain_cfg), robot_id=robot_id, spec=r.spec)
        self.brains[robot_id] = b
        self._brain_timer[robot_id] = RateTimer(b.control_hz, self.t)
        b.reset(self._observation(r))
        self._recent.append({"t": self.t, "src": "sim", "type": "brain_swapped", "robot_id": robot_id,
                             "brain": getattr(type(b), "_registry_name", type(b).__name__)})

    def set_allocator(self, name) -> None:
        """Hot-swap the coordinator's allocation algorithm (registry name or cfg)."""
        self.coordinator.set_allocator(name)
        self.cfg.setdefault("coordination", {})["allocator"] = name
        self._recent.append({"t": self.t, "src": "sim", "type": "allocator_swapped",
                             "allocator": name if isinstance(name, str) else str(name)})

    # ----------------------------------------------------------- views
    def snapshot(self) -> dict:
        robots = []
        for r in self.robots:
            st = r.state
            q = self.task_queues.get(r.id) or []
            brain = self.brains.get(r.id)
            p = st.pose
            pe = self._est[r.id].pose(r)
            try:
                ltf = r.link_transforms()
            except Exception:  # noqa: BLE001
                ltf = {}
            robots.append({
                "id": r.id, "kind": r.kind, "index": r.index,
                "pose": np.array([p.x, p.y, p.z, p.roll, p.pitch, p.yaw]),
                "pose_est": np.array([pe.x, pe.y, pe.z, pe.roll, pe.pitch, pe.yaw]),
                "link_tf": ltf, "joint_pos": st.joint_pos, "ee_pos": st.ee_pos,
                "tool_state": st.tool_state, "held_fruit": st.held_fruit, "battery": st.battery,
                "payload": st.payload, "payload_capacity": st.payload_capacity,
                "status": getattr(brain, "status_text", "") if brain else "",
                "brain": getattr(type(brain), "_registry_name", type(brain).__name__) if brain else "",
                "task": _task_str(q[0]) if q else "", "collided": bool(st.collided),
            })
        f = self.env.fruits
        tl = getattr(self.coordinator, "task_list", None)
        return {
            "t": self.t, "step": self.step_count, "wall_fps": self._fps,
            "robots": robots,
            "fruit": {"pos": f.pos, "state": f.state, "ripeness": f.ripeness, "radius": f.radius,
                      "bruise": f.bruise},
            "geometry_version": int(getattr(self.env.geometry, "version", 0)),
            "belief": {"est_pos": self.belief.est_pos, "status": self.belief.status},
            "tasks": tl() if tl else [],
            "events": list(self._recent),
            "metrics": self.metrics(),
            "brain_traces": {rid: list(getattr(b, "trace", [])[-20:]) for rid, b in self.brains.items()},
        }

    def metrics(self) -> dict:
        """Harvest KPIs (deterministic given config+seed, except the 'perf' entry).

        harvested = IN_BIN + DAMAGED fruit (ground truth); harvested_good = IN_BIN;
        harvest_rate_per_hour = harvested / t * 3600; pick_success_rate =
        fruit_picked / (fruit_picked + pick failures) from brain events;
        cycle_time_s = harvester robot-seconds / harvested (fleet) and per robot
        (last_pick - first_pick) / (picks - 1); detection precision / recall from
        the belief vs ground truth; belief_coverage = fraction of trees with >= 1
        confirmed track; energy_per_fruit_j = total energy / harvested;
        idle_frac = fraction of robot-time with an empty task queue."""
        if self._metrics_cache[0] == self.step_count:
            return self._metrics_cache[1]
        env = self.env
        hs = env.harvest_summary()
        st = env.fruits.state
        harvested = int(hs["in_bin"] + hs["damaged"])
        t = self.t
        acc = self._acc
        n = len(self.robots)
        picked = int(acc["picked"].sum())
        failed = int(acc["pick_failed"].sum() + acc["lost"].sum())
        energy = np.array([float(r.state.energy_used_j) for r in self.robots]) if n else np.zeros(0)
        dist = np.array([float(r.state.distance_travelled) for r in self.robots]) if n else np.zeros(0)
        harvesters = [i for i, r in enumerate(self.robots) if "harvest" in r.spec.capabilities]
        det = self.belief.detection_metrics(int(st.size))
        trees = self.prior_map.get("trees") or []
        cm = self.belief.confirmed_mask()
        covered = len(set(self.belief.tree_id[cm].tolist()) - {-1})
        per_robot = {}
        for i, r in enumerate(self.robots):
            pk = int(acc["picked"][i])
            span = acc["last_pick_t"][i] - acc["first_pick_t"][i]
            per_robot[r.id] = {
                "kind": r.kind, "robot_type": self._entries[r.id]["robot"],
                "brain": getattr(type(self.brains[r.id]), "_registry_name", ""),
                "picked": pk, "pick_failed": int(acc["pick_failed"][i]), "lost": int(acc["lost"][i]),
                "tasks_done": int(acc["tasks_done"][i]), "tasks_failed": int(acc["tasks_failed"][i]),
                "distance_m": float(dist[i]), "energy_j": float(energy[i]),
                "battery": float(self.robots[i].state.battery),
                "idle_frac": float(acc["idle_s"][i] / t) if t > 0 else 0.0,
                "collisions": int(acc["collisions"][i]),
                "cycle_time_s": float(span / (pk - 1)) if pk > 1 else None,
            }
        m = {
            "t": t, "steps": self.step_count, "seed": self.seed,
            "fruit_total": int(hs["total"]), "on_tree": int(hs["on_tree"]),
            "harvested": harvested, "harvested_good": int(hs["in_bin"]),
            "dropped": int(hs["dropped"]), "damaged": int(hs["damaged"]), "held": int(hs["held"]),
            "harvest_rate_per_hour": harvested / t * 3600.0 if t > 0 else 0.0,
            "picks_reported": picked, "pick_failures": failed,
            "pick_success_rate": picked / (picked + failed) if picked + failed else None,
            "cycle_time_s": (len(harvesters) * t / harvested) if harvested else None,
            "detection_precision": det["precision"], "detection_recall": det["recall"],
            "belief_tracks": det["tracks"], "belief_confirmed": det["confirmed"],
            "belief_duplicates": det["duplicates"], "belief_false_positive": det["false_positive"],
            "belief_coverage": covered / len(trees) if trees else 0.0,
            "energy_j": float(energy.sum()), "energy_per_fruit_j": float(energy.sum()) / harvested
            if harvested else None,
            "distance_m": float(dist.sum()),
            "idle_frac": float(acc["idle_s"].sum() / (n * t)) if n and t > 0 else 0.0,
            "collisions": int(acc["collisions"].sum()),
            "robot_robot_collisions": int(acc["robot_robot_collisions"]),
            "tasks": {k: dict(v) for k, v in getattr(self.coordinator, "stats", {}).items()
                      if isinstance(v, dict)},
            "world_events": dict(acc["world_events"]),
            "brain_events": dict(acc["brain_events"]),
            "per_robot": per_robot,
            "perf": self.perf(),
        }
        self._metrics_cache = (self.step_count, m)
        return m

    def perf(self) -> dict:
        wall = time.perf_counter() - self._wall0
        p = {"wall_time_s": wall, "rt_factor": self.t / wall if wall > 0 else 0.0,
             "wall_fps": self._fps}
        if self._prof is not None:
            p["profile_ms"] = self._prof.stats()
        return p

    def close(self) -> str | None:
        """Finish recording (returns run dir), close brains and bus. Idempotent."""
        if self._closed:
            return getattr(self.recorder, "run_dir", None)
        self._closed = True
        out = None
        if self.recorder is not None:
            out = self.recorder.close(self)
        for b in self.brains.values():
            try:
                b.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            self.bus.close()
        except Exception:  # noqa: BLE001
            pass
        return out

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _cmd_est_to_true(cmd, pose_est: Pose, pose_true: Pose):
    """Brains work in their ESTIMATED map frame (obs.pose_est, obs.ee_pos and
    detections are all expressed with the estimated pose). Arm targets are
    executed relative to the robot base, so a world-frame ``ee_target`` /
    ``pull_dir`` computed by the brain is mapped est-world -> base -> true-world:
    p_true = T_true T_est^-1 p_est (the inverse of the obs.ee_pos mapping).
    With a perfect estimate this is the identity. Returns the brain's command
    unchanged or a shallow copy (the recorder keeps the brain-frame command)."""
    if cmd.ee_target is None and cmd.pull_dir is None:
        return cmd
    if pose_est is None or (np.allclose(pose_est.position, pose_true.position, atol=1e-9)
                            and abs(pose_est.yaw - pose_true.yaw) < 1e-9
                            and abs(pose_est.roll - pose_true.roll) < 1e-9
                            and abs(pose_est.pitch - pose_true.pitch) < 1e-9):
        return cmd
    cmd = dataclasses.replace(cmd)
    if cmd.ee_target is not None:
        rel = pose_est.inverse_transform_point(np.asarray(cmd.ee_target, float))
        cmd.ee_target = pose_true.transform_point(rel)
    if cmd.pull_dir is not None:
        R = pose_true.rotation_matrix() @ pose_est.rotation_matrix().T
        cmd.pull_dir = R @ np.asarray(cmd.pull_dir, float)
    return cmd


def _last_pick(robot):
    """Robot's last pick outcome if the robots team exposes it (state.last_pick /
    robot.last_pick / robot.last_pick_outcome); None otherwise."""
    lp = getattr(robot.state, "last_pick", None)
    if lp is None:
        lp = getattr(robot, "last_pick", None)
    if lp is None:
        lp = getattr(robot, "last_pick_outcome", None)
    return lp


def _task_str(task) -> str:
    s = f"{task.kind}#{task.id}"
    if task.tree_id >= 0:
        s += f" tree {task.tree_id}{'+' if task.side > 0 else '-' if task.side < 0 else ''}"
    if task.fruit_ids:
        s += f" ({len(task.fruit_ids)} fruit)"
    return s


_DET = []


def _detections_type():
    if not _DET:
        try:
            from agsim.sensors.msgs import DetectionsMsg
            _DET.append(DetectionsMsg)
        except ImportError:  # pragma: no cover
            _DET.append(None)
    return _DET[0]


def fruit_conservation_ok(env) -> bool:
    """Invariant: every fruit is in exactly one valid FruitState."""
    st = env.fruits.state
    valid = np.isin(st, [int(s) for s in FruitState])
    return bool(valid.all())
