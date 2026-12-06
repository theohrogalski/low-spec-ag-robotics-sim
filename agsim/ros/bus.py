"""``RosBus``: the AgSim ``Bus`` on real ROS 2 topics (registered as bus "ros").

Semantics (same as ``LocalBus`` plus ROS):

* ``publish(topic, msg)``: delivers ``msg`` (the Python object, zero-copy) to
  local subscribers immediately, stores it for ``latest``, and - subject to
  the per-topic rate limit and only if some ROS subscriber exists
  (``skip_unsubscribed``) - converts it (``agsim.ros.convert``) and publishes it
  on ROS. Publishers are created lazily with the type from ``agsim.ros.topics``
  or, if unmatched, from the Python object type. Frame ids of messages on
  ``/<rid>/...`` topics are prefixed ``<rid>/`` on the wire (``map``/``world``
  stay global) and stripped again on receipt.
* ``subscribe(topic, cb, msg_type=None)``: ``cb(topic, obj)`` gets Python
  dataclasses. Local publications are delivered directly; ROS messages are
  delivered only for topics this bus does not itself publish (no echo). The ROS
  type comes from ``msg_type`` (ROS class), the topic table, or the ROS graph
  (pending until a publisher appears). ``"prefix/*"`` subscribes to every
  existing and future topic with that prefix.
* ``spin_once()``: non-blocking; processes queued ROS callbacks (at most every
  ``spin_period`` wall seconds) and, if a sim is attached, publishes the
  periodic streams below.
* ``attach(sim)``: (call once after the Simulation is built) publishes
  ``/<rid>/robot_description`` (URDF text, latched), ``/<rid>/robot_info``,
  subscribes ``/<rid>/estop``. Then on each ``spin_once``:
  ``/clock`` (clock_hz), ``/tf`` (tf_hz: ``map -> <rid>/odom -> <rid>/base_link``
  + every URDF link ``<rid>/base_link -> <rid>/<link>``), ``/tf_static`` (sensor
  mount frames not present in link_tf), ``/fleet/status`` (status_hz, TRUE poses
  for the safety monitor), ``/fleet/metrics``, ``/fleet/fruit_map``,
  ``/fleet/tasks``, ``/world/fruit_events`` and rviz markers ``/viz/*`` (viz_hz).
* e-stop: ``latest('/<rid>/estop', False)`` / ``estopped(rid)`` -> bool, set by
  the safety monitor. The Simulation (runtime team) should force
  ``Command.stop = True`` while it is True (``agsim_ros sim_node`` does this
  itself by wrapping ``robot.apply_command``; see ``install_estop_guard``).

Rates are in *sim* seconds (``rate_limits``: {fnmatch pattern: hz}), each
also capped in wall time by ``max_wall_hz`` (so a 10x-real-time sim doesn't
flood rviz). ``hz <= 0`` disables the stream.

Config (all optional)::

    bus: {type: ros, node_name: agsim_sim, domain_id: null,
          rate_limits: {"/*/camera/*": 10}, skip_unsubscribed: true,
          clock_hz: 100, tf_hz: 30, status_hz: 50, metrics_hz: 1, belief_hz: 1,
          tasks_hz: 2, events: true, viz_hz: 2, viz_fruit: true,
          max_wall_hz: {tf: 30, status: 100, clock: 200, viz: 2},
          spin_period: 0.02, frame_prefix: true, camera_info: true,
          robot_description: true}
"""
from __future__ import annotations

import fnmatch
import json
import os
import time
from collections import defaultdict
from typing import Any, Callable

import numpy as np

from agsim.core.bus import Bus
from agsim.core.registry import register
from agsim.ros import ensure_interfaces

ensure_interfaces()

import rclpy  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from sensor_msgs.msg import Image  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402
from agsim_interfaces.msg import FleetMetrics, FleetStatus, FruitBelief, TaskArray  # noqa: E402

from agsim.ros import convert as C  # noqa: E402
from agsim.sensors.msgs import DetectionsMsg  # noqa: E402
from agsim.ros import topics as T  # noqa: E402

GLOBAL_FRAMES = {"map", "world", "earth", ""}

_DEFAULTS = dict(node_name="agsim_sim", domain_id=None, rate_limits={}, skip_unsubscribed=True,
                 clock_hz=100.0, tf_hz=30.0, status_hz=50.0, metrics_hz=1.0, belief_hz=1.0,
                 tasks_hz=2.0, events=True, viz_hz=2.0, viz_fruit=True,
                 max_wall_hz={"tf": 30.0, "status": 100.0, "clock": 200.0, "viz": 2.0,
                              "metrics": 5.0, "belief": 2.0, "tasks": 10.0},
                 spin_period=0.02, frame_prefix=True, camera_info=True,
                 robot_description=True, graph_poll=1.0, max_callbacks=200)


class _Gate:
    """Rate gate in sim time with an extra wall-time cap."""
    __slots__ = ("period", "wall_period", "last_t", "last_w")

    def __init__(self, hz: float, wall_hz: float | None = None):
        self.period = 1.0 / hz if hz and hz > 0 else None
        self.wall_period = 1.0 / wall_hz if wall_hz and wall_hz > 0 else 0.0
        self.last_t = -1e18
        self.last_w = -1e18

    def due(self, t: float, now_w: float | None = None) -> bool:
        if self.period is None:
            return False
        if t - self.last_t + 1e-9 < self.period and t >= self.last_t:
            return False
        if self.wall_period:
            now_w = time.perf_counter() if now_w is None else now_w
            if now_w - self.last_w < self.wall_period:
                return False
            self.last_w = now_w
        self.last_t = t
        return True


@register("bus", "ros")
class RosBus(Bus):
    def __init__(self, cfg: dict | None = None, node: Node | None = None):
        c = dict(_DEFAULTS)
        c.update({k: v for k, v in (cfg or {}).items() if k != "type"})
        mw = dict(_DEFAULTS["max_wall_hz"])
        mw.update((cfg or {}).get("max_wall_hz", {}) or {})
        c["max_wall_hz"] = mw
        self.cfg = c
        self._own_context = False
        if node is None:
            if not rclpy.ok():
                kw = {}
                if c["domain_id"] is not None:
                    kw["domain_id"] = int(c["domain_id"])
                rclpy.init(**kw)
                self._own_context = True
            node = Node(c["node_name"])
            self._own_node = True
        else:
            self._own_node = False
        self.node = node
        self.executor = SingleThreadedExecutor(context=node.context)
        self.executor.add_node(node)

        self._pubs: dict[str, Any] = {}            # topic -> (publisher, ros type)
        self._info_pubs: dict[str, Any] = {}       # image topic -> CameraInfo publisher
        self._subs: dict[str, list[Callable]] = defaultdict(list)
        self._wild: list[tuple[str, Callable]] = []
        self._ros_subs: dict[str, Any] = {}
        self._pending: dict[str, type | None] = {}  # topic -> explicit type (None = discover)
        self._latest: dict[str, Any] = {}
        self.counts: dict[str, int] = defaultdict(int)        # local publish count
        self.ros_pub_counts: dict[str, int] = defaultdict(int)
        self.ros_rx_counts: dict[str, int] = defaultdict(int)
        self.rx_stamp: dict[str, float] = {}       # topic -> header stamp of last ROS receipt
        self._gates: dict[str, _Gate] = {}
        self._rate_rules = [(p, float(hz)) for p, hz in (c["rate_limits"] or {}).items()]
        self._ncb = 0
        self._last_spin_w = -1e18
        self._last_graph_w = -1e18
        self._warned: set = set()
        self.t = 0.0
        self.sim = None
        self._estop: dict[str, bool] = {}
        mw = c["max_wall_hz"]
        self._g = {k: _Gate(c[f"{k}_hz"], mw.get(k)) for k in
                   ("clock", "tf", "status", "metrics", "belief", "tasks", "viz")}
        self._static_sent: set = set()
        self._dets: dict[str, Any] = {}
        self._events_seen: list[int] = []
        self._events_seen_set: set = set()

    # ------------------------------------------------------------ Bus API
    def publish(self, topic: str, msg: Any) -> None:
        if type(msg) is DetectionsMsg:
            self._dets[topic] = msg              # for /viz/detections
        self._latest[topic] = msg
        self.counts[topic] += 1
        for cb in self._subs.get(topic, ()):
            cb(topic, msg)
        for prefix, cb in self._wild:
            if topic.startswith(prefix):
                cb(topic, msg)
        self._ros_publish(topic, msg)

    def subscribe(self, topic: str, cb: Callable[[str, Any], None], msg_type: type | None = None) -> None:
        if topic.endswith("*"):
            self._wild.append((topic[:-1], cb))
            self._poll_graph(force=True)
            return
        self._subs[topic].append(cb)
        self._ensure_ros_sub(topic, msg_type)

    def latest(self, topic: str, default=None):
        return self._latest.get(topic, default)

    def topics(self) -> list[str]:
        return sorted(self._latest)

    def spin_once(self, force: bool = False) -> int:
        """Process ROS traffic (non-blocking). Returns the number of callbacks run."""
        now = time.perf_counter()
        if self.sim is not None:
            self._periodic(float(getattr(self.sim, "t", self.t)), now)
        if not force and now - self._last_spin_w < self.cfg["spin_period"]:
            return 0
        self._last_spin_w = now
        if now - self._last_graph_w > self.cfg["graph_poll"]:
            self._poll_graph()
        start = self._ncb
        for _ in range(int(self.cfg["max_callbacks"])):
            before = self._ncb
            self.executor.spin_once(timeout_sec=0.0)
            if self._ncb == before:
                break
        return self._ncb - start

    def spin_for(self, seconds: float) -> None:
        """Blocking helper (tests/tools): process callbacks for ``seconds`` wall time."""
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            self.executor.spin_once(timeout_sec=min(0.01, max(0.0, end - time.perf_counter())))

    def close(self) -> None:
        try:
            self.executor.remove_node(self.node)
            self.executor.shutdown(timeout_sec=0.1)
        except Exception:
            pass
        if self._own_node:
            try:
                self.node.destroy_node()
            except Exception:
                pass
        if self._own_context and rclpy.ok():
            rclpy.shutdown()
            self._own_context = False

    # ------------------------------------------------------------ e-stop
    def estopped(self, robot_id: str) -> bool:
        return bool(self._estop.get(robot_id, False))

    def watch_estop(self, robot_id: str) -> None:
        topic = f"/{robot_id}/estop"

        def _cb(_t, v, rid=robot_id):
            self._estop[rid] = bool(v)
        self.subscribe(topic, _cb)

    # ------------------------------------------------------------ ROS plumbing
    def set_time(self, t: float) -> None:
        self.t = float(t)

    def _rate_ok(self, topic: str, stamp: float) -> bool:
        g = self._gates.get(topic)
        if g is None:
            hz = None
            for pat, h in self._rate_rules:
                if fnmatch.fnmatchcase(topic, pat):
                    hz = h
                    break
            g = self._gates[topic] = _Gate(hz) if hz is not None else False
        if g is False:
            return True
        return g.due(stamp)

    def _publisher(self, topic: str, obj) -> tuple | None:
        p = self._pubs.get(topic)
        if p is not None:
            return p
        hit = T.lookup(topic)
        rt = C.ros_type_for(obj)
        if rt is None:
            if topic not in self._warned:
                self._warned.add(topic)
                self.node.get_logger().warning(f"no ROS type for {topic} ({type(obj).__name__}); local only")
            self._pubs[topic] = (None, None)
            return self._pubs[topic]
        if hit is not None and hit[0] is not rt and topic not in self._warned:
            self._warned.add(topic)
            self.node.get_logger().info(f"{topic}: object type {rt.__name__} overrides table type {hit[0].__name__}")
        pub = self.node.create_publisher(rt, topic, T.qos_for(topic, rt))
        self._pubs[topic] = (pub, rt)
        if rt is Image and self.cfg["camera_info"]:
            from sensor_msgs.msg import CameraInfo
            self._info_pubs[topic] = self.node.create_publisher(
                CameraInfo, topic + "/camera_info", T.SENSOR_QOS)
        return self._pubs[topic]

    def _ros_publish(self, topic: str, obj) -> None:
        pub, rt = self._publisher(topic, obj)
        if pub is None:
            return
        if self.cfg["skip_unsubscribed"] and pub.get_subscription_count() == 0:
            return
        hdr = getattr(obj, "header", None)
        stamp = hdr.stamp if hdr is not None else self.t
        if not self._rate_ok(topic, stamp):
            return
        try:
            m = C.to_ros(obj, stamp=self.t)
        except Exception as e:  # never kill the sim for a bridge problem
            key = ("conv", topic)
            if key not in self._warned:
                self._warned.add(key)
                self.node.get_logger().error(f"convert {topic}: {e!r}")
            return
        rid = T.robot_of(topic) if self.cfg["frame_prefix"] else None
        if rid:
            self._prefix(m, rid)
        pub.publish(m)
        self.ros_pub_counts[topic] += 1
        ip = self._info_pubs.get(topic)
        if ip is not None and hasattr(obj, "K"):
            info = C.camera_info_to_ros(obj)
            info.header = m.header
            ip.publish(info)

    @staticmethod
    def _prefix(m, rid: str) -> None:
        h = getattr(m, "header", None)
        if h is not None and "/" not in h.frame_id and h.frame_id not in GLOBAL_FRAMES:
            h.frame_id = f"{rid}/{h.frame_id}"
        cf = getattr(m, "child_frame_id", None)
        if cf and "/" not in cf and cf not in GLOBAL_FRAMES:
            m.child_frame_id = f"{rid}/{cf}"

    @staticmethod
    def _unprefix(obj, rid: str) -> None:
        h = getattr(obj, "header", None)
        pre = rid + "/"
        if h is not None and isinstance(getattr(h, "frame_id", None), str) and h.frame_id.startswith(pre):
            h.frame_id = h.frame_id[len(pre):]
        cf = getattr(obj, "child_frame_id", None)
        if isinstance(cf, str) and cf.startswith(pre):
            obj.child_frame_id = cf[len(pre):]

    def _ensure_ros_sub(self, topic: str, msg_type: type | None = None) -> None:
        if topic in self._ros_subs:
            return
        rt = msg_type
        if rt is None:
            hit = T.lookup(topic)
            rt = hit[0] if hit else None
        if rt is None:
            rt = self._graph_type(topic)
        if rt is None:
            self._pending[topic] = None
            return
        self._pending.pop(topic, None)
        cam_info = {}

        if rt is Image:
            from sensor_msgs.msg import CameraInfo

            def _info_cb(m, _c=cam_info):
                _c["K"] = np.asarray(m.k, dtype=np.float64).reshape(3, 3)
            self._ros_subs[topic + "/camera_info#"] = self.node.create_subscription(
                CameraInfo, topic + "/camera_info", _info_cb, T.SENSOR_QOS)

        rid = T.robot_of(topic) if self.cfg["frame_prefix"] else None

        def _cb(m, topic=topic, rid=rid, cam_info=cam_info):
            self._ncb += 1
            if topic in self._pubs:      # we publish this topic ourselves: no echo
                return
            self.ros_rx_counts[topic] += 1
            h = getattr(m, "header", None)
            if h is not None:
                self.rx_stamp[topic] = h.stamp.sec + h.stamp.nanosec * 1e-9
            try:
                obj = C.image_from_ros(m, K=cam_info.get("K")) if isinstance(m, Image) else C.from_ros(m)
            except Exception as e:
                key = ("rx", topic)
                if key not in self._warned:
                    self._warned.add(key)
                    self.node.get_logger().error(f"convert-in {topic}: {e!r}")
                return
            if rid:
                self._unprefix(obj, rid)
            self._latest[topic] = obj
            for cb in self._subs.get(topic, ()):
                cb(topic, obj)
            for prefix, cb in self._wild:
                if topic.startswith(prefix):
                    cb(topic, obj)

        self._ros_subs[topic] = self.node.create_subscription(rt, topic, _cb, T.qos_for(topic, rt))

    def _graph_type(self, topic: str) -> type | None:
        for name, types in self.node.get_topic_names_and_types():
            if name == topic and types:
                try:
                    return T.type_from_name(types[0])
                except Exception:
                    return None
        return None

    def _poll_graph(self, force: bool = False) -> None:
        self._last_graph_w = time.perf_counter()
        if not self._pending and not self._wild:
            return
        names = dict(self.node.get_topic_names_and_types())
        for topic in list(self._pending):
            if topic in names:
                self._ensure_ros_sub(topic, T.type_from_name(names[topic][0]))
        for prefix, _cb in self._wild:
            for name, types in names.items():
                if name.startswith(prefix) and name not in self._ros_subs and name not in self._pubs \
                        and not name.endswith("/camera_info"):
                    try:
                        self._ensure_ros_sub(name, T.type_from_name(types[0]))
                    except Exception:
                        pass

    def _raw_pub(self, topic: str, rt: type, qos=None):
        p = self._pubs.get(topic)
        if p is None or p[0] is None:
            pub = self.node.create_publisher(rt, topic, qos or T.qos_for(topic, rt))
            p = self._pubs[topic] = (pub, rt)
        return p[0]

    def publish_ros(self, topic: str, ros_msg, qos=None) -> None:
        """Publish an already-converted ROS message (no local delivery)."""
        self._raw_pub(topic, type(ros_msg), qos).publish(ros_msg)
        self.ros_pub_counts[topic] += 1

    # ------------------------------------------------------------ sim attachment
    def attach(self, sim) -> None:
        """Bind to a Simulation: static topics + periodic streams on spin_once."""
        self.sim = sim
        from std_msgs.msg import String
        for r in getattr(sim, "robots", []):
            rid = r.id
            self.watch_estop(rid)
            spec = getattr(r, "spec", None)
            if self.cfg["robot_description"] and spec is not None and getattr(spec, "urdf_path", ""):
                try:
                    with open(spec.urdf_path) as f:
                        urdf = f.read()
                    self.publish_ros(f"/{rid}/robot_description", String(data=urdf), T.LATCHED_QOS)
                except OSError as e:
                    self.node.get_logger().warning(f"robot_description {rid}: {e}")
            self.publish_ros(f"/{rid}/robot_info", String(data=C.dumps(robot_info(r))), T.LATCHED_QOS)
        self._static_sent.clear()

    def _wanted(self, topic: str, rt: type, qos=None) -> bool:
        """False when skip_unsubscribed and nobody listens on ``topic`` (the publisher is created
        so that late subscribers are discovered). Saves building periodic messages for nobody."""
        if not self.cfg["skip_unsubscribed"]:
            return True
        return self._raw_pub(topic, rt, qos).get_subscription_count() > 0

    def _viz_wanted(self) -> bool:
        from visualization_msgs.msg import MarkerArray
        return any([self._wanted(f"/viz/{n}", MarkerArray) for n in ("robots", "fruit", "tasks", "detections")])

    def _periodic(self, t: float, now_w: float) -> None:
        self.t = t
        sim = self.sim
        g = self._g
        if g["clock"].due(t, now_w):
            self.publish_ros("/clock", C.clock_to_ros(t), T.CLOCK_QOS)
        want_tf = g["tf"].due(t, now_w) and (self._wanted("/tf", TFMessage, T.TF_QOS)
                                            or len(self._static_sent) < len(getattr(sim, "robots", [])))
        want_status = g["status"].due(t, now_w) and self._wanted("/fleet/status", FleetStatus)
        if want_tf or want_status:
            robots = robot_dicts(sim, self)
            if want_tf:
                self._publish_tf(t, robots)
            if want_status:
                self.publish_ros("/fleet/status", C.fleet_status_to_ros(robots, t))
        if g["metrics"].due(t, now_w) and hasattr(sim, "metrics") and self._wanted("/fleet/metrics", FleetMetrics):
            try:
                self.publish_ros("/fleet/metrics", C.metrics_to_ros(sim.metrics(), t))
            except Exception as e:
                self._warn_once("metrics", e)
        if (g["belief"].due(t, now_w) and getattr(sim, "belief", None) is not None
                and self._wanted("/fleet/fruit_map", FruitBelief)):
            try:
                self.publish_ros("/fleet/fruit_map", C.belief_to_ros(sim.belief, t))
            except Exception as e:
                self._warn_once("belief", e)
        if g["tasks"].due(t, now_w) and self._wanted("/fleet/tasks", TaskArray):
            tq = task_queues(sim)
            if tq is not None:
                self.publish_ros("/fleet/tasks", C.tasks_to_ros(tq, t))
        if self.cfg["events"]:
            self._publish_events(t)
        if g["viz"].due(t, now_w) and self._viz_wanted():
            try:
                from agsim.ros import viz
                for topic, ma in viz.markers(sim, t, fruit=self.cfg["viz_fruit"]).items():
                    self.publish_ros(topic, ma)
                if self._dets:
                    self.publish_ros("/viz/detections", viz.detection_markers(self._dets.values(), t))
            except Exception as e:
                self._warn_once("viz", e)

    def _warn_once(self, key, e) -> None:
        if key not in self._warned:
            self._warned.add(key)
            self.node.get_logger().warning(f"{key}: {e!r}")

    def _publish_tf(self, t: float, robots: list[dict]) -> None:
        tfs = []
        static = []
        for r in robots:
            rid = r["id"]
            T_true = C.pose_to_matrix(r["pose"])
            T_est = C.pose_to_matrix(r.get("pose_est", r["pose"]))
            T_map_odom = T_true @ np.linalg.inv(T_est)
            tfs.append(C.transform_to_ros(T_map_odom, "map", f"{rid}/odom", t))
            tfs.append(C.transform_to_ros(T_est, f"{rid}/odom", f"{rid}/base_link", t))
            link_tf = r.get("link_tf") or {}
            inv_base = np.linalg.inv(T_true)
            for link, Tw in link_tf.items():
                if link == "base_link":
                    continue
                tfs.append(C.transform_to_ros(inv_base @ np.asarray(Tw), f"{rid}/base_link",
                                              f"{rid}/{link}", t))
            if rid not in self._static_sent:
                self._static_sent.add(rid)
                for frame, (xyz, rpy) in (r.get("sensor_frames") or {}).items():
                    if frame in link_tf or frame == "base_link":
                        continue
                    Tm = C.pose_to_matrix(list(xyz) + list(rpy))
                    static.append(C.transform_to_ros(Tm, f"{rid}/base_link", f"{rid}/{frame}", t))
        if tfs:
            self.publish_ros("/tf", TFMessage(transforms=tfs), T.TF_QOS)
        if static:
            self._static_tfs = getattr(self, "_static_tfs", []) + static
            self.publish_ros("/tf_static", TFMessage(transforms=self._static_tfs), T.TF_STATIC_QOS)

    def _publish_events(self, t: float) -> None:
        sim = self.sim
        evs = getattr(sim, "_recent", None)       # runtime Simulation: deque of recent events
        if evs is None:
            evs = getattr(getattr(sim, "env", None), "events", None)
        if not evs:
            return
        for e in list(evs)[-100:]:
            k = id(e)
            if k in self._events_seen_set:
                continue
            self._events_seen_set.add(k)
            self._events_seen.append(k)
            try:
                self.publish_ros("/world/fruit_events", C.event_to_ros(e, t))
            except Exception as ex:
                self._warn_once("events", ex)
        if len(self._events_seen) > 1000:
            drop = self._events_seen[:500]
            self._events_seen = self._events_seen[500:]
            self._events_seen_set.difference_update(drop)


# ---------------------------------------------------------------- sim adapters
def robot_info(r) -> dict:
    """Static info of a robot for /<rid>/robot_info (JSON)."""
    spec = getattr(r, "spec", None)
    sensors = {}
    for name, s in (getattr(r, "sensors", {}) or {}).items():
        mt = getattr(s, "msg_type", None)
        sensors[name] = {"topic": f"/{r.id}/{getattr(s, 'topic_suffix', name)}",
                         "msg_type": getattr(mt, "__name__", ""),
                         "rate_hz": getattr(s, "rate_hz", 0.0)}
    return {"id": r.id, "index": getattr(r, "index", 0),
            "kind": getattr(spec, "kind", ""), "robot_type": getattr(type(r), "_registry_name", ""),
            "urdf_path": getattr(spec, "urdf_path", ""), "sensors": sensors,
            "capabilities": sorted(getattr(spec, "capabilities", []) or []),
            "max_speed": getattr(spec, "max_speed", 0.0),
            "footprint": list(getattr(spec, "footprint", (0, 0)))}


def _robot_height(r) -> float:
    spec = getattr(r, "spec", None)
    p = getattr(spec, "params", {}) or {}
    return float(p.get("height", 0.4 if getattr(spec, "kind", "") == "drone" else 1.0))


def _est_attr(est, *names):
    for n in names:
        v = getattr(est, n, None)
        if v is not None:
            return v() if callable(v) else v
    return None


def estimator_readout(est):
    """(pose_est, cov, twist_est) from a sensors-team ``Estimator`` (``pose_est``/``cov``/
    ``twist_est`` properties) or any duck-typed estimator exposing ``pose``/``twist``.
    ``pose_est`` is tried FIRST: the ES-EKF has no ``pose`` attribute, and reading the robot's
    true pose instead would publish ground truth as the estimate."""
    pose_est = _est_attr(est, "pose_est", "pose", "estimate")
    if isinstance(pose_est, tuple):
        pose_est = pose_est[0]
    cov = _est_attr(est, "cov", "pose_cov")
    twist_est = _est_attr(est, "twist_est", "twist")
    return pose_est, cov, twist_est


def robot_dicts(sim, bus: RosBus | None = None) -> list[dict]:
    """Per-robot dicts (snapshot-schema subset) straight from robot objects - cheaper than
    ``sim.snapshot()`` - plus safety geometry and e-stop state."""
    out = []
    ests = getattr(sim, "estimators", {}) or {}
    adapters = getattr(sim, "_est", {}) or {}     # runtime Simulation estimator adapters
    brains = getattr(sim, "brains", {}) or {}
    for r in getattr(sim, "robots", []):
        st = r.state
        pose = st.pose
        ad = adapters.get(r.id)
        est = ests.get(r.id)
        pose_est, cov, twist_est = None, None, None
        try:
            if ad is not None:
                pose_est = ad.pose(r)
                cov = ad.cov() if callable(getattr(ad, "cov", None)) else None
                twist_est = ad.twist(r) if callable(getattr(ad, "twist", None)) else None
            elif est is not None:
                pose_est, cov, twist_est = estimator_readout(est)
        except Exception:
            pose_est = None
        if pose_est is None:
            pose_est = pose
        if twist_est is None:
            twist_est = st.twist
        try:
            link_tf = r.link_transforms()
        except Exception:
            link_tf = {}
        brain = brains.get(r.id)
        spec = r.spec
        out.append({
            "id": r.id, "kind": spec.kind, "index": r.index,
            "robot_type": getattr(type(r), "_registry_name", ""),
            "pose": pose, "pose_est": pose_est, "twist_est": twist_est,
            "pose_cov": cov if (cov is not None and np.asarray(cov).size == 36) else None,
            "twist": st.twist, "link_tf": link_tf, "joint_pos": st.joint_pos, "ee_pos": st.ee_pos,
            "tool_state": st.tool_state, "held_fruit": st.held_fruit, "battery": st.battery,
            "payload": st.payload, "payload_capacity": st.payload_capacity,
            "status": getattr(brain, "status_text", st.status) if brain is not None else st.status,
            "brain": getattr(type(brain), "_registry_name", type(brain).__name__) if brain else "",
            "collided": st.collided,
            "estopped": bus.estopped(r.id) if bus is not None else False,
            "footprint_radius": r.footprint_radius(), "height": _robot_height(r),
            "max_speed": spec.max_speed, "sensor_frames": spec.sensor_frames,
        })
    return out


def task_queues(sim):
    """Current per-robot task queues if the Simulation exposes them (``task_queues`` /
    ``tasks`` dict[str, list[Task]]), else the snapshot-style task list."""
    for name in ("task_queues", "tasks"):
        tq = getattr(sim, name, None)
        if isinstance(tq, dict):
            return tq
    return None


def make_ros_bus(cfg: dict | None = None, **kw) -> RosBus:
    return RosBus(cfg or {}, **kw)


def domain_from_env(default: int = 0) -> int:
    return int(os.environ.get("ROS_DOMAIN_ID", default))


__all__ = ["RosBus", "robot_dicts", "estimator_readout", "robot_info", "task_queues", "json"]
