"""rviz2 MarkerArrays built from a Simulation (published by ``RosBus`` at ``viz_hz``).

/viz/belief   SPHERE_LIST: fleet belief, colour by BeliefStatus
/viz/tasks    ARROW + TEXT per task (robot -> target), colour per status
/viz/robots   TEXT label above each robot (id: brain status), red if e-stopped/collided
/viz/detections SPHERE_LIST: latest detections of every camera (colour = score)
/viz/fruit    SPHERE_LIST: ground-truth fruit coloured by FruitState (viz_fruit=true)
/viz/trees    CYLINDER per tree (if env.trees() gives positions), latched-ish (every viz tick)
"""
from __future__ import annotations

import numpy as np
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from agsim.ros import convert as C

BELIEF_COLORS = np.array([[0.8, 0.8, 0.2, 0.6], [1.0, 0.5, 0.0, 0.9], [0.2, 0.4, 1.0, 0.9],
                          [0.2, 0.9, 0.2, 0.9], [0.9, 0.1, 0.1, 0.9], [0.5, 0.5, 0.5, 0.5]])
FRUIT_COLORS = np.array([[0.85, 0.1, 0.1, 1.0], [1.0, 0.6, 0.0, 1.0], [1.0, 0.8, 0.0, 1.0],
                         [0.1, 0.8, 0.1, 1.0], [0.3, 0.2, 0.1, 1.0], [0.6, 0.0, 0.6, 1.0]])


def _points(arr: np.ndarray) -> list[Point]:
    return [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in np.asarray(arr, float)]


def _colors(rgba: np.ndarray) -> list[ColorRGBA]:
    return [ColorRGBA(r=float(a), g=float(b), b=float(c), a=float(d)) for a, b, c, d in rgba]


def _marker(ns: str, mid: int, mtype: int, t: float, frame: str = "map") -> Marker:
    m = Marker(ns=ns, id=mid, type=mtype, action=Marker.ADD)
    m.header.frame_id = frame
    m.header.stamp = C.stamp_to_time(t)
    m.pose.orientation.w = 1.0
    m.lifetime = Duration(sec=0)
    return m


def sphere_list(ns: str, pos: np.ndarray, colors: np.ndarray, scale: float, t: float) -> Marker:
    m = _marker(ns, 0, Marker.SPHERE_LIST, t)
    m.scale.x = m.scale.y = m.scale.z = float(scale)
    m.points = _points(pos)
    m.colors = _colors(colors)
    m.color.a = 1.0
    return m


def belief_markers(belief, t: float, max_n: int = 20000) -> MarkerArray:
    m = int(belief.m) if hasattr(belief, "m") else len(belief.est_pos)
    m = min(m, max_n)
    st = np.clip(np.asarray(belief.status[:m], dtype=int), 0, len(BELIEF_COLORS) - 1)
    return MarkerArray(markers=[sphere_list("belief", np.asarray(belief.est_pos)[:m],
                                            BELIEF_COLORS[st], 0.07, t)])


def detection_markers(msgs, t: float) -> MarkerArray:
    """Latest DetectionsMsg of every camera -> one SPHERE_LIST (colour = score, green high)."""
    pos, col = [], []
    for m in msgs:
        for d in m.detections:
            pos.append(np.asarray(d.position, float)[:3])
            s = float(np.clip(d.score, 0, 1))
            col.append((1.0 - s, s, 0.2, 0.9))
    if not pos:
        return MarkerArray(markers=[Marker(action=Marker.DELETEALL, ns="detections")])
    return MarkerArray(markers=[sphere_list("detections", np.array(pos), np.array(col), 0.1, t)])


def fruit_markers(fruit: dict, t: float, max_n: int = 20000) -> MarkerArray:
    pos = np.asarray(fruit["pos"])[:max_n]
    st = np.clip(np.asarray(fruit["state"])[:max_n].astype(int), 0, len(FRUIT_COLORS) - 1)
    return MarkerArray(markers=[sphere_list("fruit", pos, FRUIT_COLORS[st], 0.08, t)])


TASK_COLORS = {"open": (0.7, 0.7, 0.7), "assigned": (0.2, 0.5, 1.0), "active": (1.0, 0.8, 0.0),
               "done": (0.2, 0.9, 0.2), "failed": (1.0, 0.1, 0.1)}


def task_markers(tasks: dict, robots: dict, t: float) -> MarkerArray:
    out = [Marker(action=Marker.DELETEALL, ns="tasks")]
    i = 0
    for rid, lst in tasks.items():
        for task in lst[:5]:
            tgt = np.asarray(task.target, float).reshape(-1)[:3]
            col = TASK_COLORS.get(task.status, (1, 1, 1))
            if rid in robots:
                a = _marker("tasks", i, Marker.ARROW, t)
                i += 1
                a.points = _points([robots[rid], tgt])
                a.scale.x, a.scale.y, a.scale.z = 0.05, 0.15, 0.2
                a.color = ColorRGBA(r=col[0], g=col[1], b=col[2], a=0.8)
                out.append(a)
            tx = _marker("tasks", i, Marker.TEXT_VIEW_FACING, t)
            i += 1
            tx.pose.position = Point(x=float(tgt[0]), y=float(tgt[1]), z=float(tgt[2]) + 0.4)
            tx.scale.z = 0.25
            tx.color = ColorRGBA(r=col[0], g=col[1], b=col[2], a=1.0)
            tx.text = f"#{task.id} {task.kind} ({rid})"
            out.append(tx)
    return MarkerArray(markers=out)


def robot_labels(robots: list[dict], t: float) -> MarkerArray:
    out = []
    for i, r in enumerate(robots):
        p = C._pose6(r["pose"])
        m = _marker("robots", i, Marker.TEXT_VIEW_FACING, t)
        m.pose.position = Point(x=p[0], y=p[1], z=p[2] + 1.2)
        m.scale.z = 0.3
        bad = r.get("estopped") or r.get("collided")
        m.color = ColorRGBA(r=1.0, g=0.2 if bad else 1.0, b=0.2 if bad else 1.0, a=1.0)
        flag = " [ESTOP]" if r.get("estopped") else ""
        m.text = f"{r['id']}{flag}: {str(r.get('status', ''))[:40]}"
        out.append(m)
    return MarkerArray(markers=out)


def tree_markers(env, t: float) -> MarkerArray | None:
    try:
        trees = env.trees()
    except Exception:
        return None
    pos = None
    if isinstance(trees, dict):
        pos = trees.get("pos", trees.get("positions"))
    elif isinstance(trees, np.ndarray):
        pos = trees
    elif isinstance(trees, list) and trees and isinstance(trees[0], dict):
        k = "pos" if "pos" in trees[0] else ("position" if "position" in trees[0] else None)
        pos = np.array([tr[k] for tr in trees]) if k else None
    if pos is None:
        return None
    pos = np.asarray(pos, float).reshape(len(pos), -1)
    out = []
    for i, p in enumerate(pos):
        m = _marker("trees", i, Marker.CYLINDER, t)
        h = 3.0
        m.pose.position = Point(x=float(p[0]), y=float(p[1]), z=h / 2)
        m.scale.x = m.scale.y = 0.15
        m.scale.z = h
        m.color = ColorRGBA(r=0.45, g=0.3, b=0.15, a=1.0)
        out.append(m)
    return MarkerArray(markers=out)


def markers(sim, t: float, fruit: bool = True) -> dict[str, MarkerArray]:
    from agsim.ros.bus import robot_dicts, task_queues
    out: dict[str, MarkerArray] = {}
    bus = getattr(sim, "bus", None)
    robots = robot_dicts(sim, bus if hasattr(bus, "estopped") else None)
    out["/viz/robots"] = robot_labels(robots, t)
    b = getattr(sim, "belief", None)
    if b is not None:
        out["/viz/belief"] = belief_markers(b, t)
    tq = task_queues(sim)
    if tq:
        out["/viz/tasks"] = task_markers(tq, {r["id"]: C._pose6(r["pose"])[:3] for r in robots}, t)
    env = getattr(sim, "env", None)
    if fruit and env is not None:
        fr = getattr(env, "fruits", None)
        try:
            d = {"pos": fr.pos, "state": fr.state}
        except AttributeError:
            d = None
        if d is not None:
            out["/viz/fruit"] = fruit_markers(d, t)
    if env is not None:
        tm = tree_markers(env, t)
        if tm is not None:
            out["/viz/trees"] = tm
    return out
