"""Snapshot -> FrameScene (robot primitives, blobs, overlays). GL-free."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .glmath import rpy_matrix
from .scene import FrameScene, RobotVisualCache

F32 = np.float32

# belief marker colours by BeliefStatus (candidate, confirmed, assigned, picked, failed, rejected)
BELIEF_COLORS = np.array([
    (0.65, 0.65, 0.70, 0.55), (0.20, 0.85, 1.00, 0.90), (1.00, 0.72, 0.15, 0.95),
    (0.30, 0.95, 0.45, 0.85), (1.00, 0.30, 0.30, 0.95), (0.45, 0.45, 0.45, 0.35)], F32)


@dataclass
class OverlayFlags:
    belief: bool = True
    belief_confirmed: bool = False   # also show candidate/confirmed tracks (dense)
    tasks: bool = True
    paths: bool = True
    frustums: bool = True
    lidar: bool = True
    labels: bool = True
    shadows: bool = True


def kind_color(kind: str) -> tuple:
    return {"drone": (0.25, 0.70, 1.0), "tank": (0.45, 0.85, 0.45),
            "small_4w": (1.0, 0.78, 0.25), "large_4w": (1.0, 0.40, 0.40)}.get(kind, (0.8, 0.8, 0.8))


class FrameBuilder:
    def __init__(self, robots: list):
        self.robots = robots
        self.vis = RobotVisualCache(robots)

    def _line(self, out, p0, p1, color, width=2.0, dash=0.0):
        out.append((*p0, width, *p1, dash, *color))

    def build(self, snap: dict, flags: OverlayFlags, selected: int = -1, bus=None,
              ground_z: float = 0.0) -> FrameScene:
        fr = FrameScene(t=float(snap.get("t", 0.0)))
        f = snap.get("fruit") or {}
        if "pos" in f:
            fr.fruit_pos = f["pos"]
            fr.fruit_radius = f.get("radius")
            fr.fruit_ripeness = f.get("ripeness")
            fr.fruit_state = f.get("state")
            fr.fruit_bruise = f.get("bruise")
        rs = snap.get("robots") or []
        fr.prims = self.vis.build(rs, fr.t)
        blobs, lines, pts = [], [], []
        for i, r in enumerate(rs):
            p = np.asarray(r["pose"], float)
            fp = 0.6 if r.get("kind") == "drone" else 1.0
            if r.get("kind") == "large_4w":
                fp = 1.9
            h = max(p[2] - ground_z, 0.0)
            soft = 1.0 + h * 0.25
            if flags.shadows:
                blobs.append((p[0], p[1], fp * soft, fp * 0.75 * soft, 0.6 / soft, p[5], ground_z, 0))
            if i == selected:
                blobs.append((p[0], p[1], fp * 1.3, fp * 1.3, 1.0, 0.0, ground_z, 1))
            col = (*kind_color(r.get("kind", "")), 0.9)
            if flags.paths:
                path = r.get("path") or []
                for a, b in zip(path[:-1], path[1:]):
                    self._line(lines, a, b, (*col[:3], 0.55), 2.0, 0.0)
            if flags.frustums and bus is not None and (i == selected or selected < 0):
                self._frustum(lines, self.robots[i] if i < len(self.robots) else None, r, bus, col)
            if flags.lidar and bus is not None and i == selected:
                self._lidar(pts, self.robots[i] if i < len(self.robots) else None, r, bus)
        if flags.tasks:
            pos_by_id = {r["id"]: np.asarray(r["pose"][:3], float) for r in rs}
            kind_by_id = {r["id"]: r.get("kind", "") for r in rs}
            for tk in snap.get("tasks") or []:
                rid = tk.get("assigned_to")
                if rid not in pos_by_id or tk.get("status") in ("done", "failed"):
                    continue
                tgt = np.asarray(tk.get("target", (0, 0, 0)), float)[:3]
                c = kind_color(kind_by_id[rid])
                self._line(lines, pos_by_id[rid], tgt, (*c, 0.85), 2.5, 14.0)
                pts.append((*tgt, 9.0, *c, 0.95, 2.0))
        if flags.belief:
            b = snap.get("belief") or {}
            bp = b.get("est_pos")
            if bp is not None and len(bp):
                st = np.clip(np.asarray(b.get("status"), int), 0, 5)
                keep = (st >= 2) & (st != 5) if not flags.belief_confirmed else (st != 5)
                bp, st = np.asarray(bp)[keep], st[keep]
                arr = np.empty((len(bp), 9), F32)
                arr[:, :3] = bp
                # candidates/confirmed: small faint dots; assigned/picked/failed: rings
                arr[:, 3] = np.where(st >= 2, 9.0, 3.5)
                arr[:, 4:8] = BELIEF_COLORS[st]
                arr[:, 7] *= np.where(st >= 2, 1.0, np.where(st == 1, 0.3, 0.15))
                arr[:, 8] = np.where(st >= 2, 1.0, 0.0)
                fr.points = arr
        if pts:
            p = np.array(pts, F32)
            fr.points = np.concatenate([fr.points, p]) if len(fr.points) else p
        if blobs:
            fr.blobs = np.array(blobs, F32)
        if lines:
            fr.lines = np.array(lines, F32)
        return fr

    # ---------------------------------------------------------------- sensors
    @staticmethod
    def _sensor_pose(robot, rsnap, sensor):
        R0 = rpy_matrix(*np.asarray(rsnap["pose"][3:], float))
        p0 = np.asarray(rsnap["pose"][:3], float)
        if hasattr(sensor, "mount"):
            m = sensor.mount
            mxyz, mrpy = np.array([m.x, m.y, m.z]), (m.roll, m.pitch, m.yaw)
        else:
            mxyz = np.asarray(getattr(sensor, "mount_xyz", (0, 0, 0)), float)
            mrpy = tuple(getattr(sensor, "mount_rpy", (0, 0, 0)))
        return p0 + R0 @ mxyz, R0 @ rpy_matrix(*mrpy)

    def _frustum(self, lines, robot, rsnap, bus, col):
        if robot is None:
            return
        from agsim.sensors.msgs import ImageMsg
        for s in getattr(robot, "sensors", {}).values():
            msg = bus.latest(f"/{rsnap['id']}/{s.topic_suffix}")
            if not isinstance(msg, ImageMsg):
                continue
            eye, R = self._sensor_pose(robot, rsnap, s)
            H, W = msg.data.shape[:2]
            fx, fy = msg.K[0, 0], msg.K[1, 1]
            rng = 3.0
            fwd, left, up = R[:, 0], R[:, 1], R[:, 2]
            corners = []
            for u, v in ((0, 0), (W, 0), (W, H), (0, H)):
                d = fwd + left * (W / 2 - u) / fx + up * (H / 2 - v) / fy
                corners.append(eye + d * rng)
            c = (*col[:3], 0.7)
            for k in range(4):
                self._line(lines, eye, corners[k], c, 1.5)
                self._line(lines, corners[k], corners[(k + 1) % 4], c, 1.5)
            break

    def _lidar(self, pts, robot, rsnap, bus):
        if robot is None:
            return
        from agsim.sensors.msgs import LaserScanMsg, PointCloudMsg
        for s in getattr(robot, "sensors", {}).values():
            msg = bus.latest(f"/{rsnap['id']}/{s.topic_suffix}")
            if isinstance(msg, PointCloudMsg) and len(msg.points):
                eye, R = self._sensor_pose(robot, rsnap, s)
                w = np.asarray(msg.points[:3000], float) @ R.T + eye
            elif isinstance(msg, LaserScanMsg):
                eye, R = self._sensor_pose(robot, rsnap, s)
                a = msg.angle_min + np.arange(len(msg.ranges)) * msg.angle_increment
                r = np.asarray(msg.ranges, float)
                ok = np.isfinite(r)
                loc = np.c_[np.cos(a[ok]) * r[ok], np.sin(a[ok]) * r[ok], np.zeros(ok.sum())]
                w = loc @ R.T + eye
            else:
                continue
            hgt = np.clip((w[:, 2] - w[:, 2].min()) / max(np.ptp(w[:, 2]), 1e-3), 0, 1)
            arr = np.empty((len(w), 9), F32)
            arr[:, :3] = w
            arr[:, 3] = 3.0
            arr[:, 4] = 1.0 - hgt * 0.8
            arr[:, 5] = 0.3 + hgt * 0.6
            arr[:, 6] = 0.2 + hgt * 0.8
            arr[:, 7] = 0.85
            arr[:, 8] = 0.0
            pts.extend(map(tuple, arr))
