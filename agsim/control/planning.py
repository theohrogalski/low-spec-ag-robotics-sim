"""Manipulation planning helpers for ``pick_fruit``. OWNER: control-classical.

* :func:`approach_candidates`  ranked approach directions for a fruit
  (prefer from outside the canopy and from below; penalise clutter from
  neighbouring fruit estimates in the approach corridor; penalise lateral
  position uncertainty from the belief covariance).
* :func:`ground_standoff`      base pose in a lane from which the arm reaches
  the fruit (reach check against ``spec.arm_reach`` from the shoulder).
* :class:`FruitTracker`        alpha-beta tracker on fresh detections of one
  fruit (association by position gate; never by ground-truth id) with
  constant-velocity prediction to compensate swing + latency.
* :func:`stem_axis_estimate`   unit vector fruit -> peduncle anchor, from a
  pendulum sphere fit of the tracked swing (falls back to +z: fruit hangs).
* :func:`pull_plan`            retry strategy of detachment modes.

Literature: approach-from-below / outside and pulling along the stem axis
follows the apple harvesting studies of Davidson et al. (2016), Silwal et al.
(2017, "Design, integration, and field evaluation of a robotic apple
harvester", JFR) and Bu et al. (2022); twist/bend detachment modes after
Tong et al. (2014) / Li et al. (2016); visual servoing loop as in Mehta & Burks
(2014, "Vision-based control of robotic manipulator for citrus harvesting").
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from agsim.control.nav import MapView, seg_point_dist, unit

UP = np.array([0.0, 0.0, 1.0])


@dataclass
class Approach:
    direction: np.ndarray        # unit vector fruit -> pre-grasp point (points OUT of the canopy)
    cost: float
    terms: dict = field(default_factory=dict)


def approach_candidates(fruit: np.ndarray, outward: np.ndarray, cov: np.ndarray | None = None,
                        neighbors: np.ndarray | None = None, along: np.ndarray | None = None,
                        allow_below: bool = True, corridor: float = 0.06,
                        length: float = 0.25) -> list[Approach]:
    """Ranked list (lowest cost first) of approach directions.

    fruit (3,) estimated fruit centre; outward (2,) or (3,) horizontal unit
    vector from the canopy toward the working aisle; neighbors (K,3) other
    fruit estimates; cov (3,3) belief covariance.  Candidate set: outward
    horizontal, outward tilted 25/45 deg from below, outward yawed +-30 deg
    along the row.  Cost = 1.0*(1-outwardness) + 0.4*above + clutter +
    lateral-uncertainty (m^2 * 400).
    """
    o = unit(np.array([outward[0], outward[1], 0.0]))
    if along is None:
        along = np.array([-o[1], o[0], 0.0])
    al = unit(np.array([along[0], along[1], 0.0]))
    cands = [("out", o)]
    if allow_below:
        for deg in (25.0, 45.0):
            r = math.radians(deg)
            cands.append((f"below{int(deg)}", unit(o * math.cos(r) - UP * math.sin(r))))
    for deg in (30.0, -30.0):
        r = math.radians(deg)
        cands.append((f"yaw{int(deg)}", unit(o * math.cos(r) + al * math.sin(r))))
    out = []
    for name, d in cands:
        outwardness = float(d @ o)
        above = max(0.0, float(d @ UP))          # approaching from above pushes through foliage
        clutter = 0.0
        if neighbors is not None and len(neighbors):
            a = fruit + d * 0.02
            b = fruit + d * length
            for q in np.asarray(neighbors, float).reshape(-1, 3):
                if np.linalg.norm(q - fruit) < 1e-4:
                    continue
                dist, _t = seg_point_dist(a, b, q)
                clutter += math.exp(-(dist / corridor) ** 2)
        unc = 0.0
        if cov is not None:
            P = np.eye(3) - np.outer(d, d)
            unc = float(np.trace(P @ np.asarray(cov, float) @ P))
        below_bonus = -0.15 * max(0.0, -float(d @ UP))
        cost = 1.0 * (1.0 - outwardness) + 0.4 * above + 1.0 * clutter + 400.0 * unc + below_bonus
        out.append(Approach(d, cost, {"name": name, "clutter": clutter, "unc": unc}))
    out.sort(key=lambda a: a.cost)
    return out


# ------------------------------------------------------------------ base standoff
def arm_mounts(spec) -> list[np.ndarray]:
    """Shoulder positions in base_link per arm (spec.params['arm_mounts'] or
    ['arm_mount']); default one arm at (0, 0, 0.4)."""
    prm = getattr(spec, "params", {}) or {}
    if "arm_mounts" in prm:
        return [np.asarray(m, float)[:3] for m in prm["arm_mounts"]]
    if "arm_mount" in prm:
        return [np.asarray(prm["arm_mount"], float)[:3]]
    n = max(int(getattr(spec, "n_arms", 1) or 1), 1)
    return [np.array([0.0, 0.0, 0.4]) for _ in range(n)]


def body_to_world(x, y, yaw, z, p_body) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([x + c * p_body[0] - s * p_body[1], y + s * p_body[0] + c * p_body[1], z + p_body[2]])


@dataclass
class Standoff:
    xy: np.ndarray
    yaw: float
    arm: int
    shoulder: np.ndarray
    reach_margin: float          # arm_reach - distance(shoulder, fruit)
    lane: int


def ground_standoff(mv: MapView, fruit: np.ndarray, spec, cur_yaw: float, base_z: float = 0.0,
                    reach_frac: float = 0.92, min_reach: float = 0.15) -> tuple[Standoff | None, str]:
    """Choose a base pose (in the nearest lane, at the fruit's along-row
    coordinate) from which some arm reaches the fruit.  The base may be
    shifted laterally toward the tree up to the lane edge.  Returns
    (Standoff, "") or (None, reason) with reason 'unreachable'."""
    reach = float(getattr(spec, "arm_reach", 0.0) or 0.0) * reach_frac
    if reach <= 0:
        return None, "unreachable"
    li, proj, _t, _d = mv.nearest_lane(fruit[:2])
    l, w = getattr(spec, "footprint", (1.0, 0.8))
    half_w = 0.5 * float(w)
    if li < 0:
        u = mv.row_dir_at(fruit[:2])
        nrm = np.array([-u[1], u[0]])
        base0 = fruit[:2] + nrm * (half_w + 0.6)
        lat_room = 0.0
        to_tree = -nrm
    else:
        u = mv.lane_dir(li)
        base0 = proj
        to_tree_v = fruit[:2] - proj
        to_tree = unit(to_tree_v) if np.linalg.norm(to_tree_v) > 1e-6 else np.array([-u[1], u[0]])
        lat_room = max(0.0, 0.5 * float(mv.lane_w[li]) - half_w - 0.1)
    yaw_opts = [math.atan2(u[1], u[0]), math.atan2(-u[1], -u[0])]
    yaw_opts.sort(key=lambda y: abs(math.remainder(y - cur_yaw, 2 * math.pi)))
    mounts = arm_mounts(spec)
    best = None
    for shift in np.linspace(0.0, lat_room, 5):
        base = base0 + to_tree * shift
        for yaw in yaw_opts:
            for k, m in enumerate(mounts):
                # slide along the row so the shoulder is abreast of the fruit
                sh = body_to_world(base[0], base[1], yaw, base_z, m)
                along = float((fruit[:2] - sh[:2]) @ u)
                b2 = base + u * along
                sh = body_to_world(b2[0], b2[1], yaw, base_z, m)
                d = float(np.linalg.norm(fruit - sh))
                if min_reach <= d <= reach:
                    cand = Standoff(b2, yaw, k, sh, reach - d, li)
                    if best is None or cand.reach_margin > best.reach_margin + 0.05:
                        best = cand
        if best is not None and best.reach_margin > 0.1:
            break
    if best is None:
        return None, "unreachable"
    return best, ""


# ------------------------------------------------------------------ tracking
class FruitTracker:
    """Alpha-beta tracker of one fruit from DetectionsMsg streams.

    Association: nearest detection (Euclidean) within ``gate`` (m) of the
    predicted position; the gate widens by ``gate_growth`` m/s while unseen.
    Ground-truth ``fruit_id`` of the detection is recorded (``self.fruit_id``)
    for the robot's tool bookkeeping only, never used for association.
    """

    def __init__(self, pos: np.ndarray, t: float, gate: float = 0.08, alpha: float = 0.6,
                 beta: float = 0.3, gate_growth: float = 0.05):
        self.x = np.asarray(pos, float).copy()
        self.v = np.zeros(3)
        self.t = float(t)
        self.t_seen = -1.0
        self.n_seen = 0
        self.n_frames = 0          # detection frames processed (with or without a match)
        self.gate0 = gate
        self.gate_growth = gate_growth
        self.alpha, self.beta = alpha, beta
        self.fruit_id = -1
        self.history: list = []    # (t, pos)
        self.last_det = None

    def gate(self, t: float) -> float:
        unseen = (t - self.t_seen) if self.t_seen >= 0 else 0.0
        return self.gate0 + self.gate_growth * min(unseen, 3.0)

    def predict(self, t: float) -> np.ndarray:
        dt = float(np.clip(t - self.t, 0.0, 0.5))
        return self.x + self.v * dt

    def update(self, msg, t: float) -> bool:
        dets = getattr(msg, "detections", None) or []
        stamp = float(getattr(getattr(msg, "header", None), "stamp", t))
        self.n_frames += 1
        if not dets:
            return False
        pred = self.predict(stamp)
        P = np.array([np.asarray(d.position, float) for d in dets])
        dist = np.linalg.norm(P - pred, axis=1)
        k = int(np.argmin(dist))
        if dist[k] > self.gate(stamp):
            return False
        z = P[k]
        dt = max(stamp - self.t, 1e-3)
        r = z - pred
        self.x = pred + self.alpha * r
        if self.n_seen > 0:
            self.v = self.v + (self.beta / dt) * r
            self.v *= 0.9
        self.t = stamp
        self.t_seen = stamp
        self.n_seen += 1
        self.fruit_id = int(getattr(dets[k], "fruit_id", -1))
        self.last_det = dets[k]
        self.history.append((stamp, z.copy()))
        if len(self.history) > 120:
            self.history.pop(0)
        return True


def stem_axis_estimate(history: list, min_samples: int = 12, min_spread: float = 0.01) -> np.ndarray:
    """Unit vector from the fruit toward its peduncle anchor.

    Fits a sphere |p - a| = L to swing samples (linear least squares); the
    fit is accepted only if the anchor lies above the mean position with
    0.01 m < L < 0.4 m.  Otherwise returns +z (fruit hanging at rest)."""
    if len(history) < min_samples:
        return UP.copy()
    P = np.array([h[1] for h in history], float)
    if float(np.max(np.ptp(P, axis=0))) < min_spread:
        return UP.copy()
    A = np.hstack([2.0 * P, np.ones((P.shape[0], 1))])
    b = np.sum(P * P, axis=1)
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return UP.copy()
    a = sol[:3]
    L2 = sol[3] + a @ a
    if not np.isfinite(L2) or L2 <= 0:
        return UP.copy()
    L = math.sqrt(L2)
    m = P.mean(axis=0)
    if not (0.01 < L < 0.4) or a[2] < m[2] + 0.005:
        return UP.copy()
    return unit(a - P[-1])


@dataclass
class PullMode:
    name: str
    twist: float          # N*m
    bend: float           # 0 = axial pull, 1 = perpendicular (bend) pull


PULL_SEQUENCE = (PullMode("axial", 0.0, 0.0), PullMode("axial_twist", 0.6, 0.0), PullMode("bend", 0.3, 0.8))


def pull_direction(stem_axis: np.ndarray, approach: np.ndarray, mode: PullMode) -> np.ndarray:
    """Pull direction: away from the anchor (``-stem_axis``) blended toward the
    approach (outward) direction by ``mode.bend``."""
    axial = -unit(stem_axis)
    perp = approach - (approach @ axial) * axial
    perp = unit(perp) if np.linalg.norm(perp) > 1e-6 else unit(approach)
    return unit((1.0 - mode.bend) * axial + mode.bend * perp + 0.15 * unit(approach))
