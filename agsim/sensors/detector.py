"""Fruit detector: simulated CNN (YOLO-class) output from ground truth,
without rendering. OWNER: sensors team.

Registered as detector ``learned_model`` (plus ``oracle`` for debugging)
and wrapped by sensor ``fruit_detector`` which shares the camera's mount and
intrinsics (topic ``/<rid>/camera/detections``).

Pipeline per frame (camera optical frame, see ``camera.CameraModel``):
 1. Range cull: ``env.fruits_near(eye, max_range)`` (ON_TREE fruit only).
 2. Frustum cull: centre must be in front of the camera (z > z_min = 0.1 m,
    so a point behind the camera can never be detected) and project inside
    the image. At most ``max_candidates`` nearest fruit are kept.
 3. Visibility v = ``env.fruit_visibility(eye, ids, n_samples)``.
 4. Detection probability (product of logistic factors):
      p = p_max * sig(k_v (v - v50)) * sig(k_s log2(d_px / s50)) * sig(k_i (L - L50))
    d_px = fruit diameter in detector input pixels (``input_width``, default
    640, YOLO input), L = illumination (cfg ``illumination`` in [0,1],
    multiplied by (1 - backlight_penalty) when the optical axis is within
    35 deg of the sun).
    Defaults p_max .97, v50 .35, k_v 10, s50 10 px, k_s 2.5/octave, L50 .15, k_i 15.
    Calibration anchors (apple, orchard images):
      * Gao et al. 2020, "Multi-class fruit-on-plant detection for apple in
        SNAP system using Faster R-CNN", Comput. Electron. Agric. 176:105634:
        AP non-occluded .909, leaf-occluded .899, branch/wire-occluded .858,
        fruit-occluded .848  -> model: v=.95 -> .97, v=.6 -> .89, v=.45 -> .71.
      * Kuznetsova et al. 2020, "Using YOLOv3 algorithm with pre- and
        post-processing for apple detection in fruit-harvesting robot",
        Agronomy 10(7):1016: precision .922, recall .908 overall.
      * Bargoti & Underwood 2017, "Deep fruit detection in orchards", ICRA:
        apple F1 .904 (Faster R-CNN).
      * Hani, Roy & Isler 2020, "MinneApple", IEEE RA-L 5(2): small / dense
        fruit much harder (AP .43) -> pixel-size factor (YOLO stride-8
        grid: objects < ~10 px mostly missed).
      * Gongal et al. 2015, "Sensors and systems for fruit detection and
        localization: a review", Comput. Electron. Agric. 116: variable
        illumination / backlight is a primary failure mode.
 5. Non-maximum suppression (IoU > 0.6): clustered fruit that overlap in the
    image merge into one detection (the higher-score one survives).
 6. False positives: Poisson(lambda) per frame, lambda = fp_rate *
    min(1, n_foliage_in_view / 20) (default fp_rate 0.5 -> precision ~.92-.95
    at ~6-10 true detections/frame, matching Kuznetsova 2020), placed on
    the camera-facing surface of a random foliage sphere in view, apple-sized,
    scores U(0.3, 0.7), fruit_id = -1, visibility 0.
 7. BBox: projected sphere, shrunk to the visible part (size * sqrt(v)) and
    shifted toward a random side by (1 - sqrt(v)) * r_px; jitter: centre
    N(0, (0.05 size)^2), size log-normal 0.08 (typical IoU ~0.8 of YOLO boxes).
 8. 3D position: depth sampled at the bbox centre = front surface depth
    (z - r) + D435 noise sigma_z(z) (see camera.d435_depth_sigma) - occlusion
    bias (1 - v) * U(0, occ_bias) (leaves in front pull the depth toward the
    camera; default occ_bias .08 m), then + prior radius r0 = 0.04 m along
    the ray through the (jittered) bbox centre. ``position_cov`` = optical
    frame diag(lateral^2, lateral^2, depth^2) rotated to world, lateral =
    sigma_px * z / f, depth^2 = sigma_z^2 + occ_bias^2 (1-v)^2 / 3 + 0.008^2.
    World conversion uses ``pose_provider()`` (e.g. the robot's estimated
    pose) when set on the sensor, else the true camera pose.
 9. Ripeness estimate: r + N(0, (0.08 + 0.1 (1 - v))^2), clipped to [0, 1].
 10. Score: TP clip(N(0.55 + 0.4 p, 0.07), .25, .99).

Rates: default 5 Hz (YOLO-class model on an embedded GPU).
"""
from __future__ import annotations

import math

import numpy as np

from agsim.core.registry import build, register
from agsim.core.types import Pose
from agsim.sensors.base import Sensor
from agsim.sensors.camera import CameraModel, d435_depth_sigma
from agsim.sensors.common import R_LINK_FROM_OPTICAL, init_mount, logistic, matrix_to_rpy, sensor_world_RT
from agsim.sensors.msgs import Detection, DetectionsMsg, Header

DEG = math.pi / 180.0


def detection_probability(vis, d_px, illum, p):
    """Model detection probability (vectorised); ``p`` = parameter dict."""
    vis = np.asarray(vis, float)
    d = np.maximum(np.asarray(d_px, float), 1e-3)
    return (p["p_max"] * logistic(p["k_v"] * (vis - p["v50"]))
            * logistic(p["k_s"] * np.log2(d / p["s50"]))
            * logistic(p["k_i"] * (np.asarray(illum, float) - p["L50"])))


DEFAULTS = dict(p_max=0.97, v50=0.35, k_v=10.0, s50=10.0, k_s=2.5, L50=0.15, k_i=15.0,
                input_width=640, max_range=4.0, z_min=0.1, max_candidates=150, n_vis_samples=8,
                fp_rate=0.5, fp_foliage_ref=20.0, nms_iou=0.6,
                vis_cache_frames=3, vis_cache_dist=0.01, vis_cache_angle_deg=0.5, occ_bias=0.08, prior_radius=0.04,
                bbox_center_jitter=0.05, bbox_size_jitter=0.08, ripeness_noise=0.08,
                illumination=1.0, backlight_penalty=0.5, sun_dir=(0.4, 0.3, 0.85),
                depth_subpixel=0.08, depth_f_px=447.0, depth_baseline=0.050)


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


@register("detector", "learned_model")
class LearnedDetector:
    """Statistical CNN-detector model. ``detect(...)`` -> list[Detection]."""

    def __init__(self, cfg: dict | None = None):
        cfg = dict(cfg or {})
        self.p = {k: cfg.get(k, v) for k, v in DEFAULTS.items()}
        s = np.asarray(self.p["sun_dir"], float)
        self.sun = s / np.linalg.norm(s)

    # -------------------------------------------------------------- candidates
    def candidates(self, cam: CameraModel, Rwo, p_cam, env):
        P = self.p
        if getattr(env, "fruits", None) is None or env.fruits.n == 0:
            return np.zeros(0, np.int64), np.zeros((0, 3))
        ids = np.asarray(env.fruits_near(p_cam, P["max_range"]), np.int64)
        if ids.size == 0:
            return ids, np.zeros((0, 3))
        X = (env.fruits.pos[ids] - p_cam) @ Rwo
        m = cam.in_frustum(X, z_min=P["z_min"], z_max=P["max_range"])
        ids, X = ids[m], X[m]
        if ids.size > P["max_candidates"]:
            o = np.argsort(X[:, 2])[: P["max_candidates"]]
            ids, X = ids[o], X[o]
        return ids, X

    def illumination(self, Rwo):
        L = float(self.p["illumination"])
        if float(Rwo[:, 2] @ self.sun) > math.cos(35 * DEG):
            L *= 1.0 - float(self.p["backlight_penalty"])
        return L

    # -------------------------------------------------------------- main
    def detect(self, cam: CameraModel, Rwo, p_cam, env, rng, R_out=None, p_out=None):
        """Detections for a camera with optical rotation Rwo / position p_cam (TRUE).
        R_out/p_out: optical pose used to express positions in world (defaults to true)."""
        P = self.p
        R_out = Rwo if R_out is None else R_out
        p_out = p_cam if p_out is None else p_out
        ids, X = self.candidates(cam, Rwo, p_cam, env)
        f_in = 0.5 * P["input_width"] / math.tan(0.5 * cam.hfov)
        L = self.illumination(Rwo)
        boxes, scores, dets = [], [], []
        if ids.size:
            vis = self._visibility(env, p_cam, Rwo, ids)
            rad = env.fruits.radius[ids]
            z = X[:, 2]
            pdet = detection_probability(vis, 2 * rad * f_in / z, L, P)
            hit = np.nonzero(rng.random(ids.size) < pdet)[0]
            if hit.size:
                dets.extend(self._make_batch(cam, X[hit], rad[hit], vis[hit], ids[hit],
                                             env.fruits.ripeness[ids[hit]], pdet[hit], rng, R_out, p_out))
        dets.extend(self._false_positives(cam, Rwo, p_cam, env, rng, R_out, p_out))
        return self._nms(dets)

    def _visibility(self, env, p_cam, Rwo, ids):
        """Visible fraction per candidate (raycasts), cached while the camera is
        (nearly) stationary: within cache_dist (1 cm) / cache_angle (0.5 deg) of the
        pose the rays were cast from, for at most cache_frames frames. Scans dwell and
        picks hold the camera still, so most frames re-use the previous rays."""
        P = self.p
        c = getattr(self, "_vcache", None)
        nf = int(P.get("vis_cache_frames", 3))
        if c is not None and nf > 0 and c[3] < nf and np.linalg.norm(p_cam - c[0]) < P.get("vis_cache_dist", 0.01) \
                and float(np.trace(Rwo.T @ c[1])) > 1.0 + 2.0 * math.cos(math.radians(P.get("vis_cache_angle_deg", 0.5))):
            known = c[2]
            miss = np.array([i not in known for i in ids.tolist()], bool)
            if miss.any():
                v = np.clip(np.asarray(env.fruit_visibility(p_cam, ids[miss], int(P["n_vis_samples"])), float), 0, 1)
                known.update(zip(ids[miss].tolist(), v.tolist()))
            c[3] += 1
            return np.array([known[i] for i in ids.tolist()], float)
        vis = np.clip(np.asarray(env.fruit_visibility(p_cam, ids, int(P["n_vis_samples"])), float), 0, 1)
        self._vcache = [np.array(p_cam, float), np.array(Rwo, float), dict(zip(ids.tolist(), vis.tolist())), 0]
        return vis

    def _make_batch(self, cam, X, r, vis, fid, rip, pdet, rng, R_out, p_out):
        """Vectorised ``_make`` over hits (same per-detection noise model)."""
        P = self.p
        n = X.shape[0]
        uv = cam.project(X)
        rp = cam.fx * r / X[:, 2]
        sv = np.sqrt(np.maximum(vis, 0.05))
        size = 2 * rp * sv * np.exp(P["bbox_size_jitter"] * rng.standard_normal(n))
        ang = rng.uniform(0, 2 * math.pi, n)
        shift = (1 - sv) * rp
        cj = P["bbox_center_jitter"]
        c = uv + shift[:, None] * np.stack([np.cos(ang), np.sin(ang)], 1) + (cj * 2 * rp)[:, None] * rng.standard_normal((n, 2))
        b0 = np.maximum(0.0, c[:, 0] - size / 2)
        b1 = np.maximum(0.0, c[:, 1] - size / 2)
        b2 = np.minimum(float(cam.width), c[:, 0] + size / 2)
        b3 = np.minimum(float(cam.height), c[:, 1] + size / 2)
        sig_px = cj * 2 * rp + shift / 2
        z_surf = X[:, 2] - r
        sz = d435_depth_sigma(z_surf, P["depth_subpixel"], P["depth_f_px"], P["depth_baseline"])
        zm = z_surf + sz * rng.standard_normal(n) - (1 - vis) * rng.uniform(0, P["occ_bias"], n)
        zc = np.maximum(zm + P["prior_radius"], P["z_min"])
        Xo = np.stack([(c[:, 0] - cam.cx) / cam.fx, (c[:, 1] - cam.cy) / cam.fy, np.ones(n)], 1) * zc[:, None]
        pos = p_out + Xo @ R_out.T
        lat2 = (sig_px * zc / cam.fx) ** 2 + 1e-6
        dep2 = sz ** 2 + P["occ_bias"] ** 2 * (1 - vis) ** 2 / 3 + 0.008 ** 2
        C = np.zeros((n, 3, 3))
        C[:, 0, 0] = lat2
        C[:, 1, 1] = lat2
        C[:, 2, 2] = dep2
        C = R_out @ C @ R_out.T
        score = np.clip(0.55 + 0.4 * pdet + 0.07 * rng.standard_normal(n), 0.25, 0.99)
        rn = P["ripeness_noise"] + 0.1 * (1 - vis)
        rip_est = np.clip(rip + rn * rng.standard_normal(n), 0, 1)
        ok = (b2 > b0) & (b3 > b1)
        return [Detection(int(fid[k]), (float(b0[k]), float(b1[k]), float(b2[k]), float(b3[k])), float(score[k]),
                          pos[k], C[k], float(vis[k]), float(rip_est[k])) for k in np.nonzero(ok)[0]]

    def _bbox(self, cam, X, r, vis, rng):
        uv = cam.project(X[None])[0]
        rp = cam.fx * r / X[2]
        sv = math.sqrt(max(vis, 0.05))
        size = 2 * rp * sv * math.exp(self.p["bbox_size_jitter"] * rng.standard_normal())
        ang = rng.uniform(0, 2 * math.pi)
        shift = (1 - sv) * rp
        c = uv + shift * np.array([math.cos(ang), math.sin(ang)]) + \
            self.p["bbox_center_jitter"] * 2 * rp * rng.standard_normal(2)
        bb = (max(0.0, c[0] - size / 2), max(0.0, c[1] - size / 2),
              min(float(cam.width), c[0] + size / 2), min(float(cam.height), c[1] + size / 2))
        return bb, c, self.p["bbox_center_jitter"] * 2 * rp + shift / 2

    def _position(self, cam, c, z_surf_true, vis, rng, R_out, p_out):
        P = self.p
        sz = float(d435_depth_sigma(z_surf_true, P["depth_subpixel"], P["depth_f_px"], P["depth_baseline"]))
        zm = z_surf_true + sz * rng.standard_normal() - (1 - vis) * rng.uniform(0, P["occ_bias"])
        zc = max(zm + P["prior_radius"], P["z_min"])
        ray = np.array([(c[0] - cam.cx) / cam.fx, (c[1] - cam.cy) / cam.fy, 1.0])
        Xo = ray * zc
        return p_out + R_out @ Xo, sz, zc

    def _cov(self, cam, sigma_px, zc, sz, vis, R_out):
        lat = sigma_px * zc / cam.fx
        dep2 = sz ** 2 + self.p["occ_bias"] ** 2 * (1 - vis) ** 2 / 3 + 0.008 ** 2
        C = np.diag([lat ** 2 + 1e-6, lat ** 2 + 1e-6, dep2])
        return R_out @ C @ R_out.T

    def _make(self, cam, X, r, vis, fid, rip, pdet, rng, R_out, p_out):
        bb, c, sig_px = self._bbox(cam, X, r, vis, rng)
        if bb[2] <= bb[0] or bb[3] <= bb[1]:
            return None
        pos, sz, zc = self._position(cam, c, X[2] - r, vis, rng, R_out, p_out)
        cov = self._cov(cam, sig_px, zc, sz, vis, R_out)
        score = float(np.clip(0.55 + 0.4 * pdet + 0.07 * rng.standard_normal(), 0.25, 0.99))
        rn = self.p["ripeness_noise"] + 0.1 * (1 - vis)
        rip_est = float(np.clip(rip + rn * rng.standard_normal(), 0, 1))
        return Detection(fid, bb, score, pos, cov, vis, rip_est)

    def _false_positives(self, cam, Rwo, p_cam, env, rng, R_out, p_out):
        P = self.p
        g = getattr(env, "geometry", None)
        if P["fp_rate"] <= 0 or g is None or g.sphere_center.shape[0] == 0:
            return []
        c = g.sphere_center.astype(float)
        d2 = np.sum((c - p_cam) ** 2, axis=1)
        near = np.nonzero(d2 < P["max_range"] ** 2)[0]
        if near.size == 0:
            return []
        Xc = (c[near] - p_cam) @ Rwo
        inv = near[cam.in_frustum(Xc, z_min=0.3, z_max=P["max_range"])]
        if inv.size == 0:
            return []
        lam = P["fp_rate"] * min(1.0, inv.size / P["fp_foliage_ref"])
        out = []
        for _ in range(rng.poisson(lam)):
            j = inv[rng.integers(inv.size)]
            cc, rr = c[j], float(g.sphere_radius[j])
            toward = (p_cam - cc) / max(np.linalg.norm(p_cam - cc), 1e-9)
            tang = rng.standard_normal(3); tang -= tang.dot(toward) * toward
            pt = cc + rr * toward + 0.5 * rr * tang / max(np.linalg.norm(tang), 1e-9)
            X = (pt - p_cam) @ Rwo
            if not cam.in_frustum(X[None], z_min=P["z_min"])[0]:
                continue
            r = rng.uniform(0.03, 0.045)
            bb, ctr, sig_px = self._bbox(cam, X, r, 1.0, rng)
            if bb[2] <= bb[0] or bb[3] <= bb[1]:
                continue
            pos, sz, zc = self._position(cam, ctr, X[2], 1.0, rng, R_out, p_out)
            cov = self._cov(cam, sig_px, zc, sz, 1.0, R_out)
            out.append(Detection(-1, bb, float(rng.uniform(0.3, 0.7)), pos, cov, 0.0,
                                 float(rng.uniform(0, 1))))
        return out

    def _nms(self, dets):
        """Greedy NMS by score with IoU threshold (vectorised IoU matrix)."""
        if len(dets) < 2:
            return dets
        dets = sorted(dets, key=lambda d: -d.score)
        B = np.array([d.bbox for d in dets], float)
        area = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
        ix = np.maximum(0, np.minimum(B[:, None, 2], B[None, :, 2]) - np.maximum(B[:, None, 0], B[None, :, 0]))
        iy = np.maximum(0, np.minimum(B[:, None, 3], B[None, :, 3]) - np.maximum(B[:, None, 1], B[None, :, 1]))
        inter = ix * iy
        iou = inter / np.maximum(area[:, None] + area[None, :] - inter, 1e-12)
        thr = self.p["nms_iou"]
        alive = np.ones(len(dets), bool)
        keep = []
        for i in range(len(dets)):
            if alive[i]:
                keep.append(dets[i])
                alive &= ~(iou[i] > thr)
        return keep


@register("detector", "oracle")
class OracleDetector(LearnedDetector):
    """Perfect detector (debug / upper bound): every fruit in the frustum with
    visibility >= ``min_visibility`` (default 0.05), exact positions, no FPs."""

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.min_vis = float((cfg or {}).get("min_visibility", 0.05))

    def detect(self, cam, Rwo, p_cam, env, rng, R_out=None, p_out=None):
        ids, X = self.candidates(cam, Rwo, p_cam, env)
        out = []
        if ids.size == 0:
            return out
        vis = np.asarray(env.fruit_visibility(p_cam, ids, int(self.p["n_vis_samples"])), float)
        for k in np.nonzero(vis >= self.min_vis)[0]:
            uv = cam.project(X[k][None])[0]
            rp = cam.fx * env.fruits.radius[ids[k]] / X[k, 2]
            bb = (uv[0] - rp, uv[1] - rp, uv[0] + rp, uv[1] + rp)
            out.append(Detection(int(ids[k]), bb, 1.0, env.fruits.pos[ids[k]].copy(), np.eye(3) * 1e-6,
                                 float(vis[k]), float(env.fruits.ripeness[ids[k]])))
        return out


@register("sensor", "fruit_detector")
class FruitDetectorSensor(Sensor):
    """Camera-attached detector. cfg: camera keys (width, height, hfov_deg,
    parent_link) + ``model`` (detector cfg or name, default learned_model)
    + any detector parameter at top level (forwarded to the model)."""
    msg_type = DetectionsMsg
    topic_suffix = "camera/detections"

    def __init__(self, cfg, name="detector", mount_xyz=(0, 0, 0), mount_rpy=(0, 0, 0), rng=None):
        cfg = dict(cfg)
        cfg.setdefault("rate_hz", 5.0)
        cfg.setdefault("frame_id", name + "_optical_frame")
        super().__init__(cfg, name, mount_xyz, mount_rpy, rng)
        init_mount(self)
        self.cam = CameraModel(cfg)
        model = cfg.get("model", "learned_model")
        mcfg = {"type": model} if isinstance(model, str) else dict(model)
        for k in DEFAULTS:
            if k in cfg and k not in mcfg:
                mcfg[k] = cfg[k]
        self.model = build("detector", mcfg)
        self.pose_provider = None          # callable -> Pose of robot base (estimated)
        self.pose_cov_fn = None
        if cfg.get("topic"):               # e.g. side pick cameras: camera_left/detections
            self.topic_suffix = str(cfg["topic"])

    def set_pose_provider(self, fn, cov_fn=None) -> None:
        """Use ``fn() -> Pose`` (robot base pose, e.g. EKF estimate) to express
        detections in world instead of the true pose. ``cov_fn() -> (6,6)`` (pose
        covariance, world position + attitude) is propagated into each detection's
        position_cov: a detection is only as well localised as the camera that saw
        it (under float RTK a 0.3 m pose bias otherwise spawned duplicate tracks)."""
        self.pose_provider = fn
        self.pose_cov_fn = cov_fn

    def update(self, t, robot, env):
        R, p = sensor_world_RT(self, robot)
        Rwo = R @ R_LINK_FROM_OPTICAL
        R_out, p_out = Rwo, p
        if self.pose_provider is not None:
            est: Pose = self.pose_provider()
            Rb = est.rotation_matrix()
            Rt = robot.state.pose.rotation_matrix()
            # same mount relative to base: T_est * T_true^-1 * T_cam
            R_out = Rb @ Rt.T @ Rwo
            p_out = Rb @ (Rt.T @ (p - robot.state.pose.position)) + est.position
        dets = self.model.detect(self.cam, Rwo, p, env, self.rng, R_out, p_out)
        cf = getattr(self, "pose_cov_fn", None)
        if cf is not None and dets:
            C = np.asarray(cf(), float)
            base = est.position
            for d in dets:
                if d.position_cov is None:
                    continue
                r = np.asarray(d.position, float) - base      # lever arm base -> fruit
                J = np.array([[0.0, r[2], -r[1]], [-r[2], 0.0, r[0]], [r[1], -r[0], 0.0]])  # -[r]x
                Cp = C[:3, :3] + J @ C[3:, 3:] @ J.T + C[:3, 3:] @ J.T + J @ C[3:, :3]
                d.position_cov = np.asarray(d.position_cov, float) + 0.5 * (Cp + Cp.T)
        r, pch, y = matrix_to_rpy(R)
        cam_pose = np.array([p_out[0], p_out[1], p_out[2], r, pch, y]) if self.pose_provider is None \
            else np.array([*p_out, *matrix_to_rpy(R_out @ R_LINK_FROM_OPTICAL.T)])
        return DetectionsMsg(Header(t, self.frame_id), dets, cam_pose)
