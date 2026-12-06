"""RGB-D camera (Intel RealSense D435-class). OWNER: sensors team.

Frames: the mount frame is a REP-103 ``camera_link`` (x forward, y left,
z up). Images / K / depth use the optical convention (x right, y down,
z forward), frame_id ``<name>_optical_frame``.

Intrinsics: pinhole from horizontal FOV, square pixels,
  fx = fy = (W/2) / tan(hfov/2),  cx = W/2,  cy = H/2,
pixel (u, v) covers [u, u+1) x [v, v+1); pixel centres are at u+0.5.
Default 96x72 render at hfov 69 deg (D435 RGB sensor 69 x 42 deg) for speed.

Rendering (``render_images: true``; otherwise the sensor is disabled — the
fruit detector does not need images): one ray per pixel through the shared
raycaster (stochastic foliage via per-pixel u -> leafy dithering).
Shading: sky gradient + sun disc for misses; albedo by hit kind (ground,
leaves with per-cluster tint, bark, boxes, fruit coloured by ripeness green
-> yellow -> red); Lambert sun term + ambient (+ optional shadow rays);
auto-exposure with per-frame log-normal jitter (sigma 0.1); shot + read noise
(full well ~ 1000 e-, read noise 2 DN); sRGB-like gamma 1/2.2.

Depth (``DepthMsg``, float32 metres along optical z, NaN = invalid):
RealSense stereo RMS error model (Intel "Tuning depth cameras for best
performance", Grunnet-Jepsen et al., Intel white paper 2018, and D400 series
datasheet):
    sigma_z(z) = z^2 * s_subpix / (f_px * B)
with D435 baseline B = 0.050 m, f_px = 0.5*848/tan(87deg/2) = 447 px (depth
imager at 848x480, 87 deg HFOV), sub-pixel RMS s = 0.08
-> sigma(1 m) = 3.6 mm, sigma(2 m) = 14 mm (datasheet: < 2 % at 2 m).
Invalid pixels: z < 0.28 m (D435 min-Z at 848x480) or z > max_depth (10 m),
sky, dark surfaces (shaded radiance < dark_threshold; passive stereo fails),
plus 1 % random dropout. Depth quantised to 1 mm (z16 depth unit).
"""
from __future__ import annotations

import math

import numpy as np

from agsim.core.registry import register
from agsim.sensors.base import Sensor
from agsim.sensors.common import R_LINK_FROM_OPTICAL, SceneCaster, init_mount, sensor_world_RT
from agsim.sensors.msgs import DepthMsg, Header, ImageMsg

DEG = math.pi / 180.0


def d435_depth_sigma(z, subpixel=0.08, f_px=447.0, baseline=0.050):
    """RMS depth error (m) of a D435-like active stereo camera at depth z (m)."""
    z = np.asarray(z, float)
    return z * z * subpixel / (f_px * baseline)


class CameraModel:
    """Pinhole intrinsics + optical frame pose helpers (shared with the detector)."""

    def __init__(self, cfg: dict):
        self.width = int(cfg.get("width", 96))
        self.height = int(cfg.get("height", 72))
        self.hfov = float(cfg.get("hfov_deg", 69.0)) * DEG
        self.fx = 0.5 * self.width / math.tan(0.5 * self.hfov)
        self.fy = self.fx
        self.cx = 0.5 * self.width
        self.cy = 0.5 * self.height
        self.vfov = 2 * math.atan(self.cy / self.fy)
        self.K = np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])
        u = np.arange(self.width) + 0.5
        v = np.arange(self.height) + 0.5
        U, V = np.meshgrid(u, v)
        d = np.stack([(U - self.cx) / self.fx, (V - self.cy) / self.fy, np.ones_like(U)], -1)
        self.rays_opt = d.reshape(-1, 3)                     # unnormalised, z = 1
        self.ray_norm = np.linalg.norm(self.rays_opt, axis=1)
        self.half_diag = math.atan(math.hypot(self.cx / self.fx, self.cy / self.fy))

    def optical_pose(self, sensor, robot):
        """(R_world_optical (3,3), position (3,)) of the optical frame."""
        R, p = sensor_world_RT(sensor, robot)
        return R @ R_LINK_FROM_OPTICAL, p

    def project(self, X_opt):
        """Optical-frame points (N,3) -> pixel coords (N,2) (no validity check)."""
        z = X_opt[:, 2]
        return np.stack([self.fx * X_opt[:, 0] / z + self.cx, self.fy * X_opt[:, 1] / z + self.cy], 1)

    def in_frustum(self, X_opt, z_min=0.05, z_max=np.inf, margin_px=0.0):
        """Mask of optical-frame points strictly in front of the camera, within
        [z_min, z_max] and projecting inside the image (+margin)."""
        z = X_opt[:, 2]
        ok = (z > z_min) & (z <= z_max)
        zs = np.where(ok, z, 1.0)
        u = self.fx * X_opt[:, 0] / zs + self.cx
        v = self.fy * X_opt[:, 1] / zs + self.cy
        return ok & (u >= -margin_px) & (u < self.width + margin_px) & \
            (v >= -margin_px) & (v < self.height + margin_px)


def _hash01(a):
    """Cheap deterministic hash of int array -> [0,1)."""
    a = (np.asarray(a, np.int64) * 2654435761) & 0xFFFFFFFF
    return ((a ^ (a >> 13)) % 1000) / 1000.0


FRUIT_GREEN = np.array([0.40, 0.60, 0.15])
FRUIT_YELLOW = np.array([0.85, 0.72, 0.20])
FRUIT_RED = np.array([0.72, 0.08, 0.06])


def fruit_color(ripeness):
    r = np.clip(np.asarray(ripeness, float), 0, 1)[:, None]
    a = np.clip(r * 2, 0, 1)
    b = np.clip(r * 2 - 1, 0, 1)
    return (1 - a) * FRUIT_GREEN + a * ((1 - b) * FRUIT_YELLOW + b * FRUIT_RED)


@register("sensor", "rgbd_camera")
class RgbdCamera(Sensor):
    msg_type = ImageMsg
    topic_suffix = "camera/rgb"
    depth_topic_suffix = "camera/depth"

    def __init__(self, cfg, name="camera", mount_xyz=(0, 0, 0), mount_rpy=(0, 0, 0), rng=None):
        cfg = dict(cfg)
        cfg.setdefault("rate_hz", 10.0)
        cfg.setdefault("frame_id", name + "_optical_frame")
        super().__init__(cfg, name, mount_xyz, mount_rpy, rng)
        init_mount(self)
        self.render_images = bool(cfg.get("render_images", False))
        self.enabled = self.enabled and self.render_images
        self.cam = CameraModel(cfg)
        self.max_depth = float(cfg.get("max_depth", 10.0))
        self.min_depth = float(cfg.get("min_depth", 0.28))
        self.render_range = float(cfg.get("render_range", 25.0))
        self.subpixel = float(cfg.get("depth_subpixel", 0.08))
        self.f_native = float(cfg.get("depth_f_px", 447.0))
        self.baseline = float(cfg.get("depth_baseline", 0.050))
        self.depth_dropout = float(cfg.get("depth_dropout", 0.01))
        self.dark_threshold = float(cfg.get("dark_threshold", 0.03))
        sun = np.asarray(cfg.get("sun_dir", (0.4, 0.3, 0.85)), float)
        self.sun = sun / np.linalg.norm(sun)
        self.exposure = float(cfg.get("exposure", 1.0))
        self.exposure_jitter = float(cfg.get("exposure_jitter", 0.1))
        self.shadows = bool(cfg.get("shadows", False))
        self.noise = bool(cfg.get("image_noise", True))
        self.ideal_depth = bool(cfg.get("ideal_depth", False))
        self.caster = SceneCaster(cfg)
        self.last_depth: DepthMsg | None = None
        self.extra_msgs: dict = {}

    # ------------------------------------------------------------------ render
    def render(self, t, robot, env):
        """Return (rgb uint8 (H,W,3), depth float32 (H,W) NaN invalid, kind (H,W) int8)."""
        cam = self.cam
        Rwo, p = cam.optical_pose(self, robot)
        dirs_w = (cam.rays_opt / cam.ray_norm[:, None]) @ Rwo.T
        n = dirs_w.shape[0]
        org = np.broadcast_to(p, (n, 3))
        u = self.rng.random(n)
        dist, kind, idx, ctx = self.caster.cast(env, org, dirs_w, self.render_range, u=u, center=p,
                                                axis=Rwo[:, 2], half_angle=cam.half_diag + 0.05)
        hit = np.isfinite(dist)
        P = org + dirs_w * np.where(hit, dist, 0.0)[:, None]
        N = np.zeros((n, 3)); N[:, 2] = 1.0
        alb = np.zeros((n, 3))
        g = ctx["geom"]
        # ground
        m = kind == 1
        if m.any():
            tex = _hash01(np.floor(P[m, 0] * 4).astype(np.int64) * 7919 + np.floor(P[m, 1] * 4).astype(np.int64))
            alb[m] = np.array([0.30, 0.36, 0.16]) * (0.8 + 0.4 * tex[:, None])
        m = kind == 2
        if m.any():
            j = idx[m]
            c = g.sphere_center[j].astype(float)
            nn = P[m] - c
            N[m] = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
            tint = _hash01(j)[:, None]
            alb[m] = np.array([0.10, 0.32, 0.08]) * (0.7 + 0.6 * tint)
        m = kind == 3
        if m.any():
            j = idx[m]
            a = g.capsule_p0[j].astype(float); b = g.capsule_p1[j].astype(float)
            ab = b - a
            tt = np.clip(np.einsum("ij,ij->i", P[m] - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0, 1)
            nn = P[m] - (a + tt[:, None] * ab)
            N[m] = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
            alb[m] = np.array([0.33, 0.24, 0.15])
        m = kind == 4
        if m.any():
            j = idx[m]
            lo = g.box_lo[j].astype(float); hi = g.box_hi[j].astype(float)
            q = (P[m] - 0.5 * (lo + hi)) / np.maximum(0.5 * (hi - lo), 1e-6)
            ax = np.argmax(np.abs(q), axis=1)
            nn = np.zeros_like(q)
            nn[np.arange(q.shape[0]), ax] = np.sign(q[np.arange(q.shape[0]), ax])
            N[m] = nn
            alb[m] = np.array([0.55, 0.55, 0.52])
        m = kind == 5
        if m.any():
            j = idx[m]
            c = ctx["fruit_pos"][j]
            nn = P[m] - c
            N[m] = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
            rip = env.fruits.ripeness[ctx["fruit_ids"][j]]
            alb[m] = fruit_color(rip)
        ndl = N @ self.sun
        ndl = np.where(kind == 2, 0.6 * np.abs(ndl) + 0.2, np.maximum(ndl, 0.0))  # leaves translucent
        if self.shadows and hit.any():
            hi_ = np.nonzero(hit & (ndl > 0))[0]
            so = P[hi_] + N[hi_] * 1e-3
            sd, _, _, _ = self.caster.cast(env, so, np.broadcast_to(self.sun, so.shape), 15.0,
                                           u=self.rng.random(hi_.size), center=p)
            ndl[hi_[np.isfinite(sd)]] *= 0.15
        rad = alb * (0.35 + 0.9 * ndl)[:, None]
        # sky
        sky = ~hit
        if sky.any():
            el = np.clip(dirs_w[sky, 2], -1, 1)
            s = np.clip(el, 0, 1)[:, None]
            col = (1 - s) * np.array([0.78, 0.85, 0.95]) + s * np.array([0.35, 0.55, 0.90])
            sun_dot = dirs_w[sky] @ self.sun
            col = col + np.where(sun_dot > 0.9995, 3.0, 0.0)[:, None]
            rad[sky] = col
        # exposure + noise
        gain = self.exposure * math.exp(self.exposure_jitter * self.rng.standard_normal()) if self.noise \
            else self.exposure
        img = rad * gain
        if self.noise:
            img = img + np.sqrt(np.maximum(img, 0) / 1000.0 + (2 / 255) ** 2) * self.rng.standard_normal(img.shape)
        rgb = (np.clip(img, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8).reshape(cam.height, cam.width, 3)
        # depth along optical z
        z = np.where(hit, dist / cam.ray_norm, np.nan)
        if not self.ideal_depth:
            z = z + d435_depth_sigma(np.nan_to_num(z), self.subpixel, self.f_native, self.baseline) * \
                self.rng.standard_normal(n)
            dark = hit & (rad.mean(axis=1) < self.dark_threshold)
            drop = self.rng.random(n) < self.depth_dropout
            z[dark | drop] = np.nan
            z = np.round(z, 3)
        z[(z < self.min_depth) | (z > self.max_depth)] = np.nan
        depth = z.astype(np.float32).reshape(cam.height, cam.width)
        return rgb, depth, kind.reshape(cam.height, cam.width)

    def update(self, t, robot, env):
        rgb, depth, _ = self.render(t, robot, env)
        hdr = Header(t, self.frame_id)
        self.last_depth = DepthMsg(hdr, depth, self.cam.K.copy())
        self.extra_msgs = {self.depth_topic_suffix: self.last_depth}
        return ImageMsg(hdr, rgb, self.cam.K.copy())
