"""2D and 3D LiDAR. OWNER: sensors team.

Both cast rays from the mount origin through the scene with the shared
raycaster (``get_raycaster(cfg['raycaster'])``); foliage spheres are
semi-transparent (Beer-Lambert) and each beam draws an independent uniform
``u`` per scan, so a beam through a canopy returns from a random depth inside
the foliage or passes through (partial returns).

Range error model (per return):
  r_m = r + b + n,  n ~ N(0, sigma_r^2),  b ~ N(0, sigma_b^2) per instance
Dropout: a return is lost with prob  p0 + (1-p0) * logistic((r - r_eff)/(0.05 r_eff)),
  r_eff = r_max * sqrt(rho / rho_ref)  (received power ~ rho / r^2 for an
  extended Lambertian target), rho per hit kind (ground .2, foliage .3,
  bark .25, box .5, fruit .4), rho_ref = 0.3.
Returns below range_min or without a hit are invalid.

Presets:
  lidar2d "lms111"-like (SICK LMS111 datasheet: 270 deg FOV, 0.25/0.5 deg
          resolution, 20 m range (18 m at 10 % remission), systematic error
          +-30 mm, statistical error 12 mm 1-sigma). Default 0.5 deg, 10 Hz.
  lidar3d "vlp16"-like (Velodyne VLP-16 datasheet: 16 channels, -15..+15 deg
          vertical (2 deg), 360 deg, 0.1-0.4 deg horizontal, 100 m, range
          accuracy +-3 cm typical; Glennie & Lichti, Remote Sens. 2(6) 2010:
          ~2 cm range noise for Velodyne units). Default decimated to 1 deg
          horizontal (5760 rays) and 40 m for speed; configurable.

Outputs (sensor frame = mount frame, REP-103 x forward, z up):
  lidar2d -> LaserScanMsg (ranges float32, inf = no return; intensities = rho*100)
  lidar3d -> PointCloudMsg (valid returns only, float32 xyz + intensity)
No motion distortion (scan is instantaneous at the update time).
"""
from __future__ import annotations

import math

import numpy as np

from agsim.core.registry import register
from agsim.sensors.base import Sensor
from agsim.sensors.common import SceneCaster, init_mount, logistic, sensor_world_RT
from agsim.sensors.msgs import Header, LaserScanMsg, PointCloudMsg

DEG = math.pi / 180.0
# reflectivity by hit kind: none, ground, foliage, branch, box, fruit
RHO = np.array([0.0, 0.2, 0.3, 0.25, 0.5, 0.4])


class _LidarBase(Sensor):
    def _init_common(self, cfg, sigma_r, sigma_b, r_min, r_max):
        init_mount(self)
        self.sigma_r = float(cfg.get("range_noise", sigma_r))
        self.sigma_b = float(cfg.get("range_bias", sigma_b))
        self.range_min = float(cfg.get("range_min", r_min))
        self.range_max = float(cfg.get("range_max", r_max))
        self.p_drop0 = float(cfg.get("dropout", 0.002))
        self.rho_ref = float(cfg.get("rho_ref", 0.3))
        self.ideal = bool(cfg.get("ideal", False))
        self.caster = SceneCaster(cfg)
        self.bias = 0.0 if self.ideal else self.sigma_b * self.rng.standard_normal()

    def _scan(self, robot, env, dirs_s):
        """Cast sensor-frame directions; return measured ranges (inf invalid), kind."""
        R, p = sensor_world_RT(self, robot)
        dirs_w = dirs_s @ R.T
        n = dirs_s.shape[0]
        org = np.broadcast_to(p, (n, 3))
        u = self.rng.random(n)
        dist, kind, _, _ = self.caster.cast(env, org, dirs_w, self.range_max, u=u, center=p)
        hit = np.isfinite(dist)
        r = dist.copy()
        if not self.ideal:
            r[hit] += self.bias + self.sigma_r * self.rng.standard_normal(int(hit.sum()))
            rho = RHO[kind]
            r_eff = self.range_max * np.sqrt(np.maximum(rho, 1e-3) / self.rho_ref)
            with np.errstate(over="ignore"):
                pd = self.p_drop0 + (1 - self.p_drop0) * logistic((dist - r_eff) / (0.05 * r_eff))
            drop = hit & (self.rng.random(n) < pd)
            r[drop] = np.inf
        r[(r < self.range_min) | (r > self.range_max)] = np.inf
        return r, kind


@register("sensor", "lidar2d")
class Lidar2D(_LidarBase):
    msg_type = LaserScanMsg
    topic_suffix = "scan"

    def __init__(self, cfg, name="lidar2d", mount_xyz=(0, 0, 0), mount_rpy=(0, 0, 0), rng=None):
        cfg = dict(cfg)
        cfg.setdefault("rate_hz", 10.0)
        super().__init__(cfg, name, mount_xyz, mount_rpy, rng)
        self._init_common(cfg, 0.012, 0.010, 0.05, 20.0)
        fov = float(cfg.get("fov_deg", 270.0)) * DEG
        inc = float(cfg.get("angle_increment_deg", 0.5)) * DEG
        n = int(round(fov / inc)) + 1
        self.angle_min = -0.5 * fov
        self.angle_increment = inc
        self.angle_max = self.angle_min + (n - 1) * inc
        a = self.angle_min + inc * np.arange(n)
        self.angles = a
        self.dirs = np.stack([np.cos(a), np.sin(a), np.zeros(n)], axis=1)

    def update(self, t, robot, env):
        r, kind = self._scan(robot, env, self.dirs)
        inten = np.where(np.isfinite(r), RHO[kind] * 100.0, 0.0).astype(np.float32)
        return LaserScanMsg(Header(t, self.frame_id), self.angle_min, self.angle_max,
                            self.angle_increment, self.range_min, self.range_max,
                            r.astype(np.float32), inten)


@register("sensor", "lidar3d")
class Lidar3D(_LidarBase):
    msg_type = PointCloudMsg
    topic_suffix = "points"

    def __init__(self, cfg, name="lidar3d", mount_xyz=(0, 0, 0), mount_rpy=(0, 0, 0), rng=None):
        cfg = dict(cfg)
        cfg.setdefault("rate_hz", 10.0)
        super().__init__(cfg, name, mount_xyz, mount_rpy, rng)
        self._init_common(cfg, 0.02, 0.01, 0.5, 40.0)
        n_beams = int(cfg.get("n_beams", 16))
        vfov = cfg.get("vertical_fov_deg", (-15.0, 15.0))
        el = np.linspace(vfov[0], vfov[1], n_beams)[:: int(cfg.get("beam_decimation", 1))] * DEG
        hres = float(cfg.get("horizontal_resolution_deg", 1.0)) * DEG
        az = np.arange(0, 2 * math.pi - 1e-9, hres)
        E, A = np.meshgrid(el, az, indexing="ij")
        self.elevations, self.azimuths = el, az
        self.dirs = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
        self.ring = np.repeat(np.arange(el.size), az.size)

    def update(self, t, robot, env):
        r, kind = self._scan(robot, env, self.dirs)
        ok = np.isfinite(r)
        pts = (self.dirs[ok] * r[ok, None]).astype(np.float32)
        return PointCloudMsg(Header(t, self.frame_id), pts, (RHO[kind[ok]] * 100).astype(np.float32))
