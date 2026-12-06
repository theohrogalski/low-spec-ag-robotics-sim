"""GNSS receiver (RTK-capable, u-blox ZED-F9P class). OWNER: sensors team.

Output ``NavSatMsg``: WGS84 latitude/longitude/ellipsoidal altitude of the
*antenna* (mount frame origin) computed from the measured local ENU position
(the sim ``map`` frame is ENU at the configured geodetic origin), the same
measured ENU in ``enu``, the receiver-reported 3x3 ENU covariance and a fix
type (NMEA GGA quality: 0 none, 1 single, 2 DGPS/SBAS, 4 RTK fixed, 5 RTK float).

Accuracy at open sky (1-sigma per horizontal axis; CEP = 1.1774 sigma):
  RTK fixed  0.010 m  (ZED-F9P datasheet: 0.01 m + 1 ppm CEP)
  RTK float  0.25 m   (typical float solutions 0.2-0.5 m, e.g. Kaartinen et al. 2015)
  DGPS/SBAS  0.85 m   (ZED-F9P: 1.0 m CEP with SBAS)
  single     1.27 m   (ZED-F9P: 1.5 m CEP standalone PVT)
  vertical   1.5x (fixed) / 1.7x (others) the horizontal sigma (typical VDOP/HDOP).

Error process (all ENU axes independent):
  e = DOP(s) * sigma_fix * ( sqrt(1-w) xi_gm + sqrt(w) n )  +  sigma_mp(fix) (1-s) xi_mp
  * xi_gm: unit Gauss-Markov, tau_fix (fixed 30 s, float 60 s, single/DGPS
    120 s: slowly varying ionosphere/ephemeris/ambiguity errors), white share w.
  * xi_mp: unit GM multipath (tau 10 s), scaled by sky occlusion (1-s).
  * DOP(s) = 1/sqrt(max(s, 0.25)) (fewer satellites -> worse geometry).
  Normalised GM states persist across fix transitions, so the marginal
  distribution in any steady condition is exactly N(0, cov_reported).

Under-canopy degradation: sky-view fraction s in [0,1] is estimated by
casting a fixed hemisphere of rays (elevation >= mask, default 10 deg) from
the antenna through the scene (Beer-Lambert foliage with random u ->
partial transmittance), re-evaluated when the antenna moved > 0.3 m or 2 s
elapsed and smoothed (EMA). Achievable fix from s: RTK fixed s >= 0.80,
float s >= 0.50, single s >= 0.20, else no fix (Kaartinen et al., "Accuracy
of kinematic positioning using GNSS under forest canopies", Forests 6(9)
2015: RTK fix availability and accuracy collapse under canopy). Fixed ->
float on cycle slips (Poisson rate 0.02 /s * (1-s)/0.2), float -> fixed after
an exponential convergence time (mean 10 s / s, ZED-F9P "RTK convergence
< 10 s").

Num sats = Binomial(n_open=28, s) (GPS+GLONASS+Galileo+BeiDou multi-band).
"""
from __future__ import annotations

import math

import numpy as np

from agsim.core.registry import register
from agsim.sensors.base import Sensor
from agsim.sensors.common import GaussMarkov, SceneCaster, init_mount, sensor_world_RT
from agsim.sensors.msgs import Header, NavSatMsg

# --------------------------------------------------------------- WGS84 geodesy
WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
WGS84_B = WGS84_A * (1.0 - WGS84_F)


def geodetic_to_ecef(lat_deg, lon_deg, h):
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    s, c = math.sin(lat), math.cos(lat)
    N = WGS84_A / math.sqrt(1.0 - WGS84_E2 * s * s)
    return np.array([(N + h) * c * math.cos(lon), (N + h) * c * math.sin(lon),
                     (N * (1.0 - WGS84_E2) + h) * s])


def ecef_to_geodetic(xyz):
    """ECEF (m) -> (lat deg, lon deg, h m); Bowring initial guess + 3 Newton-like
    iterations (sub-mm for terrestrial heights)."""
    x, y, z = map(float, xyz)
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    lat = math.atan2(z, p * (1.0 - WGS84_E2))
    h = 0.0
    for _ in range(5):
        s = math.sin(lat)
        N = WGS84_A / math.sqrt(1.0 - WGS84_E2 * s * s)
        c = math.cos(lat)
        h = p / c - N if abs(c) > 0.5 else z / s - N * (1.0 - WGS84_E2)
        # tan(lat) = z (N + h) / (p (N (1 - e2) + h))  (exact fixed-point relation)
        lat = math.atan2(z * (N + h), p * (N * (1.0 - WGS84_E2) + h))
    return math.degrees(lat), math.degrees(lon), h


def _enu_rot(lat_deg, lon_deg):
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    sl, cl, so, co = math.sin(lat), math.cos(lat), math.sin(lon), math.cos(lon)
    return np.array([[-so, co, 0.0], [-sl * co, -sl * so, cl], [cl * co, cl * so, sl]])


class LocalENU:
    """Local tangent plane at a geodetic origin (default: an orchard near
    Davis, CA). map frame x=East, y=North, z=Up."""

    def __init__(self, lat0=38.5382, lon0=-121.7617, h0=16.0):
        self.lat0, self.lon0, self.h0 = float(lat0), float(lon0), float(h0)
        self.ecef0 = geodetic_to_ecef(lat0, lon0, h0)
        self.R = _enu_rot(lat0, lon0)

    def enu_to_geodetic(self, enu):
        return ecef_to_geodetic(self.ecef0 + self.R.T @ np.asarray(enu, float))

    def geodetic_to_enu(self, lat, lon, h):
        return self.R @ (geodetic_to_ecef(lat, lon, h) - self.ecef0)


# --------------------------------------------------------------- receiver model
FIX_NONE, FIX_SINGLE, FIX_DGPS, FIX_RTK_FIXED, FIX_RTK_FLOAT = 0, 1, 2, 4, 5
_RANK = {FIX_NONE: 0, FIX_SINGLE: 1, FIX_DGPS: 2, FIX_RTK_FLOAT: 3, FIX_RTK_FIXED: 4}

DEFAULT_FIX_PARAMS = {
    # fix: (sigma_h, vert_factor, tau_gm, white_share, sigma_multipath at s=0)
    FIX_RTK_FIXED: (0.010, 1.5, 30.0, 0.5, 0.05),
    FIX_RTK_FLOAT: (0.25, 1.7, 60.0, 0.3, 0.5),
    FIX_DGPS: (0.85, 1.7, 120.0, 0.2, 2.0),
    FIX_SINGLE: (1.27, 1.7, 120.0, 0.2, 3.0),
}


def _sky_dirs(mask_deg=10.0, n_el=5, n_az=12):
    els = np.radians(np.linspace(mask_deg + 0.5 * (90 - mask_deg) / n_el, 90.0, n_el, endpoint=False))
    dirs = []
    for i, el in enumerate(els):
        n = max(1, int(round(n_az * math.cos(el))))
        az = np.linspace(0, 2 * np.pi, n, endpoint=False) + 0.3 * i
        for a in az:
            dirs.append((math.cos(el) * math.cos(a), math.cos(el) * math.sin(a), math.sin(el)))
    dirs.append((0.0, 0.0, 1.0))
    return np.array(dirs)


@register("sensor", "gnss")
class GnssSensor(Sensor):
    msg_type = NavSatMsg
    topic_suffix = "gnss"

    def __init__(self, cfg, name="gnss", mount_xyz=(0, 0, 0), mount_rpy=(0, 0, 0), rng=None):
        cfg = dict(cfg)
        cfg.setdefault("rate_hz", 10.0)
        super().__init__(cfg, name, mount_xyz, mount_rpy, rng)
        init_mount(self)
        o = cfg.get("origin", {})
        self.enu = LocalENU(o.get("lat", 38.5382), o.get("lon", -121.7617), o.get("alt", 16.0))
        self.correction = cfg.get("correction", "rtk")        # rtk | sbas | none
        self.fix_params = dict(DEFAULT_FIX_PARAMS)
        for k, v in cfg.get("fix_params", {}).items():
            self.fix_params[int(k)] = tuple(v)
        self.s_fixed = float(cfg.get("sky_rtk_fixed", 0.80))
        self.s_float = float(cfg.get("sky_rtk_float", 0.50))
        self.s_single = float(cfg.get("sky_single", 0.20))
        self.slip_rate = float(cfg.get("cycle_slip_rate", 0.02))
        self.t_conv = float(cfg.get("rtk_convergence_s", 10.0))
        self.n_open = int(cfg.get("n_sats_open", 28))
        self.mp_tau = float(cfg.get("multipath_tau", 10.0))
        self.correlated = bool(cfg.get("time_correlated", True))
        self.sky_override = cfg.get("sky_view")              # fixed s (tests / open field)
        self.sky_rays = int(cfg.get("sky_rays", 1))           # repeats of ray set per evaluation
        self.sky_range = float(cfg.get("sky_range", 25.0))
        self._dirs = _sky_dirs(float(cfg.get("elevation_mask_deg", 10.0)))
        self._caster = None
        self._caster_cfg = cfg
        self.reset()

    def reset(self):
        super().reset()
        self.fix = None
        self.sky = 1.0 if self.sky_override is None else float(self.sky_override)
        self._sky_pos = None
        self._sky_t = -1e9
        self._t_last = None
        self._conv_left = 0.0
        tau0 = self.fix_params[FIX_SINGLE][2] if self.correlated else 0.0
        self.gm = GaussMarkov(1.0, tau0, self.rng)
        self.gm_mp = GaussMarkov(1.0, self.mp_tau if self.correlated else 0.0, self.rng)
        self.last_error = np.zeros(3)

    # ------------------------------------------------------------ sky view
    def sky_view(self, env, p_ant, t):
        if self.sky_override is not None:
            return float(self.sky_override)
        if env is None or getattr(env, "geometry", None) is None:
            return 1.0
        moved = self._sky_pos is None or np.linalg.norm(p_ant - self._sky_pos) > 0.3
        if moved or t - self._sky_t > 2.0:
            if self._caster is None:
                self._caster = SceneCaster(self._caster_cfg)
            dirs = np.tile(self._dirs, (self.sky_rays, 1))
            org = np.broadcast_to(p_ant, dirs.shape)
            u = self.rng.random(dirs.shape[0])
            dist, kind, _, _ = self._caster.cast(env, org, dirs, self.sky_range, u=u, center=p_ant,
                                                 axis=np.array([0.0, 0.0, 1.0]),
                                                 half_angle=math.radians(85.0), with_fruit=False)
            # ground hits cannot happen for upward rays; any hit = blocked
            s_inst = float(np.mean(kind == 0))
            a = 1.0 if self._sky_pos is None else 0.5
            self.sky = (1 - a) * self.sky + a * s_inst
            self._sky_pos = p_ant.copy()
            self._sky_t = t
        return self.sky

    # ------------------------------------------------------------ fix state machine
    def _achievable(self, s):
        if s < self.s_single:
            return FIX_NONE
        if self.correction == "rtk":
            if s >= self.s_fixed:
                return FIX_RTK_FIXED
            if s >= self.s_float:
                return FIX_RTK_FLOAT
            return FIX_SINGLE
        if self.correction == "sbas":
            return FIX_DGPS if s >= self.s_float else FIX_SINGLE
        return FIX_SINGLE

    def _step_fix(self, s, dt):
        target = self._achievable(s)
        if self.fix is None:                 # cold start: assume converged at start
            self.fix = target
            return
        cur = self.fix
        if _RANK[target] < _RANK[cur]:
            self.fix = target
            if cur == FIX_RTK_FIXED:
                self._conv_left = self.rng.exponential(self.t_conv / max(s, 0.2))
            return
        if cur == FIX_RTK_FIXED:
            rate = self.slip_rate * max(1.0 - s, 0.0) / 0.2
            if self.rng.random() < 1.0 - math.exp(-rate * dt):
                self.fix = FIX_RTK_FLOAT
                self._conv_left = self.rng.exponential(self.t_conv / max(s, 0.2))
            return
        if target == FIX_RTK_FIXED and cur == FIX_RTK_FLOAT:
            self._conv_left -= dt
            if self._conv_left <= 0:
                self.fix = FIX_RTK_FIXED
            return
        if _RANK[target] > _RANK[cur]:
            # single -> float/dgps quickly (2 s mean); fixed needs float first
            if self.rng.random() < 1.0 - math.exp(-dt / 2.0):
                self.fix = FIX_RTK_FLOAT if target == FIX_RTK_FIXED else target
                self._conv_left = self.rng.exponential(self.t_conv / max(s, 0.2))

    def error_sigma(self, fix, s):
        """(3,) per-axis ENU 1-sigma (incl. DOP and multipath) for fix type and sky view."""
        if fix == FIX_NONE:
            return np.full(3, np.inf)
        sh, vf, _, _, smp = self.fix_params[fix]
        dop = 1.0 / math.sqrt(max(s, 0.25))
        base = dop * np.array([sh, sh, sh * vf])
        mp = smp * max(1.0 - s, 0.0)
        return np.sqrt(base ** 2 + mp ** 2)

    def update(self, t, robot, env=None):
        dt = (1.0 / self.rate_hz) if self._t_last is None else max(t - self._t_last, 0.0)
        self._t_last = t
        R, p = sensor_world_RT(self, robot)
        s = self.sky_view(env, p, t)
        self._step_fix(s, dt)
        fix = self.fix
        nsat = int(self.rng.binomial(self.n_open, min(max(s, 0.0), 1.0)))
        hdr = Header(t, self.frame_id)
        if fix == FIX_NONE:
            nan = float("nan")
            return NavSatMsg(hdr, nan, nan, nan, np.full(3, np.nan), np.eye(3) * 1e6, FIX_NONE, nsat)
        sh, vf, tau, w, smp = self.fix_params[fix]
        if self.correlated:
            self.gm.tau = tau
        xi = self.gm.step(dt)
        xm = self.gm_mp.step(dt)
        dop = 1.0 / math.sqrt(max(s, 0.25))
        base = dop * np.array([sh, sh, sh * vf])
        n = self.rng.standard_normal(3)
        mp = smp * max(1.0 - s, 0.0)
        err = base * (math.sqrt(1 - w) * xi + math.sqrt(w) * n) + mp * xm
        self.last_error = err
        meas = p + err
        lat, lon, h = self.enu.enu_to_geodetic(meas)
        cov = np.diag(base ** 2 + mp ** 2)
        return NavSatMsg(hdr, lat, lon, h, meas, cov, fix, nsat)
