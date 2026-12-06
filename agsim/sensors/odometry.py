"""Wheel / track odometry. OWNER: sensors team.

Models what an encoder-based odometry node reports for a skid-steer,
tracked or Ackermann base: a body twist (vx, wz; vy = vz = 0 because
encoders cannot observe lateral slip) and a planar dead-reckoned pose
obtained by integrating that twist (``odom`` frame coincides with ``map``
at the first update, z/roll/pitch reported 0).

Error model, applied to the TRUE body twist (robot.state.twist, body frame):

  vx_m = vx (1 + k_v + e_slip) + n_v,      e_slip ~ N(0, (c_slip * slip)^2)
  wz_m = wz (1 + k_w)          + n_w
  slip = |vy| / max(|v|, 0.1) + c_turn * |wz| * B / 2 / max(|vx|, 0.1)   (proxy)

  * k_v: residual effective wheel-radius error, random constant per robot
    (1-sigma 1 % wheels, 2 % tracks; tyre/track wear and load).
  * k_w: residual error of the calibrated ICR / effective track-width
    expansion factor chi (Mandow et al., "Experimental kinematics for
    wheeled skid-steer mobile robots", IROS 2007: chi ~ 1.5 Pioneer 3-AT;
    Martinez et al., "Approximating kinematics for tracked mobile robots",
    IJRR 24(10) 2005: tracked chi depends on terrain). Residual after
    calibration: 1-sigma 3 % (ackermann), 6 % (skid-steer wheels), 12 % (tracks).
    k_w also drifts slowly with terrain (GM, tau 20 s, same sigma/2).
  * n_v, n_w: encoder quantisation/vibration white noise (0.01 m/s, 0.01 rad/s;
    tracks x2).
  * slip-dependent longitudinal noise c_slip (0.3 wheels, 0.6 tracks).

Reported covariance grows with travelled distance / rotation (variance
k_d * |ds| and k_y * |dyaw|) — consumers (EKF) should prefer ``twist``.
Kinds: 'tank'/'tracked' -> tracked preset; 'large_4w'/'ackermann' ->
ackermann; others -> skid_wheel. Drones have no odometry.
"""
from __future__ import annotations

import math

import numpy as np

from agsim.core.registry import register
from agsim.sensors.base import Sensor
from agsim.sensors.common import GaussMarkov
from agsim.sensors.msgs import Header, OdometryMsg

ODOM_PRESETS = {
    #            k_v     k_w    n_v    n_w   c_slip c_turn
    "ackermann": (0.010, 0.03, 0.01, 0.01, 0.2, 0.1),
    "skid_wheel": (0.010, 0.06, 0.01, 0.01, 0.3, 0.3),
    "tracked": (0.020, 0.12, 0.02, 0.02, 0.6, 0.5),
}


def preset_for_kind(kind: str) -> str:
    k = (kind or "").lower()
    if "tank" in k or "track" in k:
        return "tracked"
    if "large" in k or "acker" in k:
        return "ackermann"
    return "skid_wheel"


@register("sensor", "wheel_odom")
class WheelOdometry(Sensor):
    msg_type = OdometryMsg
    topic_suffix = "odom"

    def __init__(self, cfg, name="wheel_odom", mount_xyz=(0, 0, 0), mount_rpy=(0, 0, 0), rng=None):
        cfg = dict(cfg)
        cfg.setdefault("rate_hz", 50.0)
        cfg.setdefault("frame_id", "odom")
        super().__init__(cfg, name, mount_xyz, mount_rpy, rng)
        self.preset = cfg.get("preset", "skid_wheel")
        kv, kw, nv, nw, cs, ct = ODOM_PRESETS[self.preset]
        self.sig_kv = float(cfg.get("scale_error_v", kv))
        self.sig_kw = float(cfg.get("scale_error_w", kw))
        self.n_v = float(cfg.get("noise_v", nv))
        self.n_w = float(cfg.get("noise_w", nw))
        self.c_slip = float(cfg.get("slip_noise", cs))
        self.c_turn = float(cfg.get("turn_slip", ct))
        self.track_width = float(cfg.get("track_width", 0.6))
        self.k_dist = float(cfg.get("cov_per_m", (2 * kv) ** 2))
        self.k_yaw = float(cfg.get("cov_per_rad", (2 * kw) ** 2))
        self.child_frame_id = cfg.get("child_frame_id", "base_link")
        self.ideal = bool(cfg.get("ideal", False))
        self.reset()

    def reset(self):
        super().reset()
        self.k_v = 0.0 if self.ideal else self.sig_kv * self.rng.standard_normal()
        self.k_w0 = 0.0 if self.ideal else self.sig_kw * self.rng.standard_normal()
        self.gm_w = GaussMarkov(0.0 if self.ideal else self.sig_kw / 2, 20.0, self.rng, dim=1)
        self._pose = None
        self._prev = None
        self._t_last = None
        self._cov = np.zeros(6)

    def measure_twist(self, tw, dt):
        vx, vy, wz = tw[0], tw[1], tw[5]
        if self.ideal:
            return np.array([vx, 0.0, 0.0, 0.0, 0.0, wz])
        vabs = math.hypot(vx, vy)
        slip = abs(vy) / max(vabs, 0.1) + self.c_turn * abs(wz) * 0.5 * self.track_width / max(abs(vx), 0.1)
        slip = min(slip, 1.0)
        n = self.rng.standard_normal(3)
        k_w = self.k_w0 + self.gm_w.step(dt)[0]
        vm = vx * (1 + self.k_v + self.c_slip * slip * n[0]) + self.n_v * n[1]
        wm = wz * (1 + k_w) + self.n_w * n[2]
        return np.array([vm, 0.0, 0.0, 0.0, 0.0, wm])

    def update(self, t, robot, env=None):
        st = robot.state
        tw = st.twist.as_array() if hasattr(st.twist, "as_array") else np.asarray(st.twist, float)
        if self._pose is None:
            p = st.pose
            self._pose = np.array([p.x, p.y, p.yaw])
            self._t_last = t
            meas = self.measure_twist(tw, 1.0 / self.rate_hz)
            self._prev = meas
        else:
            dt = max(t - self._t_last, 0.0)
            self._t_last = t
            meas = self.measure_twist(tw, dt)
            # midpoint integration of the measured twist
            v = 0.5 * (meas[0] + self._prev[0])
            w = 0.5 * (meas[5] + self._prev[5])
            yaw_mid = self._pose[2] + 0.5 * w * dt
            self._pose[0] += v * math.cos(yaw_mid) * dt
            self._pose[1] += v * math.sin(yaw_mid) * dt
            self._pose[2] = (self._pose[2] + w * dt + math.pi) % (2 * math.pi) - math.pi
            ds, dyaw = abs(v * dt), abs(w * dt)
            self._cov[0] += self.k_dist * ds + 1e-9
            self._cov[1] += self.k_dist * ds + 1e-9
            self._cov[5] += self.k_yaw * dyaw + 1e-9
            self._prev = meas
        cov = np.diag(np.maximum(self._cov, 1e-6))
        pose = np.array([self._pose[0], self._pose[1], 0.0, 0.0, 0.0, self._pose[2]])
        tcov = np.diag([self.n_v ** 2 + (self.sig_kv * abs(meas[0])) ** 2 + 1e-6,
                                 1e-6, 1e-6, 1e-6, 1e-6,
                                 self.n_w ** 2 + (self.sig_kw * abs(meas[5])) ** 2 + 1e-6])
        return OdometryMsg(Header(t, self.frame_id), self.child_frame_id, pose, meas,
                           pose_cov=cov, twist_cov=tcov)
