"""Per-robot state estimator: 15-state error-state EKF. OWNER: sensors team.

Nominal state: p (world, m), v (world, m/s), R (base_link -> world),
b_a (m/s^2, base frame), b_g (rad/s, base frame).
Error state dx = [dp, dv, dtheta (local/body), db_a, db_g] (15), with
R_true = R_hat Exp(dtheta)  (Sola, "Quaternion kinematics for the
error-state Kalman filter", arXiv:1711.02508, 2017, sec. 5 & 7).

Sensors fused (dispatched on message type in ``on_msg(name, msg)``):
  ImuMsg       predict (specific force + gyro, rotated by the IMU mount
               rotation; lever arm neglected). Optional AHRS yaw (magnetometer)
               pseudo-measurement every ``ahrs_yaw_every`` IMU messages.
  OdometryMsg  body velocity update [vx_odom, 0, 0] = R^T v (wheel speed +
               non-holonomic vy = vz = 0 constraint, sigma_nh 0.05 m/s).
  NavSatMsg    antenna position update p + R r_ant (fix_type 0 skipped),
               chi-square gated (99.9 %); R = msg.covariance * gnss_r_scale.
  AltitudeMsg  barometric z update (drones).
Without any IMU (e.g. IMU disabled) the filter falls back to a kinematic
predict driven by the odometry twist.

Process noise (continuous densities) default to the IMU preset used by the
``imu`` sensor (``imu_preset``), so the filter is statistically matched:
  velocity: VRW^2, attitude: ARW^2, bias random walk sized so that bias
  Gauss-Markov drift over its correlation time is covered.

API: ``Estimator(cfg, spec)``, ``reset(pose, cov=None)``, ``on_msg(name, msg)``,
``pose_est: Pose``, ``cov`` (6,6) [x,y,z, rot_x,rot_y,rot_z] (attitude error
rotated into the world frame, rad^2), ``twist_est: Twist`` (linear in body
frame, angular = bias-corrected gyro), ``state`` (p, v, R, ba, bg) and
``P`` (15,15). Numerically: Joseph-form updates, symmetrisation, P floor.
Cost: ~15-25 us per IMU predict (numba-jitted) on the target machine.
"""
from __future__ import annotations

import math

import numpy as np

from agsim.core.types import Pose, Twist
from agsim.sensors.common import GRAVITY, matrix_to_rpy, quat_to_matrix, so3_exp
from agsim.sensors.imu import GM_PLATEAU, GM_TAU_FACTORS, IMU_PRESETS
from agsim.sensors.msgs import AltitudeMsg, ImuMsg, NavSatMsg, OdometryMsg

from agsim.sensors.estimation_jit import njit


@njit(cache=True)
def _predict(p, v, R, ba, bg, P, am, wm, dt, q_a, q_g, q_ba, q_bg, g):
    """In-place ES-EKF propagation by dt with IMU sample (am, wm) (base frame)."""
    a_b = am - ba
    w_b = wm - bg
    a_w = R @ a_b
    a_w[2] -= g
    for i in range(3):
        p[i] += v[i] * dt + 0.5 * a_w[i] * dt * dt
        v[i] += a_w[i] * dt
    # rotation increment (Rodrigues)
    phi = w_b * dt
    th = math.sqrt(phi[0] ** 2 + phi[1] ** 2 + phi[2] ** 2)
    K = np.zeros((3, 3))
    K[0, 1] = -phi[2]; K[0, 2] = phi[1]; K[1, 0] = phi[2]
    K[1, 2] = -phi[0]; K[2, 0] = -phi[1]; K[2, 1] = phi[0]
    if th < 1e-8:
        dR = np.eye(3) + K + 0.5 * K @ K
    else:
        dR = np.eye(3) + (math.sin(th) / th) * K + ((1 - math.cos(th)) / (th * th)) * K @ K
    Rn = R @ dR
    # F
    F = np.eye(15)
    Ax = np.zeros((3, 3))
    Ax[0, 1] = -a_b[2]; Ax[0, 2] = a_b[1]; Ax[1, 0] = a_b[2]
    Ax[1, 2] = -a_b[0]; Ax[2, 0] = -a_b[1]; Ax[2, 1] = a_b[0]
    RA = R @ Ax
    for i in range(3):
        F[i, 3 + i] = dt
        for j in range(3):
            F[3 + i, 6 + j] = -RA[i, j] * dt
            F[3 + i, 9 + j] = -R[i, j] * dt
            F[6 + i, 6 + j] = dR[j, i]
        F[6 + i, 12 + i] = -dt
    Pn = F @ P @ F.T
    for i in range(3):
        Pn[3 + i, 3 + i] += q_a * dt
        Pn[6 + i, 6 + i] += q_g * dt
        Pn[9 + i, 9 + i] += q_ba * dt
        Pn[12 + i, 12 + i] += q_bg * dt
    P[:, :] = 0.5 * (Pn + Pn.T)
    R[:, :] = Rn


def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


class Estimator:
    def __init__(self, cfg: dict | None = None, spec=None):
        cfg = dict(cfg or {})
        self.cfg = cfg
        self.spec = spec
        kind = getattr(spec, "kind", "") or ""
        preset = cfg.get("imu_preset", "bmi088" if "drone" in kind else "adis16470")
        ip = dict(IMU_PRESETS[preset])
        ip.update({k: v for k, v in cfg.get("imu", {}).items() if k in ip})
        inflate = float(cfg.get("process_noise_scale", 1.5))
        self.q_a = inflate * ip["accel_noise_density"] ** 2
        self.q_g = inflate * ip["gyro_noise_density"] ** 2
        # bias random-walk density covering the GM-sum drift: sum 2 sigma_i^2 / tau_i
        sb_a = ip["accel_bias_instability"] / GM_PLATEAU
        sb_g = ip["gyro_bias_instability"] / GM_PLATEAU
        inv = sum(1.0 / f for f in GM_TAU_FACTORS)
        self.q_ba = float(cfg.get("q_accel_bias", 2 * sb_a ** 2 * inv / ip["accel_bias_tau"]))
        self.q_bg = float(cfg.get("q_gyro_bias", 2 * sb_g ** 2 * inv / ip["gyro_bias_tau"]))
        n = len(GM_TAU_FACTORS)
        self.sig_ba0 = math.sqrt(ip["accel_turn_on_bias"] ** 2 + n * sb_a ** 2) * 1.5
        self.sig_bg0 = math.sqrt(ip["gyro_turn_on_bias"] ** 2 + n * sb_g ** 2) * 1.5
        self.imu_R = np.asarray(cfg.get("imu_mount_R", np.eye(3)), float)
        self.gnss_lever = np.asarray(cfg.get("gnss_lever_arm", (0.0, 0.0, 0.0)), float)
        self.gnss_r_scale = float(cfg.get("gnss_r_scale", 1.5))
        self.gate = float(cfg.get("gnss_gate_chi2", 16.27))     # chi2(3) 99.9 %
        self.gnss_corr_scale = float(cfg.get("gnss_corr_scale", 25.0))
        # barometer offset (Gauss-Markov bias of the pressure altitude, BaroSensor
        # bias_sigma/bias_tau): tracked by a scalar filter outside the 15-state core
        # (Schmidt-style: baro updates use alt - b_hat with R + P_b).
        self.baro_bias_sigma = float(cfg.get("baro_bias_sigma", 0.5))
        self.baro_bias_tau = float(cfg.get("baro_bias_tau", 300.0))
        self.sig_nh = float(cfg.get("nonholonomic_sigma", 0.05))
        self.odom_r_scale = float(cfg.get("odom_r_scale", 1.0))
        # considered (not estimated) time-correlated wheel-radius / slip scale error:
        # adds (sigma_s |v|)^2 * n_corr to R_vx (n_corr ~ samples per correlation window)
        self.odom_scale_sigma = float(cfg.get("odom_scale_sigma", 0.02))
        self.odom_corr_n = float(cfg.get("odom_corr_n", 10.0))
        # AHRS heading: magnetometer residual bias is correlated -> never let the
        # filter's yaw variance drop below yaw_floor^2 through AHRS updates
        self.ahrs_yaw_floor = float(cfg.get("ahrs_yaw_floor", 2.0 * math.pi / 180))
        self.use_ahrs_yaw = bool(cfg.get("use_ahrs_yaw", True))
        self.ahrs_every = int(cfg.get("ahrs_yaw_every", 20))
        self.ahrs_yaw_sigma = cfg.get("ahrs_yaw_sigma")          # None -> msg cov
        self.max_dt = float(cfg.get("max_imu_dt", 0.1))
        self.g = GRAVITY
        self.reset(Pose())

    # ------------------------------------------------------------ lifecycle
    def reset(self, pose: Pose, cov: np.ndarray | None = None, vel=None) -> None:
        self.p = pose.position.astype(float).copy()
        self.v = np.zeros(3) if vel is None else np.asarray(vel, float).copy()
        self.R = pose.rotation_matrix().copy()
        self.ba = np.zeros(3)
        self.bg = np.zeros(3)
        P = np.zeros((15, 15))
        d = np.r_[[0.02] * 3, [0.05] * 3, [0.5 * math.pi / 180] * 2, [2 * math.pi / 180],
                  [self.sig_ba0] * 3, [self.sig_bg0] * 3]
        P[np.diag_indices(15)] = d ** 2
        if cov is not None:
            cov = np.asarray(cov, float)
            P[: cov.shape[0], : cov.shape[1]] = cov
        self.P = P
        self._t_imu = None
        self._w = np.zeros(3)
        self._n_imu = 0
        self._imu_seen = False
        self._t_odom = None
        self._gnss_rejects = 0
        self._bb = None                     # baro bias estimate (m), initialised on first baro
        self._gnss_ok = None                # (stamp, z variance) of the last accepted GNSS fix
        self._Pb = self.baro_bias_sigma ** 2
        self._t_baro = None
        self.n_updates = {"imu": 0, "odom": 0, "gnss": 0, "baro": 0, "ahrs": 0, "gnss_rejected": 0}

    # ------------------------------------------------------------ outputs
    @property
    def pose_est(self) -> Pose:
        r, pch, y = matrix_to_rpy(self.R)
        return Pose(float(self.p[0]), float(self.p[1]), float(self.p[2]), r, pch, y)

    @property
    def cov(self) -> np.ndarray:
        C = np.zeros((6, 6))
        C[:3, :3] = self.P[:3, :3]
        C[3:, 3:] = self.R @ self.P[6:9, 6:9] @ self.R.T
        C[:3, 3:] = self.P[:3, 6:9] @ self.R.T
        C[3:, :3] = C[:3, 3:].T
        return C

    @property
    def twist_est(self) -> Twist:
        vb = self.R.T @ self.v
        return Twist(*vb, *self._w)

    @property
    def state(self) -> dict:
        return {"p": self.p.copy(), "v": self.v.copy(), "R": self.R.copy(),
                "ba": self.ba.copy(), "bg": self.bg.copy()}

    # ------------------------------------------------------------ core
    def _inject(self, dx):
        self.p += dx[0:3]
        self.v += dx[3:6]
        self.R = self.R @ so3_exp(dx[6:9])
        self.ba += dx[9:12]
        self.bg += dx[12:15]

    def _update(self, r, H, Rm, gate=None):
        S = H @ self.P @ H.T + Rm
        try:
            Si = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return False
        if gate is not None:
            d2 = float(r @ Si @ r)
            if d2 > gate:
                return False
        K = self.P @ H.T @ Si
        dx = K @ r
        IKH = np.eye(15) - K @ H
        P = IKH @ self.P @ IKH.T + K @ Rm @ K.T
        self.P = 0.5 * (P + P.T)
        np.fill_diagonal(self.P, np.maximum(np.diag(self.P), 1e-12))
        self._inject(dx)
        return True

    def predict_imu(self, am, wm, dt):
        if dt <= 0:
            return
        dt = min(dt, self.max_dt)
        _predict(self.p, self.v, self.R, self.ba, self.bg, self.P, am, wm, dt,
                 self.q_a, self.q_g, self.q_ba, self.q_bg, self.g)
        self._w = wm - self.bg

    # ------------------------------------------------------------ dispatch
    def on_msg(self, name: str, msg) -> None:
        if isinstance(msg, ImuMsg):
            self._on_imu(msg)
        elif isinstance(msg, OdometryMsg):
            self._on_odom(msg)
        elif isinstance(msg, NavSatMsg):
            self._on_gnss(msg)
        elif isinstance(msg, AltitudeMsg):
            self._on_baro(msg)

    def _on_imu(self, msg: ImuMsg):
        t = msg.header.stamp
        am = self.imu_R @ np.asarray(msg.linear_acceleration, float)
        wm = self.imu_R @ np.asarray(msg.angular_velocity, float)
        self._imu_seen = True
        if self._t_imu is not None:
            self.predict_imu(am, wm, t - self._t_imu)
        self._t_imu = t
        self._w = wm - self.bg
        self.n_updates["imu"] += 1
        self._n_imu += 1
        if self.use_ahrs_yaw and self._n_imu % self.ahrs_every == 0:
            Ra = quat_to_matrix(msg.orientation) @ self.imu_R.T
            yaw_m = math.atan2(Ra[1, 0], Ra[0, 0])
            var = float(self.ahrs_yaw_sigma ** 2) if self.ahrs_yaw_sigma is not None \
                else float(np.asarray(msg.orientation_cov)[2, 2])
            if var < 0.5 and self._yaw_var() > self.ahrs_yaw_floor ** 2:
                self._yaw_update(yaw_m, var)

    def _yaw_jac(self):
        R = self.R
        den = R[0, 0] ** 2 + R[1, 0] ** 2
        dR10 = np.array([0.0, -R[1, 2], R[1, 1]])
        dR00 = np.array([0.0, -R[0, 2], R[0, 1]])
        return (R[0, 0] * dR10 - R[1, 0] * dR00) / max(den, 1e-9)

    def _yaw_var(self):
        J = self._yaw_jac()
        return float(J @ self.P[6:9, 6:9] @ J)

    def _yaw_update(self, yaw_m, var):
        R = self.R
        yaw = math.atan2(R[1, 0], R[0, 0])
        den = R[0, 0] ** 2 + R[1, 0] ** 2
        if den < 1e-6:
            return
        # d yaw / d dtheta for R' = R (I + [dth]x)
        dR10 = np.array([0.0, -R[1, 2], R[1, 1]])
        dR00 = np.array([0.0, -R[0, 2], R[0, 1]])
        J = (R[0, 0] * dR10 - R[1, 0] * dR00) / den
        H = np.zeros((1, 15)); H[0, 6:9] = J
        r = np.array([(yaw_m - yaw + math.pi) % (2 * math.pi) - math.pi])
        if self._update(r, H, np.array([[var]])):
            self.n_updates["ahrs"] += 1

    def _on_odom(self, msg: OdometryMsg):
        tw = np.asarray(msg.twist, float)
        tcov = np.asarray(getattr(msg, "twist_cov", np.eye(6) * 1e-2), float)
        if not self._imu_seen:                      # kinematic fallback predict
            t = msg.header.stamp
            if self._t_odom is not None:
                dt = min(max(t - self._t_odom, 0.0), 0.5)
                self.R = self.R @ so3_exp(np.array([0.0, 0.0, tw[5] * dt]))
                self.v = self.R @ np.array([tw[0], 0.0, 0.0])
                self.p += self.v * dt
                Q = np.zeros(15)
                Q[0:3] = (0.05 + 0.05 * abs(tw[0])) ** 2 * dt
                Q[8] = (0.02 + 0.1 * abs(tw[5])) ** 2 * dt
                self.P += np.diag(Q)
            self._t_odom = msg.header.stamp
        vb = self.R.T @ self.v
        r = np.array([tw[0], 0.0, 0.0]) - vb
        H = np.zeros((3, 15))
        H[:, 3:6] = self.R.T
        H[:, 6:9] = _skew(vb)
        rvx = tcov[0, 0] * self.odom_r_scale + (self.odom_scale_sigma * tw[0]) ** 2 * self.odom_corr_n
        Rm = np.diag([rvx, self.sig_nh ** 2, self.sig_nh ** 2])
        if self._update(r, H, Rm):
            self.n_updates["odom"] += 1

    def _on_gnss(self, msg: NavSatMsg):
        if msg.fix_type == 0 or not np.all(np.isfinite(msg.enu)):
            return
        la = self.gnss_lever
        h = self.p + self.R @ la
        r = np.asarray(msg.enu, float) - h
        H = np.zeros((3, 15))
        H[:, 0:3] = np.eye(3)
        if la.any():
            H[:, 6:9] = -self.R @ _skew(la)
        Rm = np.asarray(msg.covariance, float) * self.gnss_r_scale
        if msg.fix_type != 4:
            # non-RTK-fixed errors are Gauss-Markov correlated over ~1 min (multipath,
            # float ambiguities): consecutive 10 Hz fixes are NOT independent, so treating
            # them as such shrank P to ~8 cm while the true error was 0.3 m. Inflate R by
            # ~the number of correlated samples the filter would otherwise average.
            Rm = Rm * self.gnss_corr_scale
        gate = self.gate if self._gnss_rejects < 10 else None
        if self._update(r, H, Rm, gate):
            self._gnss_rejects = 0
            self.n_updates["gnss"] += 1
            self._gnss_ok = (float(msg.header.stamp), float(Rm[2, 2]))
        else:
            self._gnss_rejects += 1
            self.n_updates["gnss_rejected"] += 1
            if self._gnss_rejects >= 10:                # persistent: inflate P and accept
                self.P[0:3, 0:3] += np.diag(np.maximum(r * r, 0.01))

    def _on_baro(self, msg: AltitudeMsg):
        """Baro = z + b + noise, b a slow Gauss-Markov offset (~0.5 m). Fusing it as an
        absolute altitude made z follow the baro bias as soon as GNSS degraded to float
        (0.8 m z error under the canopy -> duplicate fruit tracks, missed drone picks).
        Now b is estimated while z is well known (RTK) and the core update uses
        alt - b_hat with variance var + P_b, i.e. the baro acts as a relative sensor."""
        alt, var = float(msg.altitude), float(msg.variance)
        # AltitudeMsg.variance = white + bias variance (BaroSensor); the bias part is
        # carried by P_b here, so only the white part is per-sample noise
        var = max(var - self.baro_bias_sigma ** 2, 0.03 ** 2)
        t = float(msg.header.stamp)
        if self._bb is None:
            # zero-mean GM prior (initialising from alt - z_est would correlate b with the
            # initial z error, which this Schmidt-style filter can not represent)
            self._bb, self._Pb = 0.0, self.baro_bias_sigma ** 2
        elif self._t_baro is not None:
            dt = min(max(t - self._t_baro, 0.0), 1.0)
            a = math.exp(-dt / self.baro_bias_tau)
            self._bb *= a
            self._Pb = a * a * self._Pb + (1 - a * a) * self.baro_bias_sigma ** 2
        self._t_baro = t
        # 1) bias update from the current z estimate (correlation with the core ignored),
        # only while an accepted GNSS fix pins z (else the bias would absorb INS drift)
        g = getattr(self, "_gnss_ok", None)
        if g is not None and t - g[0] < 1.0 and g[1] < 0.15 ** 2:
            rb = alt - self.p[2] - self._bb
            kb = self._Pb / (self._Pb + var + self.P[2, 2])
            self._bb += kb * rb
            self._Pb *= (1 - kb)
        # 2) core update with the de-biased altitude
        H = np.zeros((1, 15)); H[0, 2] = 1.0
        r = np.array([alt - self._bb - self.p[2]])
        if self._update(r, H, np.array([[var + self._Pb]])):
            self.n_updates["baro"] += 1
