"""6-axis MEMS IMU + on-board AHRS. OWNER: sensors team.

Error model (per axis, IMU frame = mount frame), following IEEE Std 952-1997
/ IEEE Std 1554-2005 terminology and Allan-variance relations:

  y = sat(quant( (I + S + M) * x_true + b_on + b_gm(t) + n_w ))

  * n_w        white noise. Angle/velocity random walk N (units/sqrt(s) ==
               units/s/sqrt(Hz)); discrete std for a sample that averages over
               the interval dt is N / sqrt(dt). Allan deviation at tau=1 s == N.
  * b_on       turn-on (repeatability) bias, random constant per power-up.
  * b_gm       in-run bias instability (flicker / 1/f bias noise),
               approximated by the sum of three first-order Gauss-Markov
               processes with correlation times tau_b * (0.1, 1, 10) and equal
               stationary std sigma_b each. Their summed Allan deviation is a
               plateau of height 0.74 sigma_b (+-4 %) for 0.2 tau_b <= T <= 20 tau_b
               (verified numerically), so sigma_b = B / 0.74 reproduces a
               datasheet "in-run bias stability" B (= Allan-deviation floor,
               ADI convention).
  * S, M       scale-factor error (diag) and axis misalignment (off-diag),
               random constants per instance.
  * quant/sat  16-bit ADC quantisation at the configured full-scale range.

Presets (datasheet typical values):
  "bmi088"    Bosch BMI088 datasheet BST-BMI088-DS001 (rev 1.x):
              gyro noise density 0.014 deg/s/sqrt(Hz), bias stability 2 deg/h,
              zero-rate offset +-1 deg/s (we use 3-sigma; post-calibration
              residual 0.1 deg/s), sensitivity tolerance +-1 %;
              accel noise density 175 ug/sqrt(Hz) (x,y), offset +-20 mg (3-sigma;
              residual 5 mg), range +-24 g (used as configured by PX4; 6 g clipped
              collision stops -> INS velocity error, 2026-12-06).  Accel bias stability not
              in datasheet; 40 ug used (typical consumer MEMS).
  "adis16470" Analog Devices ADIS16470 datasheet (rev. C): gyro ARW
              0.34 deg/sqrt(h), in-run bias stability 8 deg/h, accel VRW
              0.037 m/s/sqrt(h), in-run bias stability 13 ug; factory calibrated
              (sensitivity error ~0.1 %, misalignment ~0.05 deg).

Specific force: ``robot.state.accel_body`` is the specific force (a - g) of
base_link in base_link axes per the robot contract (+9.81 m/s^2 on z at
rest). Set cfg ``accel_includes_gravity: false`` if a robot provides pure
kinematic acceleration. Lever-arm terms w x (w x r) + dw/dt x r are added for
the mount offset r.

AHRS orientation (``ImuMsg.orientation``): an explicit complementary filter
(Mahony, Hamel & Pflimlin, IEEE TAC 53(5) 2008) run on the *noisy* gyro +
accelerometer (+ optional magnetometer heading with noise and a slowly
varying hard/soft-iron residual, typical post-calibration heading accuracy
1-3 deg, e.g. Bosch BMM150 + fusion app note). Without a magnetometer the
yaw drifts with the gyro bias. Orientation = IMU frame in world (x,y,z,w).

Message rate defaults to 200 Hz. If the sim step is coarser than 1/rate
the message represents the average over the elapsed interval (noise scaled
with the true dt), so statistics stay correct.
"""
from __future__ import annotations

import math

import numpy as np

from agsim.core.registry import register
from agsim.core.types import rpy_to_matrix
from agsim.sensors.base import Sensor
from agsim.sensors.common import GRAVITY, GaussMarkov, init_mount
from agsim.sensors.estimation_jit import njit
from agsim.sensors.msgs import Header, ImuMsg

DEG = math.pi / 180.0
UG = 1e-6 * GRAVITY

IMU_PRESETS: dict[str, dict] = {
    "bmi088": dict(
        gyro_noise_density=0.014 * DEG,          # rad/s/sqrt(Hz)  (= ARW, rad/sqrt(s))
        gyro_bias_instability=2.0 * DEG / 3600,  # rad/s  (Allan floor)
        gyro_bias_tau=100.0,                     # s
        gyro_turn_on_bias=0.1 * DEG,             # rad/s, 1-sigma residual after startup cal
        gyro_scale_error=0.01 / 3,               # 1-sigma (datasheet +-1 % as 3-sigma)
        gyro_misalignment=0.002,                 # rad 1-sigma (cross-axis ~ +-0.5 %)
        gyro_range=2000 * DEG,
        accel_noise_density=175 * UG,            # m/s^2/sqrt(Hz)
        accel_bias_instability=40 * UG,          # m/s^2
        accel_bias_tau=100.0,
        accel_turn_on_bias=5e-3 * GRAVITY,       # residual after cal (datasheet +-20 mg raw)
        accel_scale_error=0.01 / 3,
        accel_misalignment=0.002,
        accel_range=24 * GRAVITY,
        bits=16,
    ),
    "adis16470": dict(
        gyro_noise_density=0.34 * DEG / 60.0,    # 0.34 deg/sqrt(h) -> rad/sqrt(s)
        gyro_bias_instability=8.0 * DEG / 3600,
        gyro_bias_tau=100.0,
        gyro_turn_on_bias=0.05 * DEG,
        gyro_scale_error=0.001,
        gyro_misalignment=0.05 * DEG,
        gyro_range=2000 * DEG,
        accel_noise_density=0.037 / 60.0,        # 0.037 m/s/sqrt(h) -> m/s^2/sqrt(Hz)
        accel_bias_instability=13 * UG,
        accel_bias_tau=100.0,
        accel_turn_on_bias=2e-3 * GRAVITY,
        accel_scale_error=0.001,
        accel_misalignment=0.05 * DEG,
        accel_range=40 * GRAVITY,
        bits=32,                                 # 32-bit burst output (16+16 bit registers)
    ),
}

GM_PLATEAU = 0.74    # Allan plateau of sum of 3 unit GMs at tau*(0.1, 1, 10)
GM_TAU_FACTORS = (0.1, 1.0, 10.0)


def imu_params(cfg: dict) -> dict:
    """Resolved IMU error parameters (preset overridden by explicit cfg keys)."""
    p = dict(IMU_PRESETS[cfg.get("preset", "bmi088")])
    for k in list(p):
        if k in cfg:
            p[k] = cfg[k]
    return p


@register("sensor", "imu")
class ImuSensor(Sensor):
    msg_type = ImuMsg
    topic_suffix = "imu"

    def __init__(self, cfg, name="imu", mount_xyz=(0, 0, 0), mount_rpy=(0, 0, 0), rng=None):
        cfg = dict(cfg)
        cfg.setdefault("rate_hz", 200.0)
        super().__init__(cfg, name, mount_xyz, mount_rpy, rng)
        init_mount(self)
        self.p = imu_params(cfg)
        self.accel_includes_gravity = bool(cfg.get("accel_includes_gravity", True))
        self.ideal = bool(cfg.get("ideal", False))
        # AHRS / magnetometer
        self.use_mag = bool(cfg.get("magnetometer", True))
        self.mag_noise = float(cfg.get("mag_heading_noise", 1.0 * DEG))        # white, per sample
        self.mag_bias_sigma = float(cfg.get("mag_heading_bias", 2.0 * DEG))    # GM residual
        self.mag_bias_tau = float(cfg.get("mag_heading_bias_tau", 600.0))
        self.ahrs_kp = float(cfg.get("ahrs_kp", 1.0))       # rad/s per unit error (tilt)
        self.ahrs_ki = float(cfg.get("ahrs_ki", 0.0))
        self.ahrs_kmag = float(cfg.get("ahrs_kmag", 0.2))
        self.ahrs_acc_gate = float(cfg.get("ahrs_acc_gate", 0.1))  # |a|/g deviation gate
        self.reset()

    # ----------------------------------------------------------------
    def reset(self):
        super().reset()
        rng, p = self.rng, self.p
        # instance constants
        self.M_g = np.eye(3) + np.diag(p["gyro_scale_error"] * rng.standard_normal(3))
        self.M_a = np.eye(3) + np.diag(p["accel_scale_error"] * rng.standard_normal(3))
        for M, s in ((self.M_g, p["gyro_misalignment"]), (self.M_a, p["accel_misalignment"])):
            off = s * rng.standard_normal(6)
            M[0, 1], M[0, 2], M[1, 0], M[1, 2], M[2, 0], M[2, 1] = off
        self.b_on_g = p["gyro_turn_on_bias"] * rng.standard_normal(3)
        self.b_on_a = p["accel_turn_on_bias"] * rng.standard_normal(3)
        # one 18-dim GM: [gyro(tau*.1), gyro(tau), gyro(tau*10), accel x3] x 3 axes
        sig = np.repeat([p["gyro_bias_instability"] / GM_PLATEAU] * 3 +
                        [p["accel_bias_instability"] / GM_PLATEAU] * 3, 3)
        tau = np.repeat([p["gyro_bias_tau"] * f for f in GM_TAU_FACTORS] +
                        [p["accel_bias_tau"] * f for f in GM_TAU_FACTORS], 3)
        self.gm_bias = GaussMarkov(sig, tau, rng, dim=18)
        self.gm_mag = GaussMarkov(self.mag_bias_sigma, self.mag_bias_tau, rng, dim=1)
        if self.ideal:
            self.M_g = np.eye(3); self.M_a = np.eye(3)
            self.b_on_g[:] = 0; self.b_on_a[:] = 0
            for gm in (self.gm_bias, self.gm_mag):
                gm.sigma[:] = 0; gm.x[:] = 0; gm.tau = gm.tau
        self.q_g = 2 * p["gyro_range"] / 2 ** p["bits"]
        self.q_a = 2 * p["accel_range"] / 2 ** p["bits"]
        self._t_last = None
        self._w_last = None
        self._R_ahrs = None
        self._n_ahrs = 0
        self._bhat = np.zeros(3)

    # ----------------------------------------------------------------
    def update(self, t, robot, env=None):
        dt = (1.0 / self.rate_hz) if self._t_last is None else (t - self._t_last)
        self._t_last = t
        dt = max(dt, 1e-4)
        st = robot.state
        ps = st.pose
        rpy = np.array([ps.roll, ps.pitch, ps.yaw])
        phi, gain = self.gm_bias.coeffs(dt)
        mphi, mgain = self.gm_mag.coeffs(dt)
        rnd = self.rng.standard_normal(26)
        p = self.p
        has_last = self._w_last is not None
        if not has_last:
            self._w_last = np.zeros(3)
        init = self._R_ahrs is None
        if init:
            self._R_ahrs = np.eye(3)
        w, f, q = _imu_kernel(
            rpy, np.asarray(st.omega_body, float), np.asarray(st.accel_body, float),
            self._R_mount, self._t_mount, self._w_last, has_last, dt, not self.accel_includes_gravity,
            self.M_g, self.M_a, self.b_on_g, self.b_on_a, self.gm_bias.x, phi, gain, rnd,
            p["gyro_noise_density"], p["accel_noise_density"], self.q_g, self.q_a,
            p["gyro_range"], p["accel_range"], self.ideal,
            self._R_ahrs, init, self.gm_mag.x, mphi[0], mgain[0], self.mag_noise, self.use_mag,
            self.ahrs_kp, self.ahrs_kmag, self.ahrs_acc_gate, self.ahrs_ki, self._bhat, GRAVITY)
        self._n_ahrs += 1
        if self._n_ahrs % 500 == 0:                # re-orthonormalise occasionally
            u, _, vt = np.linalg.svd(self._R_ahrs)
            self._R_ahrs[:, :] = u @ vt
        vg = p["gyro_noise_density"] ** 2 / dt
        va = p["accel_noise_density"] ** 2 / dt
        ys = self.mag_bias_sigma ** 2 + self.mag_noise ** 2 if self.use_mag else 1.0
        return ImuMsg(Header(t, self.frame_id), q, w, f,
                      orientation_cov=np.diag([3e-4, 3e-4, ys]),
                      angular_velocity_cov=np.eye(3) * vg,
                      linear_acceleration_cov=np.eye(3) * va)

    @property
    def true_gyro_bias(self):
        xb = self.gm_bias.x.reshape(6, 3)
        return self.b_on_g + xb[:3].sum(0)

    @property
    def true_accel_bias(self):
        xb = self.gm_bias.x.reshape(6, 3)
        return self.b_on_a + xb[3:].sum(0)


@njit(cache=True)
def _cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


@njit(cache=True)
def _rpy_R(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    R = np.empty((3, 3))
    R[0, 0] = cy * cp; R[0, 1] = cy * sp * sr - sy * cr; R[0, 2] = cy * sp * cr + sy * sr
    R[1, 0] = sy * cp; R[1, 1] = sy * sp * sr + cy * cr; R[1, 2] = sy * sp * cr - cy * sr
    R[2, 0] = -sp; R[2, 1] = cp * sr; R[2, 2] = cp * cr
    return R


@njit(cache=True)
def _exp(phi):
    th = math.sqrt(phi[0] ** 2 + phi[1] ** 2 + phi[2] ** 2)
    K = np.zeros((3, 3))
    K[0, 1] = -phi[2]; K[0, 2] = phi[1]; K[1, 0] = phi[2]
    K[1, 2] = -phi[0]; K[2, 0] = -phi[1]; K[2, 1] = phi[0]
    if th < 1e-8:
        return np.eye(3) + K + 0.5 * K @ K
    return np.eye(3) + (math.sin(th) / th) * K + ((1 - math.cos(th)) / (th * th)) * K @ K


@njit(cache=True)
def _quat(R):
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    q = np.empty(4)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q[3] = 0.25 * s; q[0] = (R[2, 1] - R[1, 2]) / s
        q[1] = (R[0, 2] - R[2, 0]) / s; q[2] = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q[3] = (R[2, 1] - R[1, 2]) / s; q[0] = 0.25 * s
        q[1] = (R[0, 1] + R[1, 0]) / s; q[2] = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q[3] = (R[0, 2] - R[2, 0]) / s; q[0] = (R[0, 1] + R[1, 0]) / s
        q[1] = 0.25 * s; q[2] = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q[3] = (R[1, 0] - R[0, 1]) / s; q[0] = (R[0, 2] + R[2, 0]) / s
        q[1] = (R[1, 2] + R[2, 1]) / s; q[2] = 0.25 * s
    q /= math.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2 + q[3] ** 2)
    if q[3] < 0:
        q = -q
    return q


@njit(cache=True)
def _imu_kernel(rpy, w_b, f_b_in, Rm, r, w_last, has_last, dt, add_g,
                M_g, M_a, b_on_g, b_on_a, xb, phi, gain, rnd, ng, na, qg, qa, rg, ra, ideal,
                R_ahrs, init_ahrs, mag_x, mphi, mgain, mag_noise, use_mag, kp, kmag, gate, ki, bhat, G):
    """One IMU sample: true kinematics -> error model -> Mahony AHRS. Updates
    xb (bias GM states), w_last, R_ahrs, mag_x, bhat in place."""
    Rb = _rpy_R(rpy[0], rpy[1], rpy[2])
    f_b = f_b_in.copy()
    if add_g:
        f_b += Rb[2, :] * G
    if r[0] != 0.0 or r[1] != 0.0 or r[2] != 0.0:
        wdot = (w_b - w_last) / dt if has_last else np.zeros(3)
        f_b = f_b + _cross(wdot, r) + _cross(w_b, _cross(w_b, r))
    w_last[:] = w_b
    w_t = Rm.T @ w_b
    f_t = Rm.T @ f_b
    R_true = Rb @ Rm
    if ideal:
        return w_t, f_t, _quat(R_true)
    for i in range(18):
        xb[i] = phi[i] * xb[i] + gain[i] * rnd[i]
    sdt = 1.0 / math.sqrt(dt)
    w = M_g @ w_t + b_on_g
    f = M_a @ f_t + b_on_a
    for i in range(3):
        w[i] += xb[i] + xb[3 + i] + xb[6 + i] + ng * sdt * rnd[18 + i]
        f[i] += xb[9 + i] + xb[12 + i] + xb[15 + i] + na * sdt * rnd[21 + i]
        w[i] = min(max(round(w[i] / qg) * qg, -rg), rg)
        f[i] = min(max(round(f[i] / qa) * qa, -ra), ra)
    # ---- Mahony AHRS
    if init_ahrs:
        R_ahrs[:, :] = R_true
        return w, f, _quat(R_true)
    R = R_ahrs
    e = np.zeros(3)
    fn = math.sqrt(f[0] ** 2 + f[1] ** 2 + f[2] ** 2)
    if fn > 1e-6 and abs(fn / G - 1.0) < gate:
        vm = f / fn
        e += _cross(vm, R[2, :].copy())
    if use_mag:
        mag_x[0] = mphi * mag_x[0] + mgain * rnd[24]
        yaw_true = math.atan2(R_true[1, 0], R_true[0, 0])
        yaw_meas = yaw_true + mag_x[0] + mag_noise * rnd[25]
        yaw_hat = math.atan2(R[1, 0], R[0, 0])
        dy = (yaw_meas - yaw_hat + math.pi) % (2 * math.pi) - math.pi
        e += (kmag / max(kp, 1e-9)) * dy * R[2, :]
    if ki > 0:
        bhat -= ki * e * dt
    Rn = R @ _exp((w + bhat + kp * e) * dt)
    R_ahrs[:, :] = Rn
    return w, f, _quat(Rn)


def allan_deviation(y: np.ndarray, dt: float, taus: np.ndarray) -> np.ndarray:
    """Overlapping Allan deviation of rate samples y (N,) at averaging times taus (s)
    (IEEE Std 952-1997 Annex C). Used by the verification tests."""
    theta = np.concatenate([[0.0], np.cumsum(y) * dt])
    N = theta.size
    out = np.full(len(taus), np.nan)
    for i, tau in enumerate(taus):
        m = int(round(tau / dt))
        if m < 1 or 2 * m >= N:
            continue
        d = theta[2 * m:] - 2 * theta[m:N - m] + theta[:N - 2 * m]
        out[i] = math.sqrt(np.mean(d * d) / (2 * (m * dt) ** 2))
    return out


def rpy_matrix(r, p, y):  # convenience re-export for tests
    return rpy_to_matrix(r, p, y)
