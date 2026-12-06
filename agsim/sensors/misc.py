"""Battery monitor, wrist force/torque sensor, barometric altimeter. OWNER: sensors team.

battery (BatteryMsg, 1 Hz)
  percentage = SOC_true + e_cc,  e_cc Gauss-Markov (sigma 1 %, tau 600 s):
    coulomb-counter / fuel-gauge accuracy ~1 % SOC (e.g. TI bq34z100 class).
  voltage = n_cells * OCV(SOC) - I * R_pack + N(0, 0.01 V)
    OCV(SOC) Li-ion cell curve of Chen & Rincon-Mora, "Accurate electrical
    battery model capable of predicting runtime and I-V performance",
    IEEE Trans. Energy Convers. 21(2) 2006:
      OCV = -1.031 e^{-35 SOC} + 3.685 + 0.2156 SOC - 0.1178 SOC^2 + 0.3201 SOC^3
  current (A, positive = discharge) = dE/dt / V from robot.state.energy_used_j,
    + N(0, 1 % of reading + 0.05 A).
  Defaults: drone 6S (n_cells 6, R_pack 0.03 ohm), ground 14S (R_pack 0.08 ohm).

ft_sensor (ForceTorqueMsg, 100 Hz) — Robotiq FT-300-S class: signal noise
  0.1 N / 0.005 N*m (1-sigma), thermal bias drift GM (0.3 N, 0.01 N*m, tau 300 s).
  Wrench = force the environment exerts on the tool, expressed in the robot
  base_link orientation at the wrist: held-fruit weight (mass * g, down),
  reaction to an active pull (-pull_force * pull_dir), or
  ``robot.state.ee_force`` (world, (3,)) if the robot provides it.
  Torque = r_tool x F with r_tool = cfg ``tool_offset`` (default 0.1 m along
  the pull direction / down).

baro (AltitudeMsg, 50 Hz) — MS5611-01BA03 class (resolution 0.012 mbar ~
  0.10 m at OSR 4096): altitude = z + b + n, n ~ N(0, 0.10^2) (+ propwash
  ``extra_noise`` default 0.1 m for drones), b Gauss-Markov (sigma 0.5 m,
  tau 300 s: weather / thermal drift). pressure from the ISA barometric
  formula at h0 + altitude. Reported variance = sigma_n^2 + sigma_b^2.
"""
from __future__ import annotations

import math

import numpy as np

from agsim.core.registry import register
from agsim.sensors.base import Sensor
from agsim.sensors.common import GRAVITY, GaussMarkov
from agsim.sensors.msgs import AltitudeMsg, BatteryMsg, ForceTorqueMsg, Header


def li_ion_ocv(soc):
    soc = np.clip(np.asarray(soc, float), 0.0, 1.0)
    return -1.031 * np.exp(-35 * soc) + 3.685 + 0.2156 * soc - 0.1178 * soc ** 2 + 0.3201 * soc ** 3


@register("sensor", "battery")
class BatterySensor(Sensor):
    msg_type = BatteryMsg
    topic_suffix = "battery"

    def __init__(self, cfg, name="battery", mount_xyz=(0, 0, 0), mount_rpy=(0, 0, 0), rng=None):
        cfg = dict(cfg)
        cfg.setdefault("rate_hz", 1.0)
        super().__init__(cfg, name, mount_xyz, mount_rpy, rng)
        self.n_cells = int(cfg.get("n_cells", 14))
        self.r_pack = float(cfg.get("r_pack", 0.08))
        self.soc_sigma = float(cfg.get("soc_error", 0.01))
        self.reset()

    def reset(self):
        super().reset()
        self.gm = GaussMarkov(self.soc_sigma, 600.0, self.rng, dim=1)
        self._t = None
        self._e = None
        self._i = 0.0

    def update(self, t, robot, env=None):
        st = robot.state
        soc = float(st.battery)
        e = float(getattr(st, "energy_used_j", 0.0))
        dt = 0.0 if self._t is None else t - self._t
        v_oc = self.n_cells * float(li_ion_ocv(soc))
        if dt > 0 and self._e is not None:
            self._i = max((e - self._e) / dt, 0.0) / max(v_oc, 1e-3)
        self._t, self._e = t, e
        i_meas = self._i * (1 + 0.01 * self.rng.standard_normal()) + 0.05 * self.rng.standard_normal()
        v = v_oc - self._i * self.r_pack + 0.01 * self.rng.standard_normal()
        pct = float(np.clip(soc + self.gm.step(max(dt, 0.0))[0], 0.0, 1.0))
        return BatteryMsg(Header(t, self.frame_id), pct, float(v), float(i_meas))


@register("sensor", "ft_sensor")
class ForceTorqueSensor(Sensor):
    msg_type = ForceTorqueMsg
    topic_suffix = "wrist_ft"

    def __init__(self, cfg, name="ft_sensor", mount_xyz=(0, 0, 0), mount_rpy=(0, 0, 0), rng=None):
        cfg = dict(cfg)
        cfg.setdefault("rate_hz", 100.0)
        super().__init__(cfg, name, mount_xyz, mount_rpy, rng)
        self.f_noise = float(cfg.get("force_noise", 0.1))
        self.t_noise = float(cfg.get("torque_noise", 0.005))
        self.tool_offset = float(cfg.get("tool_offset", 0.1))
        self.reset()

    def reset(self):
        super().reset()
        self.gm_f = GaussMarkov(0.3, 300.0, self.rng)
        self.gm_t = GaussMarkov(0.01, 300.0, self.rng)
        self._t = None

    def true_wrench_world(self, robot, env):
        st = robot.state
        ext = getattr(st, "ee_force", None)
        if ext is not None:
            f = np.asarray(ext, float).copy()
            d = -f / max(np.linalg.norm(f), 1e-9)
        else:
            f = np.zeros(3)
            d = np.array([0.0, 0.0, -1.0])
            fid = int(getattr(st, "held_fruit", -1))
            if fid >= 0 and env is not None and getattr(env, "fruits", None) is not None:
                f[2] -= float(env.fruits.mass[fid]) * GRAVITY
            cmd = getattr(robot, "command", None)
            if cmd is not None and cmd.tool == "pull" and cmd.pull_dir is not None and cmd.pull_force > 0:
                pd = np.asarray(cmd.pull_dir, float)
                pd = pd / max(np.linalg.norm(pd), 1e-9)
                f -= cmd.pull_force * pd
                d = pd
        tau = np.cross(self.tool_offset * d, f)
        return f, tau

    def update(self, t, robot, env=None):
        dt = 0.0 if self._t is None else t - self._t
        self._t = t
        f, tau = self.true_wrench_world(robot, env)
        Rb = robot.state.pose.rotation_matrix()
        fb, tb = Rb.T @ f, Rb.T @ tau
        n = self.rng.standard_normal(6)
        fm = fb + self.gm_f.step(dt) + self.f_noise * n[:3]
        tm = tb + self.gm_t.step(dt) + self.t_noise * n[3:]
        return ForceTorqueMsg(Header(t, self.frame_id), fm, tm)


def isa_pressure(h):
    """ISA troposphere pressure (Pa) at geopotential altitude h (m)."""
    return 101325.0 * (1.0 - 2.25577e-5 * h) ** 5.25588


@register("sensor", "baro")
class Barometer(Sensor):
    msg_type = AltitudeMsg
    topic_suffix = "baro"

    def __init__(self, cfg, name="baro", mount_xyz=(0, 0, 0), mount_rpy=(0, 0, 0), rng=None):
        cfg = dict(cfg)
        cfg.setdefault("rate_hz", 50.0)
        super().__init__(cfg, name, mount_xyz, mount_rpy, rng)
        self.sig_n = math.hypot(float(cfg.get("noise", 0.10)), float(cfg.get("extra_noise", 0.0)))
        self.sig_b = float(cfg.get("bias_sigma", 0.5))
        self.tau_b = float(cfg.get("bias_tau", 300.0))
        self.h0 = float(cfg.get("origin_alt", 16.0))
        self.reset()

    def reset(self):
        super().reset()
        self.gm = GaussMarkov(self.sig_b, self.tau_b, self.rng, dim=1)
        self._t = None

    def update(self, t, robot, env=None):
        dt = 0.0 if self._t is None else t - self._t
        self._t = t
        z = robot.state.pose.transform_point(self.mount.position)[2]
        alt = float(z + self.gm.step(dt)[0] + self.sig_n * self.rng.standard_normal())
        return AltitudeMsg(Header(t, self.frame_id), alt, float(isa_pressure(self.h0 + alt)),
                           self.sig_n ** 2 + self.sig_b ** 2)
