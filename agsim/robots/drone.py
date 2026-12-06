"""Multirotor (quad / hex) 6-DoF rigid-body dynamics. OWNER: robots team.

Registered robot types: ``drone_scout`` (1.55 kg quad-X, gimballed camera),
``drone_picker`` (6.0 kg hex with 3-DoF suction arm).

Model (world frame z up, body FLU):
  * rotors i at (x_i, y_i) from URDF, thrust f_i in [0, max_thrust] along body +z,
    first-order motor lag  df/dt = (f_cmd - f)/motor_tau,
    wrench  [T, tx, ty, tz] = M f,  M rows = [1, y_i, -x_i, -dir_i*km]
  * m dv/dt = R [0,0,T] - m g e3 - drag_lin*(v - w) - 0.5 rho CdA |v - w| (v - w),
    w = env.wind_at(p, t);  exact for constant acceleration over a step.
  * J dw/dt = tau - w x J w  (J = composite URDF inertia), R <- R exp([w] dt).
  * Ground contact: base_link never below terrain + gear_height; landed when
    thrust < weight (v, w zeroed, roll/pitch levelled).
Controller (``Command.twist`` = world-frame velocity setpoint vx,vy,vz + yaw
rate wz; ``Command.low_level`` = raw [T (N), tx, ty, tz (N m)]):
  velocity PI (kv, kv_i) + drag feed-forward -> desired force F (tilt limited
  to max_tilt) -> desired attitude (Lee et al. 2010 geometric SO(3)) ->
  body-rate command (katt) -> torque = J krate (w_des - w) + w x J w ->
  rotor allocation by pseudo-inverse with clipping.
Battery: P = sum_i f_i^1.5 / sqrt(2 rho A_i) / power_efficiency + avionics
(+ arm power); momentum theory (Leishman 2006). Empty battery -> forced
descent at 0.5 m/s, motors off once landed.
State outputs: pose, twist (body-frame linear velocity, body rates),
accel_body = specific force R^T (a + g e3) (= +g z at rest), omega_body.
"""
from __future__ import annotations

import math

import numpy as np

from agsim.core.registry import register
from agsim.core.types import Pose, rpy_to_matrix
from agsim.robots.urdf_robot import G, URDFRobot


def _cross(a, b):
    a0, a1, a2 = a
    b0, b1, b2 = b
    return np.array([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0])


def _rodrigues(wx, wy, wz, dt):
    th = math.sqrt(wx * wx + wy * wy + wz * wz) * dt
    if th < 1e-12:
        return None
    k = (wx * dt / th, wy * dt / th, wz * dt / th)
    c, s = math.cos(th), math.sin(th)
    C = 1.0 - c
    x, y, z = k
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


class Multirotor(URDFRobot):
    """Generic multirotor from URDF ``<rotor>`` elements."""

    def __init__(self, cfg, robot_id, index):
        super().__init__(cfg, robot_id, index)

    def _setup_rotors(self):
        P = self.params
        rot = self.model.agsim["rotors"]
        xy = np.array([r["xy"] for r in rot], float)
        self.rotor_dir = np.array([r["dir"] for r in rot], float)
        self.rotor_fmax = np.array([r["max_thrust"] for r in rot], float)
        self.rotor_area = np.array([math.pi * r["radius"] ** 2 for r in rot], float)
        km = np.array([r.get("km", 0.016) for r in rot], float)
        self.rotor_joints = [r["joint"] for r in rot]
        self.mixer = np.vstack([np.ones(len(rot)), xy[:, 1], -xy[:, 0], -self.rotor_dir * km])
        self.alloc = np.linalg.pinv(self.mixer)
        self.J = self.inertia0.copy()
        self.Jinv = np.linalg.inv(self.J)
        self.max_tilt = float(P.get("max_tilt", 0.6))
        self.motor_tau = float(P.get("motor_tau", 0.04))
        self.cda = float(P.get("drag_cda", 0.0))
        self.klin = float(P.get("drag_lin", 0.0))
        self.rho = float(P.get("air_density", 1.225))
        self.gear = float(P.get("gear_height", 0.1))
        self.eff = float(P.get("power_efficiency", 0.5))
        self.kv, self.kvi = float(P.get("kv", 2.2)), float(P.get("kv_i", 0.6))
        self.katt, self.krate = float(P.get("katt", 7.0)), float(P.get("krate", 18.0))
        self.vmax, self.vzmax = float(P.get("max_speed", 5.0)), float(P.get("max_vz", 2.0))
        self.wzmax = float(P.get("max_yaw_rate", 1.5))
        self._pow_k = 1.0 / (np.sqrt(2.0 * self.rho * self.rotor_area) * self.eff)

    # ------------------------------------------------------------------ state
    def _reset_base(self, pose: Pose) -> None:
        if not hasattr(self, "mixer"):
            self._setup_rotors()
        self.p = pose.position.copy()
        self.v = np.zeros(3)
        self.R = rpy_to_matrix(pose.roll, pose.pitch, pose.yaw)
        self.w = np.zeros(3)
        self.f = np.zeros(len(self.rotor_dir))
        self.v_int = np.zeros(3)
        self.yaw_des = pose.yaw
        self.landed = None            # decided on first step from terrain
        self.home_xy = self.p[:2].copy()
        self.rotor_angle = np.zeros(len(self.rotor_dir))
        self._a_world = np.zeros(3)
        self._n_steps = 0

    @property
    def total_mass(self) -> float:
        held = self._held_mass if self.state.tool_state == "holding" else 0.0
        return self.mass0 + held

    # ------------------------------------------------------------------ control
    def _controller(self, cmd, wind_ff, dt):
        m = self.total_mass
        st = self.state
        if cmd.low_level is not None:
            ll = np.asarray(cmd.low_level, float)
            return ll[0], ll[1:4]
        tw = cmd.twist
        vref = np.array([tw.vx, tw.vy, tw.vz], float)
        rref = tw.wz
        if cmd.stop:
            vref[:] = 0.0
            rref = 0.0
        if st.battery <= 0.0:
            vref[:] = (0.0, 0.0, -0.5)
            rref = 0.0
        nxy = math.hypot(vref[0], vref[1])
        if nxy > self.vmax:
            vref[:2] *= self.vmax / nxy
        vref[2] = min(max(vref[2], -self.vzmax), self.vzmax)
        rref = min(max(rref, -self.wzmax), self.wzmax)
        if self.params.get("tethered", 0):
            d = self.p[:2] - self.home_xy
            dn = math.hypot(d[0], d[1])
            L = float(self.params.get("tether_length", 25.0))
            if dn > 0.95 * L:
                u = d / dn
                out = float(vref[:2] @ u)
                if out > 0:
                    vref[:2] -= out * u
                if dn > L:
                    vref[:2] -= 0.5 * (dn - L) * u
        ev = vref - self.v
        # conditional integration (anti-windup): only near the setpoint
        if ev @ ev < 0.25:
            self.v_int += ev * dt
            np.clip(self.v_int, -1.0, 1.0, out=self.v_int)
        a_des = self.kv * ev + self.kvi * self.v_int
        F = m * a_des + wind_ff
        F[2] += m * G
        if F[2] < 0.1 * m * G:
            F[2] = 0.1 * m * G
        fxy = math.hypot(F[0], F[1])
        lim = F[2] * math.tan(self.max_tilt)
        if fxy > lim:
            F[0] *= lim / fxy
            F[1] *= lim / fxy
        # desired attitude
        b3 = F / math.sqrt(F @ F)
        yaw = math.atan2(self.R[1, 0], self.R[0, 0])
        self.yaw_des += rref * dt
        dy = (self.yaw_des - yaw + math.pi) % (2 * math.pi) - math.pi
        if abs(dy) > 0.5:
            self.yaw_des = yaw + math.copysign(0.5, dy)
        b1c = np.array([math.cos(self.yaw_des), math.sin(self.yaw_des), 0.0])
        b2 = _cross(b3, b1c)
        b2 /= math.sqrt(b2 @ b2)
        b1 = _cross(b2, b3)
        Rd = np.array((b1, b2, b3)).T
        E = Rd.T @ self.R
        E = E - E.T
        eR = 0.5 * np.array([E[2, 1], E[0, 2], E[1, 0]])
        w_des = -self.katt * eR
        w_des[2] += rref
        Jw = self.J @ self.w
        tau = self.J @ (self.krate * (w_des - self.w)) + _cross(self.w, Jw)
        T = float(F @ self.R[:, 2])
        return T, tau

    def _allocate(self, T, tau):
        """Rotor thrusts for wrench [T, tau]; yaw has lowest priority (as in PX4's
        mixer): thrust+roll+pitch first, then the largest feasible fraction of yaw torque."""
        f0 = self.alloc[:, 0] * T + self.alloc[:, 1] * tau[0] + self.alloc[:, 2] * tau[1]
        np.clip(f0, 0.0, self.rotor_fmax, out=f0)
        fy = self.alloc[:, 3] * tau[2]
        s = 1.0
        for i in range(fy.shape[0]):
            y = fy[i]
            if y > 1e-12:
                s = min(s, (self.rotor_fmax[i] - f0[i]) / y)
            elif y < -1e-12:
                s = min(s, -f0[i] / y)
        f = f0 + max(s, 0.0) * fy
        np.clip(f, 0.0, self.rotor_fmax, out=f)
        return f

    # ------------------------------------------------------------------ dynamics
    def _step_base(self, dt: float, env) -> float:
        st, cmd = self.state, self.command
        m = self.total_mass
        g_z = float(env.terrain_height(self.p[0], self.p[1])) + self.gear
        if self.landed is None:
            self.landed = self.p[2] <= g_z + 1e-6
            if self.landed:
                self.p[2] = g_z
            elif self.command.low_level is None:      # spawned airborne: rotors at hover
                self.f = self._allocate(m * G, np.zeros(3))
        wind = np.asarray(env.wind_at(self.p, float(getattr(env, "t", 0.0))), float)
        vr_est = self.v                                   # controller does not know the wind
        nv = math.sqrt(vr_est @ vr_est)
        drag_ff = (self.klin + 0.5 * self.rho * self.cda * nv) * vr_est
        T_cmd, tau_cmd = self._controller(cmd, drag_ff, dt)
        if self.landed and st.battery <= 0.0:
            T_cmd, tau_cmd = 0.0, np.zeros(3)
        f_cmd = self._allocate(T_cmd, tau_cmd)
        a = 1.0 - math.exp(-dt / self.motor_tau)
        self.f += a * (f_cmd - self.f)
        wrench = self.mixer @ self.f
        T, tau = wrench[0], wrench[1:]
        # translational
        vr = self.v - wind
        nvr = math.sqrt(vr @ vr)
        F_drag = -(self.klin + 0.5 * self.rho * self.cda * nvr) * vr
        acc = (T / m) * self.R[:, 2] + F_drag / m
        acc[2] -= G
        p_old = self.p.copy()
        if self.landed:
            if T > m * G * 1.001:
                self.landed = False
            else:
                acc[:] = 0.0
                self.v[:] = 0.0
                self.w[:] = 0.0
        if not self.landed:
            self.p += self.v * dt + 0.5 * acc * dt * dt
            self.v += acc * dt
            # rotational
            Jw = self.J @ self.w
            wdot = self.Jinv @ (tau - _cross(self.w, Jw))
            w_mid = self.w + 0.5 * wdot * dt
            self.w += wdot * dt
            Rw = _rodrigues(w_mid[0], w_mid[1], w_mid[2], dt)
            if Rw is not None:
                self.R = self.R @ Rw
            self._n_steps += 1
            if self._n_steps % 100 == 0:
                u, _, vt = np.linalg.svd(self.R)
                self.R = u @ vt
            if self.p[2] < g_z:                           # touchdown
                self.p[2] = g_z
                if self.v[2] < 0:
                    self.v[2] = 0.0
                if T < m * G:
                    self.landed = True
                    self.v[:] = 0.0
                    self.w[:] = 0.0
                    acc[:] = 0.0
            if self.landed:
                yaw = math.atan2(self.R[1, 0], self.R[0, 0])
                self.R = rpy_to_matrix(0.0, 0.0, yaw)
        # collisions
        if not self.landed or (self.p != p_old).any():
            if self._collision_gate(env, p_old, self.p):
                self.p = p_old
                self.v[:] = 0.0
                acc[:] = 0.0
                self.v_int[:] = 0.0
        # outputs
        Rt = self.R.T
        st.pose = Pose(self.p[0], self.p[1], self.p[2], *_rpy(self.R))
        vb = Rt @ self.v
        st.twist.vx, st.twist.vy, st.twist.vz = vb
        st.twist.wx, st.twist.wy, st.twist.wz = self.w
        sf = acc.copy()
        sf[2] += G
        st.accel_body = Rt @ sf
        st.omega_body = self.w.copy()
        self._a_world = acc
        st.distance_travelled += math.sqrt(self.v @ self.v) * dt
        self.rotor_angle = (self.rotor_angle + self.rotor_dir * 400.0 * np.sqrt(self.f / self.rotor_fmax) * dt) \
            % (2 * math.pi)
        return float(self._pow_k @ (self.f ** 1.5)) + float(self.params.get("avionics_power_w", 0.0))

    # ------------------------------------------------------------------ TF extras
    def _extra_joint_positions(self) -> dict:
        q = dict(zip(self.rotor_joints, self.rotor_angle.tolist()))
        gim = self.model.agsim.get("gimbal")
        if gim:
            # 3-axis stabilised gimbal: camera level in roll, commanded pitch, yaw relative to heading.
            pitch_c, yaw_c = self.gimbal_cmd
            gc = getattr(self.command, "gimbal", None)
            if gc is not None:
                pitch_c, yaw_c = float(gc[0]), float(gc[1])
            r, p, y = _rpy(self.R)
            Rd = rpy_to_matrix(0.0, pitch_c, y + yaw_c)
            M = self.R.T @ Rd           # = Rz(a) Rx(b) Ry(c)
            b = math.asin(max(-1.0, min(1.0, M[2, 1])))
            c = math.atan2(-M[2, 0], M[2, 2])
            a = math.atan2(-M[0, 1], M[1, 1])
            jn = self.model.joints
            for jname, val in ((gim["yaw_joint"], a), (gim["roll_joint"], b), (gim["pitch_joint"], c)):
                j = jn[jname]
                q[jname] = min(max(val, j.lower), j.upper)
        return q


def _rpy(R):
    sp = max(-1.0, min(1.0, -R[2, 0]))
    return math.atan2(R[2, 1], R[2, 2]), math.asin(sp), math.atan2(R[1, 0], R[0, 0])


@register("robot", "drone_scout")
class DroneScout(Multirotor):
    """1.55 kg quad-X scout with 3-axis gimballed RGB-D camera (no arm)."""
    TYPE = "drone_scout"


@register("robot", "drone_picker")
class DronePicker(Multirotor):
    """6.0 kg hex flying picker (Tevel-style) with 3-DoF suction arm; holds one fruit."""
    TYPE = "drone_picker"
