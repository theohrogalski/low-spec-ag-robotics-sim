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
    thrust < weight (v, w zeroed, roll/pitch levelled). While landed the motors
    idle (no power) until a climb (vz > 0.05 m/s) or a low_level command is given.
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
from agsim.robots._kernels import _allocate, quad_step
from agsim.robots.urdf_robot import G, URDFRobot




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
        self._prm = np.array([self.kv, self.kvi, self.katt, self.krate, self.max_tilt, self.motor_tau,
                              self.klin, self.cda, self.rho], float)
        self._vref_buf = np.zeros(3)
        self._zero4 = np.zeros(4)
        self._out = np.zeros(12)

    # ------------------------------------------------------------------ state
    def _reset_base(self, pose: Pose) -> None:
        if not hasattr(self, "mixer"):
            self._setup_rotors()
        self.p = pose.position.copy()
        self.v = np.zeros(3)
        self.R = np.ascontiguousarray(rpy_to_matrix(pose.roll, pose.pitch, pose.yaw))
        self.w = np.zeros(3)
        self.f = np.zeros(len(self.rotor_dir))
        self.v_int = np.zeros(3)
        self._yaw_st = np.array([float(pose.yaw)], float)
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
    def _vref(self, cmd):
        """Shaped world-velocity setpoint (limits, e-stop, empty battery, tether)."""
        st = self.state
        tw = cmd.twist
        vref = self._vref_buf
        vref[0], vref[1], vref[2] = tw.vx, tw.vy, tw.vz
        rref = tw.wz
        if cmd.stop:
            vref[:] = 0.0
            rref = 0.0
        if st.battery <= 0.0:
            vref[0], vref[1], vref[2] = 0.0, 0.0, -0.5
            rref = 0.0
        nxy = math.hypot(vref[0], vref[1])
        if nxy > self.vmax:
            vref[0] *= self.vmax / nxy
            vref[1] *= self.vmax / nxy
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
        return vref, rref

    def _allocate(self, T, tau):
        """Rotor thrusts for wrench [T, tau]; yaw has lowest priority (as in PX4's
        mixer): thrust+roll+pitch first, then the largest feasible fraction of yaw torque."""
        out = np.empty(len(self.rotor_dir))
        _allocate(self.alloc, self.rotor_fmax, float(T), float(tau[0]), float(tau[1]), float(tau[2]), out)
        return out

    # ------------------------------------------------------------------ dynamics
    def _step_base(self, dt: float, env) -> float:
        st, cmd = self.state, self.command
        m = self.total_mass
        g_z = float(env.terrain_height(self.p[0], self.p[1])) + self.gear
        if self.landed is None:
            self.landed = self.p[2] <= g_z + 1e-6
            if self.landed:
                self.p[2] = g_z
            elif cmd.low_level is None:              # spawned airborne: rotors at hover
                self.f = self._allocate(m * G, np.zeros(3))
        wind = np.asarray(env.wind_at(self.p, float(getattr(env, "t", 0.0))), float)
        vref, rref = self._vref(cmd)
        use_ll = cmd.low_level is not None
        ll = np.asarray(cmd.low_level, float) if use_ll else self._zero4
        if self.landed and (st.battery <= 0.0 or (not use_ll and vref[2] <= 0.05)):
            use_ll, ll = True, self._zero4          # on the ground: motors idle until climb is commanded
            self.v_int[:] = 0.0
            self.f[:] = 0.0
        p_old = self.p.copy()
        v_old = self.v.copy()
        out = self._out
        quad_step(self.p, self.v, self.R, self.w, self.f, self.v_int, self._yaw_st, self.J, self.Jinv,
                  self.mixer, self.alloc, self.rotor_fmax, self._prm, vref, rref, use_ll, ll, wind, m, dt,
                  bool(self.landed), out)
        T = out[0]
        if self.landed and out[11] > 0:
            self.landed = False
        if not self.landed:
            self._n_steps += 1
            if self._n_steps % 200 == 0:
                u, _, vt = np.linalg.svd(self.R)
                self.R[:, :] = u @ vt
            if self.p[2] < g_z:                           # touchdown
                self.p[2] = g_z
                if self.v[2] < 0:
                    self.v[2] = 0.0
                if T < m * G:
                    self.landed = True
                    self.v[:] = 0.0
                    self.w[:] = 0.0
                    out[1:4] = 0.0
                    yaw = math.atan2(self.R[1, 0], self.R[0, 0])
                    self.R[:, :] = rpy_to_matrix(0.0, 0.0, yaw)
                    out[4:7] = (0.0, 0.0, G)
        else:
            self.p[2] = g_z
        moved = (self.p[0] != p_old[0]) or (self.p[1] != p_old[1]) or (self.p[2] != p_old[2])
        if moved and self._collision_gate(env, p_old, self.p):
            self.p[:] = p_old
            self.v[:] = 0.0
            self.v_int[:] = 0.0
            # the stop is an impulse the IMU must feel: a = (0 - v_old)/dt. (Reporting a
            # steady hover here made the EKF keep integrating the pre-impact velocity,
            # reject every RTK fix (chi^2 gate) and drift ~0.15 m/s until a forced reset.)
            a = -v_old / dt
            out[1:4] = a
            out[7:10] = 0.0
            out[4:7] = self.R.T @ (a + np.array([0.0, 0.0, G]))
        # outputs
        R = self.R
        r, pch, y = _rpy(R)
        st.pose = Pose(self.p[0], self.p[1], self.p[2], r, pch, y)
        self._Rbase = R
        tw = st.twist
        tw.vx, tw.vy, tw.vz = out[7], out[8], out[9]
        tw.wx, tw.wy, tw.wz = self.w[0], self.w[1], self.w[2]
        st.accel_body = out[4:7].copy()
        st.omega_body = self.w.copy()
        st.distance_travelled += math.sqrt(self.v @ self.v) * dt
        self.rotor_angle += self.rotor_dir * (400.0 * dt) * np.sqrt(self.f / self.rotor_fmax)
        self.rotor_angle %= 2 * math.pi
        return float(self._pow_k @ (self.f ** 1.5)) + float(self.params.get("avionics_power_w", 0.0))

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
