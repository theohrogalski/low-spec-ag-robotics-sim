"""Ground vehicle dynamics. OWNER: robots team.

Registered robot types:
  ``tank_arm``          tracked skid-steer + 6-DoF arm      (SkidSteer)
  ``small_4w_arm``      Husky-class skid-steer + UR5e arm   (SkidSteer)
  ``transport_cart``    Husky-class skid-steer, no arm      (SkidSteer)
  ``large_4w_platform`` Ackermann harvest platform, 2 arms  (Ackermann)

Command: ``twist.vx`` forward speed (m/s, body), ``twist.wz`` yaw rate (rad/s).

Skid-steer (wheels & tracks), Mandow et al. 2007 / Martinez et al. 2005:
  setpoints (v, w) rate-limited by max_accel / max_yaw_accel; side speeds
  v_{L,R} = v -/+ w*B*chi/2 (B = track_width, chi = ICR expansion factor the
  drive controller compensates, cf. Husky ``wheel_separation_multiplier``),
  saturated at max_track_speed by uniform scaling (curvature preserved).
  True body motion with slip ratio s:  vx = (vL+vR)/2 (1-s),
  wz = (vR-vL)/(B chi) (1-s), vy = -slip_lat*vx*wz (lateral skid).
  => steady circle radius = hypot(vx, vy)/wz ~ v/w for any slip.
  Power: (Crr m g |vx| + M_r |wz| + m |a vx|)/eta, M_r = mu_t m g L/4 (Wong).
Ackermann (kinematic bicycle about base_link = wheelbase centre, Rajamani):
  delta_cmd = atan(wz L / vx) clamped to max_steer, rate-limited max_steer_rate;
  speed rate-limited by max_accel / max_decel; beta = atan(lr tan(delta)/L);
  x' = v cos(psi+beta), y' = v sin(psi+beta), psi' = v cos(beta) tan(delta)/L.
  => rear axle circle radius L/tan(delta); min turning radius L/tan(max_steer).
Terrain following: z = terrain_height(x, y); roll/pitch from heights sampled at
the footprint edges. IMU specific force = R^T (a_world + g e3) with horizontal
a_world from velocity differences (vertical terrain acceleration neglected).
``wheel_speeds`` = (left, right) rim speeds (m/s) before slip, for encoder odometry.
"""
from __future__ import annotations

import math

import numpy as np

from agsim.core.registry import register
from agsim.core.types import Pose
from agsim.robots.urdf_robot import G, URDFRobot


def _ramp(cur, tgt, rate, dt):
    d = tgt - cur
    m = rate * dt
    return tgt if -m <= d <= m else cur + math.copysign(m, d)


class GroundVehicle(URDFRobot):
    def _reset_base(self, pose: Pose) -> None:
        P = self.params
        self.L = float(P.get("footprint_length", 1.0))
        self.W = float(P.get("footprint_width", 1.0))
        self.vx = self.vy = self.wz = 0.0
        self.x, self.y, self.yaw = pose.x, pose.y, pose.yaw
        self.roll, self.pitch, self.z = pose.roll, pose.pitch, pose.z
        self._vw = (0.0, 0.0)
        self._terrain_ok = None
        self.wheel_angle = 0.0 * np.zeros(2)
        self.wheel_joints_lr = ([], [])
        for w in self.model.agsim["wheels"]:
            self.wheel_joints_lr[0 if w.get("side") == "left" else 1].append((w["joint"], float(w["radius"])))
        self._reset_drive()

    def _reset_drive(self):
        pass

    def _drive(self, dt, vcmd, wcmd):
        """Return (vx, vy, wz) body velocity for this step."""
        raise NotImplementedError

    def _drive_power(self, a_long):
        P = self.params
        m = self.mass0 + self.payload_mass
        crr = float(P.get("rolling_resistance", 0.08))
        mu_t = float(P.get("turn_resistance", 0.0))
        Lc = float(P.get("track_length", P.get("wheelbase", self.L)))
        Mr = mu_t * m * G * Lc / 4.0
        mech = crr * m * G * abs(self.vx) + Mr * abs(self.wz) + m * max(a_long * self.vx, 0.0)
        return mech / float(P.get("drive_efficiency", 0.75))

    def _step_base(self, dt: float, env) -> float:
        st, cmd = self.state, self.command
        vcmd, wcmd = cmd.twist.vx, cmd.twist.wz
        if cmd.stop or st.battery <= 0.0:
            vcmd = wcmd = 0.0
        vmax, wmax = self.spec.max_speed, self.spec.max_yaw_rate
        vcmd = min(max(vcmd, -vmax), vmax)
        wcmd = min(max(wcmd, -wmax), wmax)
        vx_old = self.vx
        vx, vy, wz = self._drive(dt, vcmd, wcmd)
        # exact arc integration of constant body velocity over dt
        th = wz * dt
        if abs(th) > 1e-9:
            s, c = math.sin(th), math.cos(th)
            dxb = (vx * s + vy * (c - 1.0)) / wz
            dyb = (vx * (1.0 - c) + vy * s) / wz
        else:
            dxb, dyb = vx * dt, vy * dt
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        nx = self.x + cy * dxb - sy * dyb
        ny = self.y + sy * dxb + cy * dyb
        nyaw = (self.yaw + th + math.pi) % (2 * math.pi) - math.pi
        # terrain: centre, front, back, left, right
        cny, sny = math.cos(nyaw), math.sin(nyaw)
        hl, hw = 0.5 * self.L, 0.5 * self.W
        xs = np.array([nx, nx + cny * hl, nx - cny * hl, nx - sny * hw, nx + sny * hw])
        ys = np.array([ny, ny + sny * hl, ny - sny * hl, ny + cny * hw, ny - cny * hw])
        h = np.asarray(env.terrain_height(xs, ys), float).ravel()
        if h.size == 1:
            h = np.repeat(h, 5)
        nz = float(h[0])
        npitch = math.atan2(h[2] - h[1], 2 * hl)
        nroll = math.atan2(h[3] - h[4], 2 * hw)       # left higher -> +roll
        if self._collision_gate(env, (self.x, self.y, self.z), (nx, ny, nz), self.yaw, nyaw):
            self._block()
            vx = vy = wz = 0.0
            nx, ny, nyaw, nz, npitch, nroll = self.x, self.y, self.yaw, self.z, self.pitch, self.roll
        droll, dpitch = (nroll - self.roll) / dt, (npitch - self.pitch) / dt
        if self._terrain_ok is None:
            droll = dpitch = 0.0
            self._terrain_ok = True
        dist = math.hypot(nx - self.x, ny - self.y)
        self.x, self.y, self.yaw, self.z, self.roll, self.pitch = nx, ny, nyaw, nz, nroll, npitch
        self.vx, self.vy, self.wz = vx, vy, wz
        st.pose = Pose(nx, ny, nz, nroll, npitch, nyaw)
        R = st.pose.rotation_matrix()
        # body angular velocity = vee(log(R_prev^T R)) / dt. (Euler-angle rates
        # (droll, dpitch, dyaw) are NOT body rates once roll/pitch != 0: spinning
        # on rough ground leaks -sin(pitch) dyaw into wx, which corrupted the EKF.)
        Rp = self._Rbase
        if Rp is None or droll == 0.0 and dpitch == 0.0 and self.roll == 0.0 and self.pitch == 0.0:
            om = (droll, dpitch, wz)
        else:
            om = _body_rate(Rp, R, dt)
        tw = st.twist
        tw.vx, tw.vy, tw.vz, tw.wx, tw.wy, tw.wz = vx, vy, 0.0, om[0], om[1], om[2]
        # world horizontal velocity -> acceleration (includes centripetal)
        vwx = cny * vx - sny * vy
        vwy = sny * vx + cny * vy
        ax, ay = (vwx - self._vw[0]) / dt, (vwy - self._vw[1]) / dt
        self._vw = (vwx, vwy)
        self._Rbase = R
        st.accel_body = R.T @ np.array([ax, ay, G])
        st.omega_body = np.array([om[0], om[1], om[2]], float)
        st.distance_travelled += dist
        # wheel spin for rendering
        self.wheel_angle = (self.wheel_angle + self.wheel_speeds * dt) % (2 * math.pi * 1e3)
        return self._drive_power((vx - vx_old) / dt)

    def _block(self):
        pass

    def _extra_joint_positions(self) -> dict:
        q = {}
        for side in (0, 1):
            for jn, r in self.wheel_joints_lr[side]:
                q[jn] = self.wheel_angle[side] / r
        return q


class SkidSteer(GroundVehicle):
    def _reset_drive(self):
        P = self.params
        self.B = float(P["track_width"])
        self.chi = float(P.get("icr_chi", 1.0))
        self.slip = float(P.get("slip_long", 0.0))
        self.slip_lat = float(P.get("slip_lat", 0.0))
        self.vside = float(P.get("max_track_speed", 2 * self.spec.max_speed))
        self.amax = float(P.get("max_accel", 1.0))
        self.alpha_max = float(P.get("max_yaw_accel", 2.0))
        self.v_set = self.w_set = 0.0

    def _drive(self, dt, vcmd, wcmd):
        self.v_set = _ramp(self.v_set, vcmd, self.amax, dt)
        self.w_set = _ramp(self.w_set, wcmd, self.alpha_max, dt)
        half = 0.5 * self.w_set * self.B * self.chi
        vl, vr = self.v_set - half, self.v_set + half
        m = max(abs(vl), abs(vr))
        if m > self.vside:
            vl *= self.vside / m
            vr *= self.vside / m
        self.wheel_speeds = np.array([vl, vr])
        k = 1.0 - self.slip
        vx = 0.5 * (vl + vr) * k
        wz = (vr - vl) / (self.B * self.chi) * k
        vy = -self.slip_lat * vx * wz
        return vx, vy, wz

    def _block(self):
        self.v_set = self.w_set = 0.0


class Ackermann(GroundVehicle):
    def _reset_drive(self):
        P = self.params
        self.wb = float(P["wheelbase"])
        self.lr = float(P.get("lr", self.wb / 2))
        self.max_steer = float(P["max_steer"])
        self.steer_rate = float(P.get("max_steer_rate", 0.5))
        self.amax = float(P.get("max_accel", 0.5))
        self.dmax = float(P.get("max_decel", 1.0))
        self.track = float(P.get("track_width", 1.4))
        self.v = 0.0
        self.delta = 0.0
        self.delta_cmd = 0.0
        self.steer_joints = [w["steer_joint"] for w in self.model.agsim["wheels"] if "steer_joint" in w]

    def _drive(self, dt, vcmd, wcmd):
        if abs(vcmd) > 0.05:
            self.delta_cmd = math.atan(wcmd * self.wb / vcmd)
        elif abs(wcmd) > 1e-6:
            self.delta_cmd = math.copysign(self.max_steer, wcmd)   # pre-steer while stopped
        self.delta_cmd = min(max(self.delta_cmd, -self.max_steer), self.max_steer)
        self.delta = _ramp(self.delta, self.delta_cmd, self.steer_rate, dt)
        speeding_up = abs(vcmd) > abs(self.v) and vcmd * self.v >= 0
        self.v = _ramp(self.v, vcmd, self.amax if speeding_up else self.dmax, dt)
        td = math.tan(self.delta)
        beta = math.atan(self.lr * td / self.wb)
        wz = self.v * math.cos(beta) * td / self.wb
        vx, vy = self.v * math.cos(beta), self.v * math.sin(beta)
        half = 0.5 * self.track * wz
        self.wheel_speeds = np.array([self.v - half, self.v + half])
        return vx, vy, wz

    def _block(self):
        self.v = 0.0

    def wheel_steer_angles(self) -> tuple[float, float]:
        """(left, right) front-wheel steering angles from Ackermann geometry."""
        td = math.tan(self.delta)
        if abs(td) < 1e-9:
            return 0.0, 0.0
        R = self.wb / td
        return math.atan(self.wb / (R - self.track / 2)), math.atan(self.wb / (R + self.track / 2))

    def _extra_joint_positions(self) -> dict:
        q = super()._extra_joint_positions()
        dl, dr = self.wheel_steer_angles()
        for jn in self.steer_joints:
            q[jn] = dl if "_fl_" in jn or jn.endswith("fl_steer_joint") else dr
        return q


@register("robot", "tank_arm")
class TankArm(SkidSteer):
    """Narrow tracked skid-steer carrier (~210 kg) with a compact 6-DoF arm and 40-fruit crate."""
    TYPE = "tank_arm"


@register("robot", "small_4w_arm")
class Small4WArm(SkidSteer):
    """Husky-class 4-wheel skid-steer (~50 kg base) with UR5e-like arm and 60-fruit crate."""
    TYPE = "small_4w_arm"


@register("robot", "transport_cart")
class TransportCart(SkidSteer):
    """Husky-class 4-wheel skid-steer without arm; 400-fruit bin; receives unloads from harvesters."""
    TYPE = "transport_cart"


@register("robot", "large_4w_platform")
class Large4WPlatform(Ackermann):
    """~800 kg Ackermann harvest platform with two cartesian arms and a 1000-fruit onboard bin."""
    TYPE = "large_4w_platform"


def _body_rate(R0: np.ndarray, R1: np.ndarray, dt: float) -> tuple:
    """Constant body angular velocity taking R0 to R1 in dt: vee(log(R0^T R1)) / dt."""
    D = R0.T @ R1
    c = max(-1.0, min(1.0, 0.5 * (D[0, 0] + D[1, 1] + D[2, 2] - 1.0)))
    th = math.acos(c)
    k = 0.5 if th < 1e-6 else 0.5 * th / math.sin(th)
    return (k * (D[2, 1] - D[1, 2]) / dt, k * (D[0, 2] - D[2, 0]) / dt, k * (D[1, 0] - D[0, 1]) / dt)
