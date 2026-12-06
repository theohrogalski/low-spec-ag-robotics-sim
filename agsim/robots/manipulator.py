"""Serial manipulator built from a URDF joint chain. OWNER: robots team.

``SerialArm(model, base_link, tip_link)`` extracts the chain base_link -> tip
(fixed joints are folded into the next movable joint's origin) and provides

* ``fk_local(q)``  -> (4,4) tip pose in the robot's ``base_link`` frame
* ``fk(q, base_pose)`` -> (3,) tip position, world frame
* ``fk_all(q, base_pose)`` -> (n_joints+1, 3) joint origins + tip, world
* ``jacobian_local(q)`` -> (3, n) positional geometric Jacobian, base_link frame
* ``ik(target_world, base_pose, q0)`` -> (q, success): damped least squares
  (Levenberg-Marquardt style, lambda=0.05 m), joint limits enforced by
  clamping + freezing saturated joints, deterministic restarts.
* ``track(q, target_local, dt)`` -> new q: one resolved-rate step (used every
  physics tick) with Cartesian speed limit ``ee_max_speed`` and per-joint
  velocity limits ``joint_vmax`` (uniform scaling keeps the direction).

Units: rad / m, rad/s / m/s. ``base_pose`` is the *robot* base_link pose
(``agsim.core.types.Pose``); the arm's fixed mount offset from base_link is
included. Position-only IK (3 DoF task); redundant DoF are resolved with a
null-space pull toward ``home`` (keeps postures natural and repeatable).
"""
from __future__ import annotations

import math

import numpy as np

from agsim.core.types import Pose
from agsim.robots.base import Manipulator
from agsim.robots._kernels import arm_track, chain_fk, chain_jacobian
from agsim.robots.urdf_model import URDFModel, axis_rotation

_REV, _PRI = 0, 1


class SerialArm(Manipulator):
    def __init__(self, model: URDFModel, base_link: str, tip_link: str, name: str = "arm0",
                 home=None, params: dict | None = None):
        params = params or {}
        self.name = name
        self.base_link = base_link
        self.tip_link = tip_link
        # fixed transform robot base_link -> arm base_link (at default config of
        # any upstream joints; arms are mounted on fixed links)
        self.T_mount = model.relative_transform(model.root, base_link)
        chain = model.chain(base_link, tip_link)
        origins, axes, types, names, lo, hi, vmax = [], [], [], [], [], [], []
        pending = np.eye(4)
        for j in chain:
            if j.movable:
                origins.append(pending @ j.origin)
                pending = np.eye(4)
                axes.append(j.axis.copy())
                types.append(_PRI if j.type == "prismatic" else _REV)
                names.append(j.name)
                lo.append(j.lower if math.isfinite(j.lower) else -2 * math.pi)
                hi.append(j.upper if math.isfinite(j.upper) else 2 * math.pi)
                vmax.append(j.velocity if math.isfinite(j.velocity) else 2.0)
            else:
                pending = pending @ j.origin
        self.T_tip = pending                         # last movable joint frame -> tip
        self.origins = np.array(origins)             # (n,4,4)
        self.axes = np.array(axes)                   # (n,3)
        self.types = np.array(types)
        self.joint_names = names
        self.n_joints = len(names)
        self.joint_lower = np.array(lo, float)
        self.joint_upper = np.array(hi, float)
        self.joint_vmax = np.array(vmax, float)
        self.home = np.clip(np.asarray(home if home is not None else np.zeros(self.n_joints), float),
                            self.joint_lower, self.joint_upper)
        self.ee_max_speed = float(params.get("ee_max_speed", 1.0))
        self.ik_tol = float(params.get("ik_tol", 0.005))
        self.damping = float(params.get("ik_damping", 0.05))
        self.kp = float(params.get("track_gain", 8.0))      # 1/s, resolved-rate position gain
        self.null_gain = float(params.get("null_gain", 0.5))
        self.origins = np.ascontiguousarray(self.origins, float).reshape(-1, 4, 4)
        self.axes = np.ascontiguousarray(self.axes, float).reshape(-1, 3)
        self.types = np.ascontiguousarray(self.types, np.int64)
        self.T_mount = np.ascontiguousarray(self.T_mount, float)
        self.T_tip = np.ascontiguousarray(self.T_tip, float)
        self._frames = np.empty((self.n_joints, 4, 4))
        self._tip = np.empty((4, 4))
        self._J = np.empty((3, self.n_joints))
        self._p = np.empty(3)
        self._z_axis = np.all(np.abs(self.axes - np.array([0, 0, 1.0])) < 1e-12, axis=1)
        # first-joint origin in base_link (shoulder) for reach checks
        self.shoulder_local = (self.T_mount @ self.origins[0])[:3, 3]
        self.reach = self._estimate_reach()

    # ------------------------------------------------------------------ FK
    def _joint_frames(self, q):
        """List of (4,4) frames of each joint (after origin, before motion) in
        base_link, plus the tip frame."""
        T = self.T_mount
        frames = []
        for i in range(self.n_joints):
            T = T @ self.origins[i]
            frames.append(T)
            qi = q[i]
            if self.types[i] == _REV:
                if self._z_axis[i]:
                    c, s = math.cos(qi), math.sin(qi)
                    M = np.array([[c, -s, 0.0, 0.0], [s, c, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
                else:
                    M = np.eye(4)
                    M[:3, :3] = axis_rotation(self.axes[i], qi)
            else:
                M = np.eye(4)
                M[:3, 3] = self.axes[i] * qi
            T = T @ M
        return frames, T @ self.T_tip

    def fk_local(self, q) -> np.ndarray:
        """(4,4) tip pose in robot base_link frame (numba kernel)."""
        chain_fk(self.origins, self.axes, self.types, self.T_mount, self.T_tip,
                 np.ascontiguousarray(q, float), self._frames, self._tip)
        return self._tip.copy()

    def fk_local_ref(self, q) -> np.ndarray:
        """Pure-numpy reference implementation of fk_local (for verification)."""
        return self._joint_frames(np.asarray(q, float))[1]

    def link_frames_local(self, q) -> list[np.ndarray]:
        """(4,4) child-link frames (after joint motion) of each movable joint, base_link frame."""
        frames, _ = self._joint_frames(q)
        out = []
        for i, F in enumerate(frames):
            if self.types[i] == _REV:
                M = np.eye(4)
                M[:3, :3] = axis_rotation(self.axes[i], q[i])
            else:
                M = np.eye(4)
                M[:3, 3] = self.axes[i] * q[i]
            out.append(F @ M)
        return out

    def fk(self, q, base_pose: Pose) -> np.ndarray:
        return base_pose.transform_point(self.fk_local(np.asarray(q, float))[:3, 3])

    def fk_all(self, q, base_pose: Pose) -> np.ndarray:
        frames, tip = self._joint_frames(np.asarray(q, float))
        pts = np.array([F[:3, 3] for F in frames] + [tip[:3, 3]])
        return base_pose.transform_point(pts)

    def jacobian_local(self, q):
        """(p_tip (3,), J (3,n)) positional Jacobian in base_link frame (numba kernel)."""
        chain_jacobian(self.origins, self.axes, self.types, self.T_mount, self.T_tip,
                       np.ascontiguousarray(q, float), self._J, self._p)
        return self._p.copy(), self._J.copy()

    def jacobian_local_ref(self, q):
        """Pure-numpy reference positional Jacobian."""
        frames, tip = self._joint_frames(q)
        p = tip[:3, 3]
        J = np.empty((3, self.n_joints))
        for i, F in enumerate(frames):
            z = F[:3, :3] @ self.axes[i]
            if self.types[i] == _REV:
                J[:, i] = np.cross(z, p - F[:3, 3])
            else:
                J[:, i] = z
        return p, J

    # ------------------------------------------------------------------ IK
    def _dls_step(self, q, target, max_step=None, null=True):
        p, J = self.jacobian_local(q)
        e = target - p
        if max_step is not None:
            n = float(np.linalg.norm(e))
            if n > max_step:
                e = e * (max_step / n)
        # freeze joints that sit at a limit and would be pushed further out
        lam2 = self.damping ** 2
        A = J @ J.T + lam2 * np.eye(3)
        dq = J.T @ np.linalg.solve(A, e)
        at_lo = (q <= self.joint_lower + 1e-9) & (dq < 0)
        at_hi = (q >= self.joint_upper - 1e-9) & (dq > 0)
        blocked = at_lo | at_hi
        if blocked.any():
            J = J.copy()
            J[:, blocked] = 0.0
            A = J @ J.T + lam2 * np.eye(3)
            dq = J.T @ np.linalg.solve(A, e)
        if null and self.n_joints > 3 and self.null_gain > 0:
            # null-space projector of the damped pseudo-inverse
            Jp = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(3), np.eye(3))
            N = np.eye(self.n_joints) - Jp @ J
            dq = dq + N @ (self.null_gain * 0.2 * (self.home - q))
        return dq, float(np.linalg.norm(e)), p

    def ik_local(self, target_local, q0=None, max_iter: int = 150, restarts: int = 4):
        """Position IK in base_link frame. Returns (q, success, err_m)."""
        target_local = np.asarray(target_local, float)
        best = (None, math.inf)
        rng = np.random.default_rng(12345)
        seeds = [self.home if q0 is None else np.clip(np.asarray(q0, float), self.joint_lower, self.joint_upper)]
        if q0 is not None:
            seeds.append(self.home)
        for _ in range(restarts):
            lo = np.maximum(self.joint_lower, -math.pi)
            hi = np.minimum(self.joint_upper, math.pi)
            seeds.append(rng.uniform(lo, hi))
        for s in seeds:
            q = s.copy()
            for _ in range(max_iter):
                dq, err, _ = self._dls_step(q, target_local, max_step=0.2, null=False)
                if err < self.ik_tol * 0.5:
                    break
                q = np.clip(q + dq, self.joint_lower, self.joint_upper)
            err = float(np.linalg.norm(self.fk_local(q)[:3, 3] - target_local))
            if err < best[1]:
                best = (q, err)
            if err < self.ik_tol:
                break
        q, err = best
        return q, err < self.ik_tol, err

    def ik(self, target_world, base_pose: Pose, q0) -> tuple[np.ndarray, bool]:
        tl = base_pose.inverse_transform_point(np.asarray(target_world, float))
        q, ok, _ = self.ik_local(tl, q0)
        return q, ok

    def reachable(self, target_world, base_pose: Pose) -> bool:
        tl = base_pose.inverse_transform_point(np.asarray(target_world, float))
        if np.linalg.norm(tl - self.shoulder_local) > self.reach * 1.05:
            return False
        return self.ik_local(tl, None)[1]

    # ------------------------------------------------------------------ tracking
    def track(self, q, target_local, dt: float):
        """One resolved-rate step toward target (base_link frame); returns (q_new, qdot).

        Cartesian velocity kp*e capped at ee_max_speed, damped least squares
        (lambda = ik_damping), joints at a limit that would be pushed outward are
        frozen, null-space pull toward ``home`` (n>3), then uniform scaling so
        |qdot_i| <= joint_vmax_i, and clamping to [lower, upper]."""
        q_out = np.empty(self.n_joints)
        qd_out = np.empty(self.n_joints)
        arm_track(self.origins, self.axes, self.types, self.T_mount, self.T_tip, np.ascontiguousarray(q, float),
                  np.ascontiguousarray(target_local, float), self.joint_lower, self.joint_upper, self.joint_vmax,
                  self.home, self.kp, self.ee_max_speed, self.damping, self.null_gain, True, float(dt), q_out, qd_out)
        return q_out, qd_out

    def track_ref(self, q, target_local, dt: float):
        """Pure-numpy reference of track()."""
        p, J = self.jacobian_local_ref(q)
        e = target_local - p
        v = self.kp * e
        n = float(np.linalg.norm(v))
        if n > self.ee_max_speed:
            v *= self.ee_max_speed / n
        lam2 = self.damping ** 2
        dq = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(3), v)
        blocked = ((q <= self.joint_lower + 1e-9) & (dq < 0)) | ((q >= self.joint_upper - 1e-9) & (dq > 0))
        if blocked.any():
            J = J.copy()
            J[:, blocked] = 0.0
            dq = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(3), v)
        if self.n_joints > 3 and self.null_gain > 0:
            Jp = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(3), np.eye(3))
            dq = dq + (np.eye(self.n_joints) - Jp @ J) @ (self.null_gain * (self.home - q))
        return self._limit_step(q, dq, dt)

    def track_joints(self, q, q_target, dt: float):
        """Synchronised joint-space move toward q_target under vmax; returns (q_new, qdot)."""
        q_target = np.clip(np.asarray(q_target, float), self.joint_lower, self.joint_upper)
        dq = (q_target - q) / dt
        return self._limit_step(q, dq, dt)

    def _limit_step(self, q, dq, dt):
        ratio = float(np.max(np.abs(dq) / self.joint_vmax)) if self.n_joints else 0.0
        if ratio > 1.0:
            dq = dq / ratio
        q_new = np.clip(q + dq * dt, self.joint_lower, self.joint_upper)
        return q_new, (q_new - q) / dt

    # ------------------------------------------------------------------ misc
    def _estimate_reach(self, n: int = 400) -> float:
        rng = np.random.default_rng(0)
        lo = np.maximum(self.joint_lower, -math.pi)
        hi = np.minimum(self.joint_upper, math.pi)
        best = 0.0
        for _ in range(n):
            q = rng.uniform(lo, hi)
            d = float(np.linalg.norm(self.fk_local(q)[:3, 3] - self.shoulder_local))
            best = max(best, d)
        return best
