"""Hot-path kernels for robot dynamics (numba njit, cache=True; pure-python
fallback with identical semantics when numba is unavailable). OWNER: robots team.

``quad_step`` = multirotor controller + allocation + motor lag + rigid-body
integration for one step; see ``agsim.robots.drone`` for the model description.
"""
from __future__ import annotations

import math

import numpy as np

try:  # pragma: no cover - exercised implicitly
    from numba import njit
    HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    HAVE_NUMBA = False

    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f

G = 9.81

# prm indices
KV, KVI, KATT, KRATE, MAXTILT, TAU, KLIN, CDA, RHO = range(9)


@njit(cache=True)
def _allocate(alloc, fmax, T, tx, ty, tz, out):
    n = out.shape[0]
    s = 1.0
    for i in range(n):
        f0 = alloc[i, 0] * T + alloc[i, 1] * tx + alloc[i, 2] * ty
        if f0 < 0.0:
            f0 = 0.0
        elif f0 > fmax[i]:
            f0 = fmax[i]
        out[i] = f0
    for i in range(n):
        y = alloc[i, 3] * tz
        if y > 1e-12:
            s = min(s, (fmax[i] - out[i]) / y)
        elif y < -1e-12:
            s = min(s, -out[i] / y)
    if s < 0.0:
        s = 0.0
    for i in range(n):
        f = out[i] + s * alloc[i, 3] * tz
        out[i] = min(max(f, 0.0), fmax[i])


@njit(cache=True)
def quad_step(p, v, R, w, f, v_int, st, J, Jinv, mixer, alloc, fmax, prm, vref, rref,
              use_ll, ll, wind, m, dt, landed, out):
    """One multirotor step (in place on p, v, R, w, f, v_int, st[0]=yaw_des).

    out (12,): [T_actual, acc_world(3), spec_force_body(3), v_body(3), f_cmd_sum, takeoff]
    landed: 1 if resting on ground (translational/rotational motion frozen unless T > m g).
    """
    n = f.shape[0]
    # ------------------------------------------------ controller
    if use_ll:
        Tc, tx, ty, tz = ll[0], ll[1], ll[2], ll[3]
    else:
        nv = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        kd = prm[KLIN] + 0.5 * prm[RHO] * prm[CDA] * nv
        e0, e1, e2 = vref[0] - v[0], vref[1] - v[1], vref[2] - v[2]
        if e0 * e0 + e1 * e1 + e2 * e2 < 0.25:
            v_int[0] = min(max(v_int[0] + e0 * dt, -1.0), 1.0)
            v_int[1] = min(max(v_int[1] + e1 * dt, -1.0), 1.0)
            v_int[2] = min(max(v_int[2] + e2 * dt, -1.0), 1.0)
        F0 = m * (prm[KV] * e0 + prm[KVI] * v_int[0]) + kd * v[0]
        F1 = m * (prm[KV] * e1 + prm[KVI] * v_int[1]) + kd * v[1]
        F2 = m * (prm[KV] * e2 + prm[KVI] * v_int[2]) + kd * v[2] + m * G
        if F2 < 0.1 * m * G:
            F2 = 0.1 * m * G
        fxy = math.sqrt(F0 * F0 + F1 * F1)
        lim = F2 * math.tan(prm[MAXTILT])
        if fxy > lim:
            F0 *= lim / fxy
            F1 *= lim / fxy
        nF = math.sqrt(F0 * F0 + F1 * F1 + F2 * F2)
        b30, b31, b32 = F0 / nF, F1 / nF, F2 / nF
        yaw = math.atan2(R[1, 0], R[0, 0])
        yd = st[0] + rref * dt
        dy = (yd - yaw + math.pi) % (2 * math.pi) - math.pi
        if abs(dy) > 0.1:          # yaw set-point anti-windup (was 0.5 rad: with yaw-last
            yd = yaw + math.copysign(0.1, dy)   # allocation saturating it overshot 80 %)
        st[0] = yd
        c0, c1 = math.cos(yd), math.sin(yd)
        # b2 = b3 x b1c (b1c = (c0, c1, 0))
        b20, b21, b22 = -b32 * c1, b32 * c0, b30 * c1 - b31 * c0
        nb = math.sqrt(b20 * b20 + b21 * b21 + b22 * b22)
        b20, b21, b22 = b20 / nb, b21 / nb, b22 / nb
        # b1 = b2 x b3
        b10 = b21 * b32 - b22 * b31
        b11 = b22 * b30 - b20 * b32
        b12 = b20 * b31 - b21 * b30
        # E = Rd^T R ; eR = 0.5 vee(E - E^T)
        Rd = np.empty((3, 3))
        Rd[0, 0], Rd[1, 0], Rd[2, 0] = b10, b11, b12
        Rd[0, 1], Rd[1, 1], Rd[2, 1] = b20, b21, b22
        Rd[0, 2], Rd[1, 2], Rd[2, 2] = b30, b31, b32
        E = Rd.T @ R
        er0 = 0.5 * (E[2, 1] - E[1, 2])
        er1 = 0.5 * (E[0, 2] - E[2, 0])
        er2 = 0.5 * (E[1, 0] - E[0, 1])
        wd0 = -prm[KATT] * er0
        wd1 = -prm[KATT] * er1
        wd2 = -prm[KATT] * er2 + rref
        Jw = J @ w
        d = np.empty(3)
        d[0] = prm[KRATE] * (wd0 - w[0])
        d[1] = prm[KRATE] * (wd1 - w[1])
        d[2] = prm[KRATE] * (wd2 - w[2])
        tq = J @ d
        tx = tq[0] + w[1] * Jw[2] - w[2] * Jw[1]
        ty = tq[1] + w[2] * Jw[0] - w[0] * Jw[2]
        tz = tq[2] + w[0] * Jw[1] - w[1] * Jw[0]
        Tc = F0 * R[0, 2] + F1 * R[1, 2] + F2 * R[2, 2]
    fc = np.empty(n)
    _allocate(alloc, fmax, Tc, tx, ty, tz, fc)
    a = 1.0 - math.exp(-dt / prm[TAU])
    fsum = 0.0
    for i in range(n):
        f[i] += a * (fc[i] - f[i])
        fsum += fc[i]
    wr = mixer @ f
    T = wr[0]
    # ------------------------------------------------ translation
    vr0, vr1, vr2 = v[0] - wind[0], v[1] - wind[1], v[2] - wind[2]
    kdr = prm[KLIN] + 0.5 * prm[RHO] * prm[CDA] * math.sqrt(vr0 * vr0 + vr1 * vr1 + vr2 * vr2)
    ax = (T * R[0, 2] - kdr * vr0) / m
    ay = (T * R[1, 2] - kdr * vr1) / m
    az = (T * R[2, 2] - kdr * vr2) / m - G
    takeoff = 0.0
    if landed:
        if T > m * G * 1.001:
            takeoff = 1.0
        else:
            ax = ay = az = 0.0
            v[0] = v[1] = v[2] = 0.0
            w[0] = w[1] = w[2] = 0.0
    if (not landed) or takeoff > 0:
        p[0] += v[0] * dt + 0.5 * ax * dt * dt
        p[1] += v[1] * dt + 0.5 * ay * dt * dt
        p[2] += v[2] * dt + 0.5 * az * dt * dt
        v[0] += ax * dt
        v[1] += ay * dt
        v[2] += az * dt
        # ------------------------------------------------ rotation
        Jw = J @ w
        r = np.empty(3)
        r[0] = wr[1] - (w[1] * Jw[2] - w[2] * Jw[1])
        r[1] = wr[2] - (w[2] * Jw[0] - w[0] * Jw[2])
        r[2] = wr[3] - (w[0] * Jw[1] - w[1] * Jw[0])
        wdot = Jinv @ r
        m0 = w[0] + 0.5 * wdot[0] * dt
        m1 = w[1] + 0.5 * wdot[1] * dt
        m2 = w[2] + 0.5 * wdot[2] * dt
        w[0] += wdot[0] * dt
        w[1] += wdot[1] * dt
        w[2] += wdot[2] * dt
        th = math.sqrt(m0 * m0 + m1 * m1 + m2 * m2) * dt
        if th > 1e-12:
            kx, ky, kz = m0 * dt / th, m1 * dt / th, m2 * dt / th
            c, s = math.cos(th), math.sin(th)
            C = 1.0 - c
            Rw = np.empty((3, 3))
            Rw[0, 0] = c + kx * kx * C
            Rw[0, 1] = kx * ky * C - kz * s
            Rw[0, 2] = kx * kz * C + ky * s
            Rw[1, 0] = ky * kx * C + kz * s
            Rw[1, 1] = c + ky * ky * C
            Rw[1, 2] = ky * kz * C - kx * s
            Rw[2, 0] = kz * kx * C - ky * s
            Rw[2, 1] = kz * ky * C + kx * s
            Rw[2, 2] = c + kz * kz * C
            R[:, :] = R @ Rw
    out[0] = T
    out[1], out[2], out[3] = ax, ay, az
    # specific force in body: R^T (a + g e3)
    sz = az + G
    out[4] = R[0, 0] * ax + R[1, 0] * ay + R[2, 0] * sz
    out[5] = R[0, 1] * ax + R[1, 1] * ay + R[2, 1] * sz
    out[6] = R[0, 2] * ax + R[1, 2] * ay + R[2, 2] * sz
    out[7] = R[0, 0] * v[0] + R[1, 0] * v[1] + R[2, 0] * v[2]
    out[8] = R[0, 1] * v[0] + R[1, 1] * v[1] + R[2, 1] * v[2]
    out[9] = R[0, 2] * v[0] + R[1, 2] * v[1] + R[2, 2] * v[2]
    out[10] = fsum
    out[11] = takeoff


# ====================================================================== serial arms
@njit(cache=True)
def _motion(axis, typ, q, M):
    """Fill 4x4 joint motion transform M."""
    for a in range(4):
        for b in range(4):
            M[a, b] = 1.0 if a == b else 0.0
    if typ == 0:
        x, y, z = axis[0], axis[1], axis[2]
        c, s = math.cos(q), math.sin(q)
        C = 1.0 - c
        M[0, 0] = c + x * x * C
        M[0, 1] = x * y * C - z * s
        M[0, 2] = x * z * C + y * s
        M[1, 0] = y * x * C + z * s
        M[1, 1] = c + y * y * C
        M[1, 2] = y * z * C - x * s
        M[2, 0] = z * x * C - y * s
        M[2, 1] = z * y * C + x * s
        M[2, 2] = c + z * z * C
    else:
        M[0, 3] = axis[0] * q
        M[1, 3] = axis[1] * q
        M[2, 3] = axis[2] * q


@njit(cache=True)
def chain_fk(origins, axes, types, T_mount, T_tip, q, frames, tip):
    """frames[i] = joint i frame (after origin, before motion) in base_link; tip = tcp (4,4)."""
    n = q.shape[0]
    T = T_mount.copy()
    M = np.empty((4, 4))
    for i in range(n):
        T = T @ origins[i]
        frames[i, :, :] = T
        _motion(axes[i], types[i], q[i], M)
        T = T @ M
    tip[:, :] = T @ T_tip


@njit(cache=True)
def chain_jacobian(origins, axes, types, T_mount, T_tip, q, J, p):
    n = q.shape[0]
    frames = np.empty((n, 4, 4))
    tip = np.empty((4, 4))
    chain_fk(origins, axes, types, T_mount, T_tip, q, frames, tip)
    p[0], p[1], p[2] = tip[0, 3], tip[1, 3], tip[2, 3]
    for i in range(n):
        F = frames[i]
        a = axes[i]
        z0 = F[0, 0] * a[0] + F[0, 1] * a[1] + F[0, 2] * a[2]
        z1 = F[1, 0] * a[0] + F[1, 1] * a[1] + F[1, 2] * a[2]
        z2 = F[2, 0] * a[0] + F[2, 1] * a[1] + F[2, 2] * a[2]
        if types[i] == 0:
            r0, r1, r2 = p[0] - F[0, 3], p[1] - F[1, 3], p[2] - F[2, 3]
            J[0, i] = z1 * r2 - z2 * r1
            J[1, i] = z2 * r0 - z0 * r2
            J[2, i] = z0 * r1 - z1 * r0
        else:
            J[0, i], J[1, i], J[2, i] = z0, z1, z2


@njit(cache=True)
def _dls(J, e, lam2, blocked):
    """dq = Jb^T (Jb Jb^T + lam2 I)^-1 e with blocked columns zeroed; also returns pinv-projector data."""
    n = J.shape[1]
    Jb = J.copy()
    for i in range(n):
        if blocked[i]:
            Jb[0, i] = Jb[1, i] = Jb[2, i] = 0.0
    A = Jb @ Jb.T
    for k in range(3):
        A[k, k] += lam2
    Ainv = np.linalg.inv(A)
    return Jb, Ainv


@njit(cache=True)
def arm_track(origins, axes, types, T_mount, T_tip, q, target, lo, hi, vmax, home, kp, ee_vmax, lam,
              null_gain, null_on, dt, q_out, qd_out):
    """One resolved-rate DLS step toward target (base_link). Writes q_out, qd_out; returns |error|."""
    n = q.shape[0]
    J = np.empty((3, n))
    p = np.empty(3)
    chain_jacobian(origins, axes, types, T_mount, T_tip, q, J, p)
    e = target - p
    err = math.sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2])
    v = kp * e
    nv = kp * err
    if nv > ee_vmax:
        v *= ee_vmax / nv
    lam2 = lam * lam
    blocked = np.zeros(n, np.bool_)
    Jb, Ainv = _dls(J, v, lam2, blocked)
    dq = Jb.T @ (Ainv @ v)
    any_b = False
    for i in range(n):
        if (q[i] <= lo[i] + 1e-9 and dq[i] < 0) or (q[i] >= hi[i] - 1e-9 and dq[i] > 0):
            blocked[i] = True
            any_b = True
    if any_b:
        Jb, Ainv = _dls(J, v, lam2, blocked)
        dq = Jb.T @ (Ainv @ v)
    if null_on and n > 3 and null_gain > 0:
        Jp = Jb.T @ Ainv                       # n x 3
        z = null_gain * (home - q)
        dq += z - Jp @ (Jb @ z)
    ratio = 0.0
    for i in range(n):
        r = abs(dq[i]) / vmax[i]
        if r > ratio:
            ratio = r
    if ratio > 1.0:
        dq /= ratio
    for i in range(n):
        qn = min(max(q[i] + dq[i] * dt, lo[i]), hi[i])
        q_out[i] = qn
        qd_out[i] = (qn - q[i]) / dt
    return err
