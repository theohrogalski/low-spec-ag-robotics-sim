"""Numba hot loops for the orchard world (wind field, branch springs, fruit
pendulums). All kernels are pure functions over SoA arrays, ``cache=True``.

If numba is unavailable they run as (slow) plain Python so the package still
imports; install numba for the advertised performance.
"""
from __future__ import annotations

import math

import numpy as np

try:  # pragma: no cover - LLVM crash workaround on this CPU (perf team)
    from agsim.perf import numba_cpu_workaround
    numba_cpu_workaround()
except Exception:  # pragma: no cover
    pass

try:  # pragma: no cover - exercised implicitly
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f

# fruit "phase" codes inside the kernel (independent of FruitState)
GZ = -9.81


@njit(cache=True, fastmath=False)
def wind_many(P, t, mean, kvec, omg, phase, amp, out):
    """Spatially coherent wind: mean + sum_k amp_k sin(k.(p - mean t) + omg_k t + phi_k).

    P (M,3) points; out (M,3) written. Frozen-turbulence advection by the
    mean wind gives spatial coherence (nearby trees see the same gust a
    moment apart)."""
    M = P.shape[0]
    K = kvec.shape[0]
    for i in range(M):
        wx = mean[0]; wy = mean[1]; wz = mean[2]
        px = P[i, 0] - mean[0] * t
        py = P[i, 1] - mean[1] * t
        pz = P[i, 2] - mean[2] * t
        for k in range(K):
            s = math.sin(kvec[k, 0] * px + kvec[k, 1] * py + kvec[k, 2] * pz
                         + omg[k] * t + phase[k])
            wx += amp[k, 0] * s
            wy += amp[k, 1] * s
            wz += amp[k, 2] * s
        out[i, 0] = wx; out[i, 1] = wy; out[i, 2] = wz


@njit(cache=True)
def osc_coeffs(k, m, zeta, dt, out):
    """Exact propagator of x'' + 2 zeta w x' + w^2 x = 0 over dt (underdamped).
    out (B,4) = a11 a12 a21 a22 so [y,v]_{n+1} = A [y,v]_n."""
    for b in range(k.shape[0]):
        w = math.sqrt(k[b] / m[b])
        z = zeta[b]
        wd = w * math.sqrt(max(1.0 - z * z, 1e-6))
        E = math.exp(-z * w * dt)
        C = math.cos(wd * dt)
        S = math.sin(wd * dt)
        out[b, 0] = E * (C + z * w / wd * S)
        out[b, 1] = E * S / wd
        out[b, 2] = -E * w * w / wd * S
        out[b, 3] = E * (C - z * w / wd * S)


@njit(cache=True)
def branch_step(disp, vel, acc, fext, wind, wcoef, k, A, constrained, dt):
    """Advance B compliant branch tips (3-D damped spring-mass each) by dt.

    Force held constant over the step: F = fext + wcoef*|w|*w (quadratic drag
    on the leaves/twig), solved exactly (unconditionally stable)."""
    B = disp.shape[0]
    for b in range(B):
        if constrained[b]:
            acc[b, 0] = 0.0; acc[b, 1] = 0.0; acc[b, 2] = 0.0
            continue
        wx = wind[b, 0]; wy = wind[b, 1]; wz = wind[b, 2]
        sp = math.sqrt(wx * wx + wy * wy + wz * wz)
        a11 = A[b, 0]; a12 = A[b, 1]; a21 = A[b, 2]; a22 = A[b, 3]
        for j in range(3):
            F = fext[b, j] + wcoef[b] * sp * wind[b, j]
            xe = F / k[b]
            y = disp[b, j] - xe
            v = vel[b, j]
            yn = a11 * y + a12 * v
            vn = a21 * y + a22 * v
            acc[b, j] = (vn - v) / dt
            disp[b, j] = yn + xe
            vel[b, j] = vn


@njit(cache=True)
def fruit_step(state, awake, still_t, node_of, phi, anchor_rest, L, u, w,
               pos, vel, anchor, ndisp, nvel, nacc, nwind, drag, damp,
               dt, h_max, a_wake, sleep_after):
    """Advance all ON_TREE fruits.

    Sleeping fruit (awake==0): rigidly follow their branch anchor, hanging
    straight down (analytic quasi-static; wind tilt of a 0.2 kg fruit is
    < 1 deg and neglected). They wake if the anchor acceleration exceeds
    ``a_wake`` (strong gust, branch recoil after a neighbour detaches).

    Awake fruit: spherical pendulum, point mass at distance L below the
    anchor, integrated with a Stormer-Verlet (half kick / exact rotation of u by
    omega*h / half kick) Lie-group step on the unit sphere:
        alpha = u x (g + drag*|w-v|(w-v) - a_anchor) / L - damp*omega
    Returns number of awake fruits after the step.
    """
    N = state.shape[0]
    nsub = int(math.ceil(dt / h_max))
    if nsub < 1:
        nsub = 1
    h = dt / nsub
    n_awake = 0
    for i in range(N):
        if state[i] != 0:
            continue
        b = node_of[i]
        p = phi[i]
        ax = anchor_rest[i, 0] + p * ndisp[b, 0]
        ay = anchor_rest[i, 1] + p * ndisp[b, 1]
        az = anchor_rest[i, 2] + p * ndisp[b, 2]
        avx = p * nvel[b, 0]; avy = p * nvel[b, 1]; avz = p * nvel[b, 2]
        aax = p * nacc[b, 0]; aay = p * nacc[b, 1]; aaz = p * nacc[b, 2]
        anchor[i, 0] = ax; anchor[i, 1] = ay; anchor[i, 2] = az
        Li = L[i]
        if awake[i] == 0:
            if aax * aax + aay * aay + aaz * aaz > a_wake * a_wake:
                awake[i] = 1
                still_t[i] = 0.0
            else:
                pos[i, 0] = ax; pos[i, 1] = ay; pos[i, 2] = az - Li
                vel[i, 0] = avx; vel[i, 1] = avy; vel[i, 2] = avz
                continue
        # ---- awake: pendulum
        ux = u[i, 0]; uy = u[i, 1]; uz = u[i, 2]
        ox = w[i, 0]; oy = w[i, 1]; oz = w[i, 2]
        for s in range(nsub):
            # Stormer-Verlet on S^2: half kick, exact rotation, half kick
            for half in range(2):
                vx = avx + Li * (oy * uz - oz * uy)
                vy = avy + Li * (oz * ux - ox * uz)
                vz = avz + Li * (ox * uy - oy * ux)
                rx = nwind[b, 0] - vx; ry = nwind[b, 1] - vy; rz = nwind[b, 2] - vz
                rs = math.sqrt(rx * rx + ry * ry + rz * rz) * drag[i]
                gx = rs * rx - aax
                gy = rs * ry - aay
                gz = GZ + rs * rz - aaz
                alx = (uy * gz - uz * gy) / Li - damp * ox
                aly = (uz * gx - ux * gz) / Li - damp * oy
                alz = (ux * gy - uy * gx) / Li - damp * oz
                hh = 0.5 * h
                ox += hh * alx; oy += hh * aly; oz += hh * alz
                d = ox * ux + oy * uy + oz * uz
                ox -= d * ux; oy -= d * uy; oz -= d * uz
                if half == 1:
                    break
                om = math.sqrt(ox * ox + oy * oy + oz * oz)
                if om > 1e-12:
                    th = om * h
                    c = math.cos(th); sn = math.sin(th)
                    kx = ox / om; ky = oy / om; kz = oz / om
                    cx = ky * uz - kz * uy
                    cy = kz * ux - kx * uz
                    cz = kx * uy - ky * ux
                    ux = ux * c + cx * sn
                    uy = uy * c + cy * sn
                    uz = uz * c + cz * sn
                    nn = math.sqrt(ux * ux + uy * uy + uz * uz)
                    ux /= nn; uy /= nn; uz /= nn
                    # rotation about omega keeps omega _|_ u (no re-projection needed)
        u[i, 0] = ux; u[i, 1] = uy; u[i, 2] = uz
        w[i, 0] = ox; w[i, 1] = oy; w[i, 2] = oz
        pos[i, 0] = ax + Li * ux; pos[i, 1] = ay + Li * uy; pos[i, 2] = az + Li * uz
        vel[i, 0] = avx + Li * (oy * uz - oz * uy)
        vel[i, 1] = avy + Li * (oz * ux - ox * uz)
        vel[i, 2] = avz + Li * (ox * uy - oy * ux)
        # ---- sleep test: near rest pose and slow
        om2 = ox * ox + oy * oy + oz * oz
        tilt2 = ux * ux + uy * uy
        if om2 < 0.05 * 0.05 and tilt2 < 0.03 * 0.03:
            still_t[i] += dt
            if still_t[i] >= sleep_after:
                awake[i] = 0
                u[i, 0] = 0.0; u[i, 1] = 0.0; u[i, 2] = -1.0
                w[i, 0] = 0.0; w[i, 1] = 0.0; w[i, 2] = 0.0
                pos[i, 0] = ax; pos[i, 1] = ay; pos[i, 2] = az - Li
                continue
        else:
            still_t[i] = 0.0
        n_awake += 1
    return n_awake


@njit(cache=True)
def seg_seg_dist2(p0, p1, q0, q1):
    """Squared distance between segments p0p1 and q0q1 (Ericson 5.1.9)."""
    d1x = p1[0] - p0[0]; d1y = p1[1] - p0[1]; d1z = p1[2] - p0[2]
    d2x = q1[0] - q0[0]; d2y = q1[1] - q0[1]; d2z = q1[2] - q0[2]
    rx = p0[0] - q0[0]; ry = p0[1] - q0[1]; rz = p0[2] - q0[2]
    a = d1x * d1x + d1y * d1y + d1z * d1z
    e = d2x * d2x + d2y * d2y + d2z * d2z
    f = d2x * rx + d2y * ry + d2z * rz
    eps = 1e-14
    if a <= eps and e <= eps:
        return rx * rx + ry * ry + rz * rz
    if a <= eps:
        s = 0.0
        t = min(max(f / e, 0.0), 1.0)
    else:
        c = d1x * rx + d1y * ry + d1z * rz
        if e <= eps:
            t = 0.0
            s = min(max(-c / a, 0.0), 1.0)
        else:
            b = d1x * d2x + d1y * d2y + d1z * d2z
            den = a * e - b * b
            if den != 0.0:
                s = min(max((b * f - c * e) / den, 0.0), 1.0)
            else:
                s = 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = min(max(-c / a, 0.0), 1.0)
            elif t > 1.0:
                t = 1.0
                s = min(max((b - c) / a, 0.0), 1.0)
    dx = (p0[0] + d1x * s) - (q0[0] + d2x * t)
    dy = (p0[1] + d1y * s) - (q0[1] + d2y * t)
    dz = (p0[2] + d1z * s) - (q0[2] + d2z * t)
    return dx * dx + dy * dy + dz * dz


@njit(cache=True)
def path_capsule_hits(path, cp0, cp1, crad, cand, clearance, out_d):
    """For each candidate capsule c (indices ``cand``) compute the minimum over
    path segments of (segment distance - capsule radius - clearance); stored
    in out_d (len(cand)). Negative => the swept tool intersects the capsule."""
    K = path.shape[0]
    for j in range(cand.shape[0]):
        c = cand[j]
        best = 1e30
        for s in range(K - 1):
            d2 = seg_seg_dist2(path[s], path[s + 1], cp0[c], cp1[c])
            if d2 < best:
                best = d2
        out_d[j] = math.sqrt(best) - crad[c] - clearance


@njit(cache=True)
def wind_fixed_points(spsi, cpsi, sO, cO, amp, mean, out):
    """Same field as ``wind_many`` for points fixed in space, using
    sin(psi + Om t) = sin(psi) cos(Om t) + cos(psi) sin(Om t) with the
    per-point phases psi precomputed (only K sin/cos per step)."""
    M, Kn = spsi.shape
    for i in range(M):
        wx = mean[0]; wy = mean[1]; wz = mean[2]
        for k in range(Kn):
            s = spsi[i, k] * cO[k] + cpsi[i, k] * sO[k]
            wx += amp[k, 0] * s
            wy += amp[k, 1] * s
            wz += amp[k, 2] * s
        out[i, 0] = wx; out[i, 1] = wy; out[i, 2] = wz
