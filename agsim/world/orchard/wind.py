"""Cheap spatially coherent wind field and terrain heightmap."""
from __future__ import annotations

import numpy as np

from .kernels import wind_fixed_points, wind_many


class WindField:
    """mean wind + K travelling sinusoidal gust modes (frozen turbulence).

    w(p, t) = U + sum_k a_k sin(kappa_k . (p - U t) + omega_k t + phi_k)

    * U = mean_speed * (cos dir, sin dir, 0); ``direction_deg`` is the
      direction the wind blows TOWARDS, from +x, counter-clockwise.
    * wavelengths 4..40 m (gusts coherent over a few trees), slow intrinsic
      evolution omega_k in 0.05..0.6 rad/s.
    * a_k horizontal unit directions; scaled so each horizontal component has
      standard deviation ``gust_std`` over time (and space); vertical
      component std = 0.3*gust_std.
    """

    def __init__(self, mean_speed: float, gust_std: float, direction_deg: float,
                 rng: np.random.Generator, n_modes: int = 8):
        th = np.deg2rad(direction_deg)
        self.mean = np.array([mean_speed * np.cos(th), mean_speed * np.sin(th), 0.0])
        K = n_modes
        lam = np.exp(rng.uniform(np.log(4.0), np.log(40.0), K))
        ang = rng.uniform(0, 2 * np.pi, K)
        kmag = 2 * np.pi / lam
        self.kvec = np.stack([kmag * np.cos(ang), kmag * np.sin(ang), np.zeros(K)], 1)
        self.omg = rng.uniform(0.05, 0.6, K)
        self.phase = rng.uniform(0, 2 * np.pi, K)
        # Directions: deterministic balanced set so x/y variances are equal.
        dang = rng.uniform(0, np.pi) + np.arange(K) * np.pi / K * 2
        e = np.stack([np.cos(dang), np.sin(dang), np.zeros(K)], 1)
        # each component variance = sum a^2 e_c^2 / 2 ; balanced => sum e_c^2 = K/2
        a = 2.0 * gust_std / np.sqrt(K)
        self.amp = a * e
        self.amp[:, 2] = 0.3 * gust_std * np.sqrt(2.0 / K) * np.where(np.arange(K) % 2 == 0, 1, -1)
        self.gust_std = gust_std

    def at(self, P: np.ndarray, t: float, out: np.ndarray | None = None) -> np.ndarray:
        P = np.ascontiguousarray(np.atleast_2d(P), dtype=np.float64)
        if out is None:
            out = np.empty_like(P)
        wind_many(P, float(t), self.mean, self.kvec, self.omg, self.phase, self.amp, out)
        return out


    def fixed(self, P: np.ndarray) -> "FixedPointWind":
        return FixedPointWind(self, P)


class FixedPointWind:
    """Fast evaluator of a WindField at a fixed point set (branch tips):
    phase(p,t) = psi_k(p) + Om_k t with psi_k = kappa_k.p + phi_k and
    Om_k = omega_k - kappa_k.U; identical values to ``WindField.at``."""

    def __init__(self, wf: WindField, P: np.ndarray):
        self.wf = wf
        P = np.asarray(P, np.float64).reshape(-1, 3)
        psi = P @ wf.kvec.T + wf.phase[None, :]
        self.spsi = np.ascontiguousarray(np.sin(psi))
        self.cpsi = np.ascontiguousarray(np.cos(psi))
        self.Om = wf.omg - wf.kvec @ wf.mean

    def at(self, t: float, out: np.ndarray) -> np.ndarray:
        a = self.Om * t
        wind_fixed_points(self.spsi, self.cpsi, np.sin(a), np.cos(a), self.wf.amp, self.wf.mean, out)
        return out


class Terrain:
    """Smooth random heightmap: sum of M 2-D sinusoids normalised to an RMS
    roughness (m). Vectorised; mean 0."""

    def __init__(self, roughness: float, rng: np.random.Generator, n_modes: int = 12):
        M = n_modes
        lam = np.exp(rng.uniform(np.log(3.0), np.log(25.0), M))
        ang = rng.uniform(0, 2 * np.pi, M)
        k = 2 * np.pi / lam
        self.kx = k * np.cos(ang)
        self.ky = k * np.sin(ang)
        self.ph = rng.uniform(0, 2 * np.pi, M)
        self.a = roughness * np.sqrt(2.0 / M) * np.ones(M)
        self.roughness = roughness

    def height(self, x, y):
        x = np.asarray(x, np.float64)
        y = np.asarray(y, np.float64)
        if self.roughness == 0:
            return np.zeros(np.broadcast(x, y).shape)
        arg = x[..., None] * self.kx + y[..., None] * self.ky + self.ph
        return np.sum(self.a * np.sin(arg), axis=-1)
