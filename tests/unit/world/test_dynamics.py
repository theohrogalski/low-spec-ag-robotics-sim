"""Fruit pendulum / branch spring dynamics vs closed-form oracles + sleep/wake + perf."""
import time

import numpy as np
import pytest

from agsim.world.orchard import kernels as K

from .conftest import isolated_fruits, make_env

G = 9.81


def _tilt(env, i, th0):
    env._awake[i] = 1
    u = np.array([np.sin(th0), 0.0, -np.cos(th0)])
    env._u[i] = u
    env._w[i] = 0.0
    env.fruits.pos[i] = env.fruits.anchor[i] + env._L[i] * u


def _swing(env, i, T, dt=0.01):
    f = env.fruits
    xs, E = [], []
    for _ in range(int(round(T / dt))):
        env.step(dt)
        d = f.pos[i] - f.anchor[i]
        xs.append(d[0])
        E.append(G * f.pos[i, 2] + 0.5 * f.vel[i] @ f.vel[i])
    return np.array(xs), np.array(E)


def test_small_angle_period_matches_2pi_sqrt_L_over_g():
    env = make_env(physics={"fruit_zeta": 0.0})
    env._damp = 0.0
    for i in isolated_fruits(env, 3):
        _tilt(env, i, 0.05)
        xs, _ = _swing(env, i, 6.0)
        s = np.sign(xs)
        idx = np.nonzero(s[1:] != s[:-1])[0]
        # sub-step linear interpolation of zero crossings
        tz = (idx + xs[idx] / (xs[idx] - xs[idx + 1])) * 0.01
        T_meas = 2 * np.mean(np.diff(tz))
        T_th = 2 * np.pi * np.sqrt(env._L[i] / G)
        # finite amplitude correction (1 + th0^2/16) is 1.6e-4 -> negligible
        assert abs(T_meas / T_th - 1) < 0.01, (T_meas, T_th)


def test_energy_conserved_without_damping():
    env = make_env(physics={"fruit_zeta": 0.0})
    env._damp = 0.0
    env._drag[:] = 0.0                # no air drag either: conservative system
    i = isolated_fruits(env, 1)[0]
    _tilt(env, i, 0.6)               # large amplitude, ~34 deg
    _, E = _swing(env, i, 10.0)
    swing_E = E.max() - (G * (env.fruits.anchor[i, 2] - env._L[i]))   # energy above bottom
    drift = (E.max() - E.min()) / swing_E
    secular = abs(E[-100:].mean() - E[:100].mean()) / swing_E
    print(f"\nENERGY 0.6 rad, 10 s: fluctuation {drift:.2e}, secular {secular:.2e}")
    assert drift < 0.01 and secular < 0.002, (drift, secular)


def test_damped_amplitude_decay_rate():
    env = make_env()
    i = isolated_fruits(env, 1)[0]
    _tilt(env, i, 0.1)
    xs, _ = _swing(env, i, 3.0)
    n = len(xs)
    a0 = np.abs(xs[: n // 6]).max(); a1 = np.abs(xs[-n // 6:]).max()
    t_mid = (np.argmax(np.abs(xs[-n // 6:])) + n - n // 6 - np.argmax(np.abs(xs[: n // 6]))) * 0.01
    rate = np.log(a0 / a1) / t_mid
    assert abs(rate - env._damp / 2) / (env._damp / 2) < 0.15, (rate, env._damp / 2)


def test_branch_oscillator_exact_solution():
    k = np.array([500.0]); m = np.array([0.3]); z = np.array([0.1])
    dt = 0.01
    A = np.zeros((1, 4)); K.osc_coeffs(k, m, z, dt, A)
    disp = np.zeros((1, 3)); vel = np.zeros((1, 3)); acc = np.zeros((1, 3))
    F = np.array([[0.0, 5.0, 0.0]])
    ys = []
    for _ in range(300):
        K.branch_step(disp, vel, acc, F, np.zeros((1, 3)), np.zeros(1), k, A, np.zeros(1, bool), dt)
        ys.append(disp[0, 1])
    t = np.arange(1, 301) * dt
    w = np.sqrt(k[0] / m[0]); wd = w * np.sqrt(1 - z[0] ** 2)
    exact = 5.0 / k[0] * (1 - np.exp(-z[0] * w * t) * (np.cos(wd * t) + z[0] * w / wd * np.sin(wd * t)))
    np.testing.assert_allclose(ys, exact, atol=1e-9)


def test_idle_world_stays_asleep_and_kicked_fruit_resleeps(env):
    for _ in range(50):
        env.step(0.01)
    assert env.n_awake == 0
    i = isolated_fruits(env, 1)[0]
    env._wake(i, np.array([1.0, 0.0, 0.0]))
    env.step(0.01)
    assert env.n_awake == 1
    p_disp = np.linalg.norm(env.fruits.pos[i] - (env.fruits.anchor[i] - [0, 0, env._L[i]]))
    assert p_disp > 1e-4
    for _ in range(1500):
        env.step(0.01)
    assert env.n_awake == 0 and env._awake[i] == 0


def test_branch_jerk_wakes_fruit_on_that_branch(env):
    env.step(0.01)
    b = env._node_of[0]
    env._nvel[b] = [0.0, 0.5, 0.0]
    env.step(0.01)
    members = env._node_members(b)
    assert np.all(env._awake[members] == 1)
    assert env.n_awake == members.size


def test_gusty_wind_moves_branches_and_fruit_follow():
    env = make_env(wind={"mean_speed": 3.0, "gust_std": 1.5})
    p0 = env.fruits.pos.copy()
    for _ in range(200):
        env.step(0.01)
    d = np.linalg.norm(env.fruits.pos - p0, axis=1)
    assert d.max() > 1e-4 and d.max() < 0.05
    # anchor stays consistent with node displacement for sleeping fruit
    f = env.fruits
    np.testing.assert_allclose(f.anchor, env._anchor_rest + env._phi[:, None] * env._ndisp[env._node_of],
                               atol=1e-12)


def test_step_performance_20k_fruit(record_property):
    env = make_env(rows=6, trees_per_row=16, fruits_per_tree=[200, 220],
                   wind={"mean_speed": 2.0, "gust_std": 1.0})
    assert env.fruits.n > 18000
    for _ in range(20):
        env.step(0.01)
    n = 300
    t = time.perf_counter()
    for _ in range(n):
        env.step(0.01)
    idle_ms = (time.perf_counter() - t) / n * 1e3
    rng = np.random.default_rng(0)
    for i in rng.choice(env.fruits.n, 300, replace=False):
        env._wake(i, rng.normal(size=3))
    t = time.perf_counter()
    for _ in range(100):
        env.step(0.01)
    busy_ms = (time.perf_counter() - t) / 100 * 1e3
    print(f"\nPERF fruits={env.fruits.n} nodes={env._ndisp.shape[0]} idle={idle_ms:.3f} ms/step "
          f"300awake={busy_ms:.3f} ms/step")
    record_property("idle_ms", idle_ms)
    assert idle_ms < 2.0      # target well under 1 ms; lenient for shared machine
    assert busy_ms < 3.0
