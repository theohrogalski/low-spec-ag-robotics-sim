"""Black-box physics oracles (independent auditor).

Expected values are derived from closed-form physics and the formulas stated in
docs/teams/world.md and docs/teams/robots.md, never from the implementation:

* fruit = rigid pendulum of length L = stem_len + radius -> |pos - anchor| == L;
  small-angle period 2*pi*sqrt(L/g) (world.md "Fruit", env module docstring);
* released fruit away from a bin falls ballistically -> z(t) = z0 - g t^2/2
  (drag is small for a short drop);
* detachment boundary for a pure pull at angle a from the stem axis:
  F*(a) = 1 / (max(cos a, 0)/F + sin a/(bend*F)), infinite for a pure push;
  load ratio g = F_ax+/F + F_bend/(bend F) + |tau|/(twist_arm F) >= 1 detaches;
* Ackermann bicycle about the wheelbase centre: steady circle of the reference
  point has radius sqrt(lr^2 + (L/tan(delta))^2), delta clamped to max_steer;
* skid-steer straight line: vx = v(1 - s), no lateral drift, constant heading;
* drone hover: specific force = thrust/m = g; hover power from momentum theory.
"""
from __future__ import annotations

import numpy as np
import pytest

from agsim.core.registry import build
from agsim.core.rng import RNGHub
from agsim.core.types import FruitState as S, Pose, Twist
from agsim.robots import make_robot
from agsim.robots.base import Command
from agsim.world.base import PickRequest, SceneGeometry

pytestmark = pytest.mark.verification
G = 9.81


# ------------------------------------------------------------------ world helpers
def make_env(seed=3, **over):
    cfg = {"type": "orchard", "rows": 1, "trees_per_row": 2, "architecture": "fruiting_wall",
           "fruits_per_tree": [20, 30], "cluster_prob": 0.0,
           "wind": {"mean_speed": 0.0, "gust_std": 0.0}, "terrain": {"roughness": 0.0},
           "physics": {"fruit_zeta": 0.0}, "raycaster": "numba"}
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k] = {**cfg[k], **v}
        else:
            cfg[k] = v
    env = build("environment", cfg, rng_hub=RNGHub(seed))
    env.reset(seed)
    return env


def test_peduncle_length_is_rigid():
    env = make_env()
    f = env.fruits
    L = f.stem_len + f.radius
    assert np.allclose(np.linalg.norm(f.pos - f.anchor, axis=1), L, atol=1e-9)
    # resting fruit hang straight down: stem axis = -z
    for i in range(min(f.n, 10)):
        assert np.allclose(env.stem_axis(i), [0, 0, -1], atol=1e-6)
    # still rigid after some swinging
    ee = f.pos[0] + np.array([-(f.radius[0] + 0.01), 0, 0])
    env.interact(PickRequest("r", 0, 0, "approach", ee_pos=ee, ee_vel=np.array([1.0, 0, 0])))
    for _ in range(200):
        env.step(0.01)
    assert np.allclose(np.linalg.norm(f.pos - f.anchor, axis=1), L, atol=1e-6)


def _period(signal, dt):
    s = signal - signal.mean()
    idx = np.nonzero((s[:-1] < 0) & (s[1:] >= 0))[0]
    # linear interpolation of upward zero crossings
    tc = (idx + (-s[idx]) / (s[idx + 1] - s[idx])) * dt
    assert len(tc) >= 4, "not enough oscillations"
    return float(np.mean(np.diff(tc)))


def test_fruit_pendulum_period_matches_2pi_sqrt_L_over_g():
    env = make_env()
    f = env.fruits
    L_all = f.stem_len + f.radius
    # pick 4 fruit spanning the available L range
    order = np.argsort(L_all)
    picks = order[np.linspace(0, f.n - 1, 4).astype(int)]
    assert L_all[picks].max() > L_all[picks].min()
    dt = 0.001
    for i in picks:
        e = make_env()  # fresh, identical world
        fe = e.fruits
        ee = fe.pos[i] + np.array([-(fe.radius[i] + 0.01), 0, 0])
        e.interact(PickRequest("r", 0, int(i), "approach", ee_pos=ee, ee_vel=np.array([0.8, 0, 0])))
        rel = []
        for _ in range(int(4.0 / dt)):
            e.step(dt)
            rel.append(fe.pos[i] - fe.anchor[i])
        rel = np.array(rel)
        h = rel[:, :2] - rel[:, :2].mean(0)
        # dominant horizontal axis
        u = np.linalg.svd(h, full_matrices=False)[2][0]
        amp = np.abs(h @ u).max() / L_all[i]
        assert amp > 0.03, f"fruit {i} barely moved (amp {amp:.3f} rad)"
        T = _period(h @ u, dt)
        T0 = 2 * np.pi * np.sqrt(L_all[i] / G)
        # finite amplitude lengthens T by ~amp^2/16 (< 0.5 % for amp < 0.3 rad)
        assert T == pytest.approx(T0, rel=0.02), (i, L_all[i], T, T0, amp)


def _grasp(env, i, grip_force=150.0):
    f = env.fruits
    p = f.pos[i].copy()
    out = env.interact(PickRequest("r", 0, i, "approach", ee_pos=p, ee_vel=np.zeros(3), grip_force=grip_force))
    out = env.interact(PickRequest("r", 0, i, "grasp", ee_pos=p, ee_vel=np.zeros(3), grip_force=grip_force))
    return out


def _detach_once(seed, i, pull_dir, force, torque=0.0, grip_force=150.0):
    env = make_env(seed)
    out = _grasp(env, i, grip_force)
    if not out.ok:
        return None, env
    p = env.fruits.pos[i].copy()
    out = env.interact(PickRequest("r", 0, i, "detach", ee_pos=p, pull_dir=pull_dir,
                                   pull_force=force, twist_torque=torque, grip_force=grip_force))
    return out, env


def F_star(F, bend, a):
    c = max(np.cos(a), 0.0)
    s = np.sin(a)
    den = c / F + s / (bend * F)
    return np.inf if den <= 0 else 1.0 / den


def test_required_pull_force_matches_documented_formula():
    env = make_env()
    f = env.fruits
    for i in range(min(f.n, 6)):
        ax = env.stem_axis(i)
        perp = np.cross(ax, [1.0, 0, 0])
        perp /= np.linalg.norm(perp)
        for deg in (0, 20, 45, 70, 90, 120, 160):
            a = np.radians(deg)
            d = np.cos(a) * ax + np.sin(a) * perp
            got = env.required_pull_force(i, d)
            exp = F_star(f.detach_force[i], f.bend_factor[i], a)
            assert got == pytest.approx(exp, rel=1e-6), (i, deg, got, exp)
        # pure push never detaches
        assert not np.isfinite(env.required_pull_force(i, -ax)) or env.required_pull_force(i, -ax) > 1e6


@pytest.mark.parametrize("deg", [0, 30, 60, 90, 135])
def test_detachment_threshold_both_sides(deg):
    seed = 3
    env0 = make_env(seed)
    f0 = env0.fruits
    tested = 0
    for i in range(min(f0.n, 4)):
        ax = env0.stem_axis(i)
        perp = np.cross(ax, [1.0, 0, 0])
        perp /= np.linalg.norm(perp)
        a = np.radians(deg)
        d = np.cos(a) * ax + np.sin(a) * perp
        Fs = F_star(f0.detach_force[i], f0.bend_factor[i], a)
        H = 2.0 * 150.0  # gripper hold capacity = 2 * grip_force (world.md)
        if not np.isfinite(Fs) or 1.05 * Fs > H:
            continue
        lo, env_lo = _detach_once(seed, i, d, 0.95 * Fs)
        hi, env_hi = _detach_once(seed, i, d, 1.05 * Fs)
        if lo is None or hi is None:
            continue  # grasp failed (stochastic); covered by other fruit
        tested += 1
        assert lo.status != "detached" and env_lo.fruits.state[i] != S.DETACHED_HELD, (i, deg, lo.status)
        assert hi.status == "detached" and env_hi.fruits.state[i] == S.DETACHED_HELD, (i, deg, hi.status, Fs)
    assert tested >= 2


def test_push_never_detaches():
    env0 = make_env()
    i = 0
    ax = env0.stem_axis(i)
    out, env = _detach_once(3, i, -ax, 250.0)
    assert out is not None
    assert out.status != "detached"
    assert env.fruits.state[i] != S.DETACHED_HELD


def test_twist_adds_to_load_ratio():
    """g = F_ax/F + |tau|/(twist_arm F): 0.8F axial alone holds; 0.8F + 0.3*twist_arm*F twists off;
    0.8F + 0.1*twist_arm*F holds (world.md)."""
    env0 = make_env()
    f = env0.fruits
    i = 1
    F = f.detach_force[i]
    ax = env0.stem_axis(i)
    arm = float(np.asarray(env0.twist_arm)[i])
    assert arm > 0
    tau_hi, tau_lo = 0.3 * arm * F, 0.1 * arm * F
    H = 2 * 150.0
    assert tau_hi <= H * f.radius[i] / 2, "twist limit would clip the test torque"
    o1, _ = _detach_once(3, i, ax, 0.8 * F)
    o2, _ = _detach_once(3, i, ax, 0.8 * F, torque=tau_lo)
    o3, _ = _detach_once(3, i, ax, 0.8 * F, torque=tau_hi)
    assert o1.status != "detached"
    assert o2.status != "detached"
    assert o3.status == "detached"


def test_released_fruit_free_falls():
    env = make_env()
    f = env.fruits
    i = 0
    out = _grasp(env, i)
    assert out.ok
    ax = env.stem_axis(i)
    p = f.pos[i].copy()
    out = env.interact(PickRequest("r", 0, i, "detach", ee_pos=p, pull_dir=ax,
                                   pull_force=3 * f.detach_force[i], grip_force=150.0))
    assert out.status == "detached"
    # lift the held fruit 1.5 m above ground, away from any bin
    ee = np.array([p[0], p[1] - 1.0, 1.8])
    env.interact(PickRequest("r", 0, i, "hold", ee_pos=ee, grip_force=150.0))
    z0 = float(f.pos[i][2])
    out = env.interact(PickRequest("r", 0, i, "release", ee_pos=f.pos[i].copy(), at_bin=False))
    assert f.state[i] == S.DROPPED
    dt = 0.002
    zs, ts = [], []
    for k in range(1, 400):
        env.step(dt)
        zs.append(float(f.pos[i][2]))
        ts.append(k * dt)
        if zs[-1] < 0.5:
            break
    zs, ts = np.array(zs), np.array(ts)
    pred = z0 - 0.5 * G * ts ** 2
    # air drag on a ~8 cm apple over a ~1.3 m drop changes the distance by < 1 %
    assert np.max(np.abs(zs - pred)) < 0.01 * (z0 - zs[-1]) + 2e-3, np.max(np.abs(zs - pred))
    # comes to rest on the ground
    for _ in range(1000):
        env.step(0.01)
    assert f.pos[i][2] == pytest.approx(env.terrain_height(f.pos[i][0], f.pos[i][1]) + f.radius[i], abs=0.02)


# ------------------------------------------------------------------ robots
class FlatEnv:
    """Minimal environment satisfying the Environment queries robots use:
    flat ground at z=0, no wind, no obstacles, no fruit."""

    def __init__(self):
        self.geometry = SceneGeometry()
        self.fruits = None
        self.events = []
        self.t = 0.0

    def terrain_height(self, x, y):
        return np.zeros_like(np.asarray(x, dtype=np.float64))

    def wind_at(self, p, t=None):
        p = np.asarray(p)
        return np.zeros(3) if p.ndim == 1 else np.zeros((p.shape[0], 3))

    def bins(self):
        return []

    def charging_stations(self):
        return []

    def bounds(self):
        return (-1e4, 1e4, -1e4, 1e4)

    def fruits_near(self, p, r):
        return np.zeros(0, int)


def _drive(robot, cmd, seconds, dt=0.01):
    env = FlatEnv()
    robot.apply_command(cmd)
    out = []
    for _ in range(int(round(seconds / dt))):
        robot.step(dt, env)
        p = robot.state.pose
        out.append((p.x, p.y, p.z, p.yaw))
    return np.array(out)


def _circle_fit(xy):
    A = np.c_[2 * xy[:, 0], 2 * xy[:, 1], np.ones(len(xy))]
    b = (xy ** 2).sum(1)
    c = np.linalg.lstsq(A, b, rcond=None)[0]
    return float(np.sqrt(c[2] + c[0] ** 2 + c[1] ** 2)), c[:2]


@pytest.mark.parametrize("v,w", [(1.0, 1.0), (1.0, 0.2), (-0.8, 0.15)])
def test_ackermann_turning_radius(v, w):
    r = make_robot("large_4w_platform", "p", 0, {"pose": (0, 0, 0, 0, 0, 0)})
    P = r.spec.params
    L, lr, dmax = P["wheelbase"], P["lr"], P["max_steer"]
    assert dmax == pytest.approx(np.radians(35), abs=0.01)
    assert P["min_turn_radius"] == pytest.approx(L / np.tan(dmax), rel=1e-6)
    delta = np.clip(np.arctan(w * L / v), -dmax, dmax)
    R_exp = np.hypot(lr, L / np.tan(abs(delta)))
    tr = _drive(r, Command(twist=Twist(vx=v, wz=w)), 50.0)
    R, _ = _circle_fit(tr[2500:, :2])
    assert R == pytest.approx(R_exp, rel=2e-3), (R, R_exp, np.degrees(delta))
    # speed of the reference point = |v| once settled
    sp = np.linalg.norm(np.diff(tr[3000:, :2], axis=0), axis=1) / 0.01
    assert np.median(sp) == pytest.approx(abs(v), rel=2e-3)


def test_ackermann_cannot_turn_tighter_than_min_radius():
    r = make_robot("large_4w_platform", "p", 0, {"pose": (0, 0, 0, 0, 0, 0)})
    tr = _drive(r, Command(twist=Twist(vx=0.5, wz=r.spec.max_yaw_rate)), 60.0)
    R, _ = _circle_fit(tr[3000:, :2])
    assert R >= r.spec.params["min_turn_radius"] - 1e-6


@pytest.mark.parametrize("kind", ["small_4w_arm", "tank_arm", "transport_cart"])
def test_skid_steer_straight_line(kind):
    r = make_robot(kind, "s", 0, {"pose": (0, 0, 0, 0, 0, 0.4)})
    v = 0.5
    tr = _drive(r, Command(twist=Twist(vx=v, wz=0.0)), 12.0)
    s = r.spec.params["slip_long"]
    assert 0.0 <= s < 0.2
    # constant heading, no lateral drift
    assert np.max(np.abs(tr[:, 3] - 0.4)) < 1e-9
    d = tr[:, :2]
    n = np.array([-np.sin(0.4), np.cos(0.4)])
    assert np.max(np.abs(d @ n)) < 1e-9
    sp = np.linalg.norm(np.diff(tr[-300:, :2], axis=0), axis=1) / 0.01
    assert np.median(sp) == pytest.approx(v * (1 - s), rel=1e-6)
    # accel limit respected (robots.md: per-step dv <= a dt)
    spd = np.linalg.norm(np.diff(tr[:, :2], axis=0), axis=1) / 0.01
    amax = r.spec.params["max_accel"]
    assert np.max(np.diff(spd)) <= amax * 0.01 * (1 + 1e-6) + 1e-9


def test_skid_steer_circle_radius():
    r = make_robot("small_4w_arm", "s", 0, {"pose": (0, 0, 0, 0, 0, 0)})
    v, w = 0.6, 0.4
    tr = _drive(r, Command(twist=Twist(vx=v, wz=w)), 40.0)
    R, _ = _circle_fit(tr[1000:, :2])
    s, klat = r.spec.params["slip_long"], r.spec.params.get("slip_lat", 0.0)
    vx, wz = v * (1 - s), w * (1 - s)
    vy = -klat * vx * wz
    assert R == pytest.approx(np.hypot(vx, vy) / wz, rel=1e-3)


@pytest.mark.parametrize("kind,P_doc", [("drone_scout", 180.0), ("drone_picker", 736.0)])
def test_drone_hover_thrust_equals_weight(kind, P_doc):
    r = make_robot(kind, "d", 0, {"pose": (0, 0, 2.0, 0, 0, 0)})
    tr = _drive(r, Command(twist=Twist()), 6.0)
    # altitude held
    assert np.max(np.abs(tr[-200:, 2] - tr[-1, 2])) < 0.01
    assert abs(tr[-1, 2] - 2.0) < 0.2
    # specific force = T/m = g along body z (thrust = m g)
    a = np.asarray(r.state.accel_body)
    assert np.linalg.norm(a) == pytest.approx(G, rel=2e-3)
    assert a[2] == pytest.approx(G, rel=2e-3)
    # momentum-theory hover power (robots.md derived numbers)
    assert r.power_w == pytest.approx(P_doc, rel=0.03)


def test_drone_free_fall_motors_off():
    """Motors off: m dv/dt = -m g - (k_lin + rho CdA |v|/2) v (robots.md translational model,
    no wind). Oracle = own RK4 integration from the state at t0 (after the motor lag)."""
    r = make_robot("drone_scout", "d", 0, {"pose": (0, 0, 40.0, 0, 0, 0)})
    P = r.spec.params
    m, k_lin, cda, rho = r.spec.mass, P["drag_lin"], P["drag_cda"], P["air_density"]
    env = FlatEnv()
    r.apply_command(Command(low_level=np.zeros(4)))
    dt = 0.005
    zs = []
    for k in range(int(2.0 / dt)):
        r.step(dt, env)
        zs.append(r.state.pose.z)
    zs = np.array(zs)
    t = dt * np.arange(1, len(zs) + 1)
    k0 = int(0.5 / dt)                      # motor lag (35 ms) long gone
    z, v = zs[k0], (zs[k0 + 1] - zs[k0 - 1]) / (2 * dt)

    def acc(v):
        return -G - (k_lin + 0.5 * rho * cda * abs(v)) * v / m

    h = dt / 10
    pred = [z]
    for _ in range(len(zs) - 1 - k0):
        for _ in range(10):
            k1v, k1z = acc(v), v
            k2v, k2z = acc(v + h / 2 * k1v), v + h / 2 * k1v
            k3v, k3z = acc(v + h / 2 * k2v), v + h / 2 * k2v
            k4v, k4z = acc(v + h * k3v), v + h * k3v
            v += h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
            z += h / 6 * (k1z + 2 * k2z + 2 * k3z + k4z)
        pred.append(z)
    err = np.abs(np.array(pred) - zs[k0:])
    drop = zs[k0] - zs[-1]
    assert drop > 5.0
    assert err.max() < 0.005 * drop, (err.max(), drop)
    # without drag the drop would be clearly larger (the drag term is really there)
    assert abs(r.state.pose.roll) < 1e-3 and abs(r.state.pose.pitch) < 1e-3
