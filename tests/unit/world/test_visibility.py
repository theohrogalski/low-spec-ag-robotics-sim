"""Visibility: architecture ordering, monotonicity in foliage density,
culling == brute-force oracle, fruits_near == brute force."""
import numpy as np
import pytest

from agsim.sensors.raycast import HIT_NONE, cast_rays
from agsim.world.orchard.visibility import Visibility

from .conftest import make_env


def side_views(env, row=1):
    f = env.fruits
    one, two = [], []
    for tr in env.trees():
        if tr["row"] != row or tr["index_in_row"] in (0, 5):
            continue
        ids = np.nonzero(f.tree_id == tr["id"])[0]
        x, y, _ = tr["pos"]
        v = [env.fruit_visibility(np.array([x, y + s * 1.8, 1.7]), ids, 8) for s in (1, -1)]
        one.append(v[0]); two.append(np.maximum(*v))
    return np.concatenate(one), np.concatenate(two)


def test_architecture_visibility_ordering():
    res = {}
    for arch in ("standard", "v_trellis", "fruiting_wall"):
        env = make_env(seed=1, rows=3, trees_per_row=6, architecture=arch)
        one, two = side_views(env)
        res[arch] = (one.mean(), (one == 0).mean(), (one < 0.5).mean(), two.mean(), (two == 0).mean())
    print("\nVIS arch: mean1, hidden1, <0.5_1, mean2, hidden2")
    for k, v in res.items():
        print(f"  {k:14s} " + " ".join(f"{x:.2f}" for x in v))
    s, v, w = res["standard"], res["v_trellis"], res["fruiting_wall"]
    assert s[0] < v[0] < w[0]                       # mean single-side visibility
    assert s[3] < v[3] < w[3]                       # two-sided
    assert 0.2 <= s[1] <= 0.6                       # 20-40%+ fully hidden from one side
    assert w[4] < 0.03 and w[3] > 0.85              # wall: ~everything visible from both sides


def test_occlusion_monotone_in_foliage_density():
    means = []
    prev = None
    for fd in (0.0, 0.25, 0.5, 0.75, 1.0):
        env = make_env(seed=2, rows=3, trees_per_row=6, foliage_density=fd)
        one, _ = side_views(env)
        if prev is not None:
            assert np.all(one <= prev + 1e-12)      # exact per-fruit monotonicity (common uniforms)
        prev = one
        means.append(one.mean())
    print("\nVIS standard mean single-side vs foliage_density 0..1:", np.round(means, 3))
    assert all(a > b for a, b in zip(means, means[1:]))


def _oracle_vis(env, eye, ids, n):
    """Brute force: full geometry, all fruit as occluders, same rays & uniforms."""
    from agsim.world.orchard.visibility import GOLDEN_ANGLE, R2A, R2B
    f = env.fruits
    out = []
    for i in ids:
        c = f.pos[i]; r = f.radius[i]
        d = (c - eye) / np.linalg.norm(c - eye)
        tmp = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])
        e1 = np.cross(d, tmp); e1 /= np.linalg.norm(e1); e2 = np.cross(d, e1)
        k = np.arange(n)
        th = (i * 0.6180339887498949 % 1.0) * 2 * np.pi + k * GOLDEN_ANGLE
        rho = 0.9 * r * np.sqrt((k + 0.5) / n)
        P = c + rho[:, None] * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)
        D = P - eye; D /= np.linalg.norm(D, axis=1, keepdims=True)
        b = D @ (eye - c); cc = (eye - c) @ (eye - c) - r * r
        tmax = np.maximum(-b - np.sqrt(np.maximum(b * b - cc, 0)) - 1e-4, 0)
        u = np.mod(0.5 + i * R2A + k * R2B, 1.0)
        _, kind, _ = cast_rays(env.geometry, np.tile(eye, (n, 1)), D, tmax, u=u,
                               fruit_pos=f.pos, fruit_radius=f.radius, ground_z=-1e3)
        out.append(np.mean(kind == HIT_NONE))
    return np.array(out)


def test_culled_equals_brute_force_oracle_opaque_occluders():
    """With foliage off, occlusion is deterministic (branches, trellis, fruit):
    culled result must equal the full-scene brute force exactly."""
    env = make_env(seed=4, rows=3, trees_per_row=6, architecture="mixed", foliage_density=0.0)
    ids = np.random.default_rng(0).choice(env.fruits.n, 80, replace=False)
    eye = np.array([3.0, 5.4, 2.0])
    np.testing.assert_array_equal(env.fruit_visibility(eye, ids, 6), _oracle_vis(env, eye, ids, 6))


def test_culled_matches_brute_force_statistically_with_foliage():
    """The oracle's foliage uniform u_ij depends on the sphere index j, so a
    culled sub-scene gives a different (equally valid) realisation; the mean
    visibility must agree within sampling error."""
    env = make_env(seed=4, rows=3, trees_per_row=6, architecture="mixed", foliage_density=0.8)
    ids = np.random.default_rng(1).choice(env.fruits.n, 150, replace=False)
    eye = np.array([3.0, 5.4, 2.0])
    a = env.fruit_visibility(eye, ids, 8); b = _oracle_vis(env, eye, ids, 8)
    print(f"\nVIS culled mean {a.mean():.3f} vs brute {b.mean():.3f}")
    assert abs(a.mean() - b.mean()) < 0.05


def test_eye_inside_fruit_and_empty():
    env = make_env()
    assert env.fruit_visibility(np.zeros(3), np.array([], int)).shape == (0,)
    assert env.fruit_visibility(env.fruits.pos[0], np.array([0]))[0] == 1.0


def test_fruits_near_matches_brute_force():
    env = make_env(wind={"mean_speed": 3.0, "gust_std": 2.0})
    for _ in range(50):
        env.step(0.01)
    f = env.fruits
    rng = np.random.default_rng(1)
    for _ in range(30):
        p = f.pos[rng.integers(f.n)] + rng.normal(0, 0.2, 3)
        r = rng.uniform(0.05, 0.8)
        brute = np.nonzero((np.sum((f.pos - p) ** 2, 1) < r * r) & (f.state == 0))[0]
        np.testing.assert_array_equal(env.fruits_near(p, r), brute)


def test_accelerated_backend_statistically_consistent():
    from agsim.sensors.raycast import get_raycaster
    if get_raycaster("numba") is get_raycaster("numpy"):
        pytest.skip("numba ray caster not available")
    a = make_env(seed=5, rows=3, trees_per_row=6, raycaster="numpy")
    b = make_env(seed=5, rows=3, trees_per_row=6, raycaster="numba")
    va, _ = side_views(a); vb, _ = side_views(b)
    print(f"\nVIS numpy {va.mean():.3f} vs numba {vb.mean():.3f}")
    assert abs(va.mean() - vb.mean()) < 0.05
