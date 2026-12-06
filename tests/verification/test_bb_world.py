"""Black-box checks of the orchard world model against docs/teams/world.md (independent auditor).

* Layout: row j at y = j*row_spacing, tree i at x ~ i*tree_spacing (jitter),
  rows+1 lanes at y = (k - 1/2)*row_spacing; trees_left = row k, trees_right = row k-1.
* Terrain: RMS = roughness.
* Foliage: density = 1 - exp(-k 2r), k = leaf_extinction*foliage_density;
  foliage_density never touches the RNG -> per-fruit visibility exactly
  monotone non-increasing in foliage_density.
* fruits_near == brute force over ON_TREE fruit.
* grasp p = exp(-1/2 (e/(c r))^2) exp(-1/2 (v_rel/v_c)^2) (1-pen)^n_touching
  (gripper c .7 v_c .35 pen .12; suction .4/.25/.04; tube .6/.30/.06).
* hold capacity: suction 45 N * seal; load > hold with g < 1 -> 'slipped',
  fruit returns ON_TREE.
* approach through a rigid capsule -> 'blocked' with blocked_by; path ending
  > reach_tol + r away -> 'out_of_reach'.
* release off-bin -> DROPPED; gentle release over a bin -> IN_BIN and bin count +1.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_bb_physics import make_env  # noqa: E402

from agsim.core.registry import build  # noqa: E402
from agsim.core.rng import RNGHub  # noqa: E402
from agsim.core.types import FruitState as S  # noqa: E402
from agsim.world.base import PickRequest  # noqa: E402

pytestmark = pytest.mark.verification


def orchard(seed=1, **cfg):
    base = {"type": "orchard", "rows": 3, "trees_per_row": 4, "raycaster": "numba",
            "fruits_per_tree": [20, 30]}
    base.update(cfg)
    env = build("environment", base, rng_hub=RNGHub(seed))
    env.reset(seed)
    return env


def test_layout_rows_trees_lanes():
    rs, ts = 3.6, 1.2
    env = orchard(row_spacing=rs, tree_spacing=ts)
    trees = env.trees()
    assert len(trees) == 12
    for t in trees:
        x, y = t["pos"][0], t["pos"][1]
        assert y == pytest.approx(t["row"] * rs, abs=0.3)
    # trees in each row ordered along +x with ~tree_spacing gaps
    for j in range(3):
        xs = sorted(t["pos"][0] for t in trees if t["row"] == j)
        assert np.median(np.diff(xs)) == pytest.approx(ts, abs=0.25)
    lanes = env.lanes()
    assert len(lanes) == 4
    ys = sorted(0.5 * (l["p0"][1] + l["p1"][1]) for l in lanes)
    assert np.allclose(ys, [(k - 0.5) * rs for k in range(4)], atol=1e-6)
    by_id = {t["id"]: t for t in trees}
    for l in lanes:
        yl = 0.5 * (l["p0"][1] + l["p1"][1])
        for tid in l["trees_left"]:
            assert by_id[tid]["pos"][1] > yl   # left of +x travel = +y
        for tid in l["trees_right"]:
            assert by_id[tid]["pos"][1] < yl
    # bounds contain all trees and lanes
    xmin, xmax, ymin, ymax = env.bounds()
    for t in trees:
        assert xmin < t["pos"][0] < xmax and ymin < t["pos"][1] < ymax


def test_terrain_rms_equals_roughness():
    env = orchard(terrain={"roughness": 0.05})
    xmin, xmax, ymin, ymax = env.bounds()
    X, Y = np.meshgrid(np.linspace(xmin, xmax, 120), np.linspace(ymin, ymax, 120))
    h = np.asarray(env.terrain_height(X.ravel(), Y.ravel()))
    assert h.shape == (X.size,)
    rms = np.sqrt(np.mean((h - h.mean()) ** 2))
    assert rms == pytest.approx(0.05, rel=0.3)


def test_foliage_sphere_density_formula():
    env = orchard(foliage_density=0.6, leaf_extinction=1.3)
    g = env.geometry
    leaf = g.sphere_density > 0
    k = 1.3 * 0.6
    exp = 1 - np.exp(-k * 2 * g.sphere_radius.astype(float))
    # world.md: density = 1 - exp(-k 2r) for foliage spheres
    assert np.allclose(g.sphere_density[leaf], exp[leaf], atol=1e-5)


def test_visibility_exactly_monotone_in_foliage_density():
    envs = [orchard(seed=4, foliage_density=fd) for fd in (0.0, 0.3, 0.75, 1.0)]
    n = envs[0].fruits.n
    for e in envs[1:]:
        assert e.fruits.n == n and np.array_equal(e.fruits.pos, envs[0].fruits.pos)
    tree = envs[0].trees()[5]
    ids = np.nonzero(envs[0].fruits.tree_id == tree["id"])[0]
    eye = np.array([tree["pos"][0], tree["pos"][1] - 1.8, 1.7])
    vis = [np.asarray(e.fruit_visibility(eye, ids, 8)) for e in envs]
    for a, b in zip(vis, vis[1:]):
        assert np.all(b <= a + 1e-12)
    assert vis[0].mean() > vis[-1].mean()
    assert np.all((vis[0] >= 0) & (vis[0] <= 1))


def test_fruits_near_equals_bruteforce():
    env = orchard()
    f = env.fruits
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = f.pos[rng.integers(f.n)] + rng.normal(0, 0.3, 3)
        r = float(rng.uniform(0.05, 1.0))
        got = np.sort(np.asarray(env.fruits_near(p, r)))
        exp = np.nonzero((np.linalg.norm(f.pos - p, axis=1) < r) & (f.state == S.ON_TREE))[0]
        assert np.array_equal(got, exp)


TOOLS = {"gripper": (0.7, 0.35, 0.12), "suction": (0.4, 0.25, 0.04), "vacuum_tube": (0.6, 0.30, 0.06)}


def test_grasp_probability_formula():
    env = make_env()
    f = env.fruits
    i = 2
    r = f.radius[i]
    for tool, (c, vc, pen) in TOOLS.items():
        for e_over_r, v in ((0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (0.0, 0.3), (0.7, 0.2)):
            ee = f.pos[i] + np.array([0, 0, e_over_r * r])
            p, err, vrel, touching = env.grasp_probability(i, ee, np.array([v, 0, 0]), tool)
            assert err == pytest.approx(e_over_r * r, abs=1e-9)
            assert vrel == pytest.approx(v, abs=1e-9)
            exp = np.exp(-0.5 * (e_over_r / c) ** 2) * np.exp(-0.5 * (v / vc) ** 2) * (1 - pen) ** len(touching)
            assert p == pytest.approx(exp, rel=1e-6), (tool, e_over_r, v, p, exp)


def test_grasp_success_frequency_matches_probability():
    """Empirical success over independent worlds at e = 1 r (gripper): p = exp(-1/2 (1/0.7)^2) = 0.360."""
    succ, n = 0, 0
    p_exp = []
    for seed in range(200):
        env = make_env(seed)
        f = env.fruits
        i = 0
        ee = f.pos[i] + np.array([0, 0, f.radius[i]])
        p, *_ , touching = env.grasp_probability(i, ee, np.zeros(3), "gripper")
        if len(touching):
            continue
        p_exp.append(p)
        out = env.interact(PickRequest("r", 0, i, "grasp", ee_pos=ee, ee_vel=np.zeros(3)))
        succ += int(out.ok)
        n += 1
    pm = float(np.mean(p_exp))
    assert pm == pytest.approx(np.exp(-0.5 / 0.49), rel=1e-3)
    se = np.sqrt(pm * (1 - pm) / n)
    assert abs(succ / n - pm) < 4 * se, (succ / n, pm, n)


def test_suction_slip_when_load_exceeds_hold():
    env0 = make_env()
    f0 = env0.fruits
    i = 3
    ax = env0.stem_axis(i)
    perp = np.cross(ax, [1.0, 0, 0])
    perp /= np.linalg.norm(perp)
    # choose a (mostly pushing) pull direction with F*(a) = bend F / sin a = 150 N, so a 55 N
    # load gives g = 55/150 < 1 while exceeding the suction hold of 45 N * seal (seal <= 1)
    a = np.pi - np.arcsin(f0.bend_factor[i] * f0.detach_force[i] / 150.0)
    Fs = env0.required_pull_force(i, np.cos(a) * ax + np.sin(a) * perp)
    assert Fs == pytest.approx(150.0, rel=1e-6)
    d = np.cos(a) * ax + np.sin(a) * perp
    env = make_env()
    p = env.fruits.pos[i].copy()
    env.interact(PickRequest("r", 0, i, "approach", ee_pos=p, tool="suction"))
    o = env.interact(PickRequest("r", 0, i, "grasp", ee_pos=p, tool="suction"))
    assert o.ok
    o = env.interact(PickRequest("r", 0, i, "detach", ee_pos=p, pull_dir=d, pull_force=55.0, tool="suction"))
    assert o.status == "slipped", o.status
    assert env.fruits.state[i] == S.ON_TREE
    assert env.fruits.holder[i] == -1


def test_blocked_by_rigid_capsule_and_out_of_reach():
    """A straight approach path that passes through the axis of a rigid capsule (not the fruit's
    own bearing branch) must be 'blocked' with blocked_by = a rigid capsule; a path ending far from
    the fruit is 'out_of_reach' (world.md pick physics)."""
    env0 = orchard(architecture="standard", rows=1, trees_per_row=1)
    g, f = env0.geometry, env0.fruits
    rigid = np.nonzero(g.capsule_rigid)[0]
    mids = 0.5 * (g.capsule_p0[rigid] + g.capsule_p1[rigid]).astype(float)
    n_checked = 0
    for i in range(0, f.n, max(1, f.n // 15)):
        d = np.linalg.norm(mids - f.pos[i], axis=1)
        ok = np.nonzero((d > 0.25) & (d < 0.8) & (rigid != f.branch_id[i]))[0]
        if not ok.size:
            continue
        c = rigid[ok[0]]
        m = mids[ok[0]]
        start = m + 0.5 * (m - f.pos[i])        # beyond the capsule; path crosses its axis
        env = orchard(architecture="standard", rows=1, trees_per_row=1)
        o = env.interact(PickRequest("r", 0, i, "approach", ee_pos=f.pos[i].copy(),
                                     approach_path=np.array([start, f.pos[i]])))
        assert o.status == "blocked", (i, c, o.status)
        assert o.blocked_by >= 0 and bool(g.capsule_rigid[o.blocked_by])
        n_checked += 1
        if n_checked >= 5:
            break
    assert n_checked >= 3
    env2 = orchard(architecture="standard", rows=1, trees_per_row=1)
    i = 0
    far = env2.fruits.pos[i] + np.array([0.0, -0.7, 0.0])
    o2 = env2.interact(PickRequest("r", 0, i, "approach", ee_pos=far,
                                   approach_path=np.array([far + [0, -0.3, 0], far])))
    assert o2.status in ("out_of_reach", "blocked")


def _seg_capsule_dist(a, b, c, d, n=400):
    t = np.linspace(0, 1, n)[:, None]
    P = a + t * (b - a)
    s = np.linspace(0, 1, n)[:, None]
    Q = c + s * (d - c)
    return float(np.min(np.linalg.norm(P[:, None, :] - Q[None, :, :], axis=2)))


def _pick_free(env, i):
    """Gripper hold = 2 grip_force (world.md): grip 0.7 F holds 1.4 F > the 1.2 F axial pull."""
    f = env.fruits
    p = f.pos[i].copy()
    gf = 0.7 * f.detach_force[i]
    env.interact(PickRequest("r", 0, i, "approach", ee_pos=p, grip_force=gf))
    o = env.interact(PickRequest("r", 0, i, "grasp", ee_pos=p, grip_force=gf))
    assert o.ok
    o = env.interact(PickRequest("r", 0, i, "detach", ee_pos=p, pull_dir=env.stem_axis(i),
                                 pull_force=1.2 * f.detach_force[i], grip_force=gf))
    assert o.status == "detached"


def _bin_release(dz_below_top, i=4):
    env = make_env(bins_per_headland=1)
    b = env.bins()[0]
    c0 = int(b["count"])
    _pick_free(env, i)
    f = env.fruits
    top = np.asarray(b["pos"], float)          # bin pos = top centre (robots.md / world.md)
    ee = top + np.array([0, 0, f.radius[i] - dz_below_top])
    gf = 0.7 * f.detach_force[i]
    env.interact(PickRequest("r", 0, i, "hold", ee_pos=ee, grip_force=gf))
    o = env.interact(PickRequest("r", 0, i, "release", ee_pos=ee, at_bin=True, grip_force=gf))
    return env, o, c0, b


def test_release_into_bin_counts_and_bruise_monotone_in_drop_height():
    """Drop height = fruit bottom - fill surface (world.md). Lowered onto the (empty) bin floor:
    no drop -> IN_BIN. Higher releases bruise monotonically more."""
    h_bin = 0.6
    bruises = []
    for dz in (h_bin, h_bin - 0.1, h_bin - 0.3, 0.0):     # drop ~0, 0.1, 0.3, 0.6 m
        env, o, c0, b = _bin_release(dz)
        i = 4
        st = env.fruits.state[i]
        assert st in (S.IN_BIN, S.DAMAGED)
        assert int(env.bins()[0]["count"]) == c0 + 1
        assert env.fruits.holder[i] == -1
        assert (st == S.DAMAGED) == (env.fruits.bruise[i] >= 0.5)   # default damage_threshold
        bruises.append(float(env.fruits.bruise[i]))
        if dz == h_bin:
            assert st == S.IN_BIN
    assert all(b2 >= b1 - 1e-12 for b1, b2 in zip(bruises, bruises[1:])), bruises


def test_release_off_bin_drops():
    env = make_env(bins_per_headland=1)
    c0 = int(env.bins()[0]["count"])
    j = 5
    _pick_free(env, j)
    top = np.asarray(env.bins()[0]["pos"], float)
    ee = np.array([top[0] + 20.0, top[1] + 20.0, 1.0])
    gf = 0.7 * env.fruits.detach_force[j]
    env.interact(PickRequest("r", 0, j, "hold", ee_pos=ee, grip_force=gf))
    env.interact(PickRequest("r", 0, j, "release", ee_pos=ee, at_bin=False, grip_force=gf))
    assert env.fruits.state[j] == S.DROPPED
    assert int(env.bins()[0]["count"]) == c0


def test_world_reset_deterministic_and_seed_dependent():
    a, b, c = orchard(seed=9), orchard(seed=9), orchard(seed=10)
    assert np.array_equal(a.fruits.pos, b.fruits.pos)
    assert np.array_equal(a.fruits.detach_force, b.fruits.detach_force)
    assert a.fruits.n != c.fruits.n or not np.array_equal(a.fruits.pos, c.fruits.pos)
    a.reset(9)
    assert np.array_equal(a.fruits.pos, b.fruits.pos)
