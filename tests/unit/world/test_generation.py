"""Generation: determinism, structure, invariants, wind/terrain statistics."""
import numpy as np
import pytest

from agsim.core.registry import build
from agsim.core.rng import RNGHub
from agsim.world.orchard import CROPS, OrchardEnv

from .conftest import make_env


def _arrays(e):
    f = e.fruits
    g = e.geometry
    return [f.pos, f.radius, f.mass, f.detach_force, f.ripeness, f.cluster_id,
            g.capsule_p0, g.capsule_radius, g.sphere_center, g.sphere_density]


@pytest.mark.parametrize("arch", ["standard", "v_trellis", "fruiting_wall", "mixed"])
def test_determinism_under_seed(arch):
    a = make_env(seed=11, architecture=arch)
    b = make_env(seed=11, architecture=arch)
    for x, y in zip(_arrays(a), _arrays(b)):
        np.testing.assert_array_equal(x, y)
    c = make_env(seed=12, architecture=arch)
    assert c.fruits.n != a.fruits.n or not np.array_equal(c.fruits.pos, a.fruits.pos)
    # reset(seed) regenerates identically
    a.reset(12)
    np.testing.assert_array_equal(a.fruits.pos, c.fruits.pos)


def test_registry_and_full_cfg():
    from agsim.core.config import load_config
    cfg = load_config("configs/scenarios/orchard_default.yaml",
                      overrides=["environment.rows=2", "environment.trees_per_row=3"])
    e1 = build("environment", cfg["environment"], rng_hub=RNGHub(42))
    e2 = OrchardEnv(cfg, RNGHub(42))   # full scenario dict accepted too
    np.testing.assert_array_equal(e1.fruits.pos, e2.fruits.pos)
    assert e2.raycaster_name == cfg["compute"]["raycaster"]
    assert len(e1.trees()) == 6 and len(e1.lanes()) == 3


def test_foliage_density_changes_only_density():
    a = make_env(foliage_density=0.2)
    b = make_env(foliage_density=0.9)
    np.testing.assert_array_equal(a.fruits.pos, b.fruits.pos)
    np.testing.assert_array_equal(a.geometry.sphere_center, b.geometry.sphere_center)
    assert np.all(b.geometry.sphere_density > a.geometry.sphere_density)
    z = make_env(foliage_density=0.0)
    assert np.all(z.geometry.sphere_density == 0)


@pytest.mark.parametrize("arch", ["standard", "v_trellis", "fruiting_wall"])
def test_fruit_invariants(arch):
    e = make_env(architecture=arch, fruits_per_tree=[40, 80])
    f = e.fruits
    counts = np.bincount(f.tree_id, minlength=len(e.trees()))
    assert counts.max() <= 80 and counts.min() >= 20
    # hang straight below anchor at distance stem+radius
    d = f.anchor - f.pos
    np.testing.assert_allclose(np.linalg.norm(d, axis=1), f.stem_len + f.radius, rtol=1e-9)
    np.testing.assert_allclose(d[:, :2], 0, atol=1e-12)
    # no interpenetrating fruit (generator rejects overlaps)
    for t in range(len(e.trees())):
        ids = np.nonzero(f.tree_id == t)[0]
        P = f.pos[ids]; R = f.radius[ids]
        D = np.linalg.norm(P[:, None] - P[None], axis=2) + np.eye(ids.size) * 9
        assert np.all(D >= 0.97 * (R[:, None] + R[None]))
    assert np.all(f.pos[:, 2] - f.radius > e.terrain_height(f.pos[:, 0], f.pos[:, 1]) + 0.2)
    # clusters have 2..5 members, all on the same branch site
    cid, cnt = np.unique(f.cluster_id[f.cluster_id >= 0], return_counts=True)
    assert cnt.min() >= 2 and cnt.max() <= 5
    for c in cid[:20]:
        assert np.unique(f.branch_id[f.cluster_id == c]).size == 1
    assert e.harvest_summary()["on_tree"] == f.n


@pytest.mark.parametrize("crop", sorted(CROPS))
def test_crop_presets_magnitudes(crop):
    e = make_env(crop=crop, trees_per_row=3)
    f = e.fruits
    p = CROPS[crop]
    assert abs(np.mean(2 * f.radius) - p["diam_mean"]) < 0.004
    assert 0.08 < np.median(f.mass) < 0.35
    assert 0 <= f.ripeness.min() and f.ripeness.max() <= 1
    # riper fruit separates more easily (negative correlation)
    assert np.corrcoef(f.ripeness, f.detach_force)[0, 1] < 0
    if crop == "apple":
        assert 13 < np.median(f.detach_force) < 30


def test_infrastructure():
    e = make_env(rows=3, trees_per_row=5, bins_per_headland=2)
    xmin, xmax, ymin, ymax = e.bounds()
    assert len(e.bins()) == 4 and len(e.charging_stations()) == 2
    for b in e.bins():
        assert xmin < b["pos"][0] < xmax and b["capacity"] > 1000 and b["count"] == 0
        x = b["pos"][0]
        assert x < 0 or x > 4 * 1.2          # in a headland, not in the rows
    assert e.geometry.box_lo.shape == (4, 3)
    lanes = e.lanes()
    assert [l["id"] for l in lanes] == [0, 1, 2, 3]
    assert lanes[1]["trees_left"] == [5, 6, 7, 8, 9] and lanes[1]["trees_right"] == [0, 1, 2, 3, 4]
    for l in lanes:
        assert l["width"] >= 0.8
    rig = e.geometry.capsule_rigid
    assert rig.any() and (~rig).any()
    assert np.all(e.geometry.capsule_radius[~rig] < 0.0075)


def test_terrain_rms_and_wind_stats():
    e = make_env(terrain={"roughness": 0.03}, wind={"mean_speed": 2.0, "gust_std": 1.0,
                                                   "direction_deg": 0.0})
    xs = np.random.default_rng(0).uniform(-50, 50, (20000, 2))
    h = e.terrain_height(xs[:, 0], xs[:, 1])
    assert abs(np.sqrt(np.mean(h ** 2)) - 0.03) < 0.006
    # wind: time statistics at one point vs configured mean / gust std (oracle: config)
    ts = np.arange(0, 3000, 0.5)
    W = np.array([e.wind_at(np.array([3.0, 2.0, 2.0]), t) for t in ts])
    assert abs(W[:, 0].mean() - 2.0) < 0.15 and abs(W[:, 1].mean()) < 0.15
    assert abs(W[:, 0].std() - 1.0) < 0.2 and abs(W[:, 1].std() - 1.0) < 0.2
    assert abs(W[:, 2].std() - 0.3) < 0.1
    # spatial coherence: nearby points correlate more than distant ones
    W2 = np.array([e.wind_at(np.array([4.0, 2.0, 2.0]), t) for t in ts])
    W3 = np.array([e.wind_at(np.array([40.0, 30.0, 2.0]), t) for t in ts])
    c_near = np.corrcoef(W[:, 1], W2[:, 1])[0, 1]
    c_far = np.corrcoef(W[:, 1], W3[:, 1])[0, 1]
    assert c_near > 0.8 and c_near > c_far + 0.3
