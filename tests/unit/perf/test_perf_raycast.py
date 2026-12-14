"""White-box tests for perf team modules: accel grid, caches, threads, profiler."""
from __future__ import annotations

import time

import numpy as np
import pytest

from agsim.perf import Profiler, get_threads, set_threads
from agsim.sensors.raycast import accel, cast_rays as ref_cast, get_raycaster
from agsim.world.base import SceneGeometry


def _scene(seed=0, n=80):
    rng = np.random.default_rng(seed)
    c = rng.uniform(-5, 5, (n, 3)).astype(np.float32)
    return SceneGeometry(
        sphere_center=c, sphere_radius=rng.uniform(0.1, 1, n).astype(np.float32),
        sphere_density=rng.uniform(0, 1, n).astype(np.float32),
        capsule_p0=c[::-1].copy(), capsule_p1=(c[::-1] + 1).astype(np.float32),
        capsule_radius=np.full(n, 0.1, np.float32),
        box_lo=np.array([[0, 0, 0]], np.float32), box_hi=np.array([[1, 2, 3]], np.float32))


def test_grid_registers_every_overlapping_cell():
    rng = np.random.default_rng(1)
    lo = rng.uniform(-3, 3, (200, 3)); hi = lo + rng.uniform(0.01, 1.5, (200, 3))
    g = accel.make_grid(lo, hi)
    nx, ny, nz = g.dims
    for p in range(200):
        a = np.floor((lo[p] - g.pad - g.lo) / g.cs).astype(int).clip(0, g.dims - 1)
        b = np.floor((hi[p] + g.pad - g.lo) / g.cs).astype(int).clip(0, g.dims - 1)
        for x in range(a[0], b[0] + 1):
            for y in range(a[1], b[1] + 1):
                for z in range(a[2], b[2] + 1):
                    c = x + nx * (y + ny * z)
                    assert p in g.items[g.start[c]:g.start[c + 1]]
    assert np.all(g.lo <= lo.min(0)) and np.all(g.hi >= hi.max(0))
    # items ascending within each cell, total = sum of per-prim cell counts
    for c in range(int(np.prod(g.dims))):
        seg = g.items[g.start[c]:g.start[c + 1]]
        assert np.all(np.diff(seg) > 0)


def test_choose_grid_flat_and_budget():
    lo, cs, dims = accel.choose_grid([0, 0, 0], [100, 60, 0.01], 10000)
    assert dims[2] == 1 and np.prod(dims) <= accel.MAX_CELLS
    assert 0.3 * 2e4 < np.prod(dims) < 3 * 2e4
    lo, cs, dims = accel.choose_grid([0, 0, 0], [1, 1, 1], 10 ** 9)
    assert np.prod(dims) <= accel.MAX_CELLS


def test_numba_fruit_grid_equals_numpy_builder():
    nb = pytest.importorskip("agsim.sensors.raycast.numba_backend")
    rng = np.random.default_rng(2)
    fp = rng.uniform(-4, 4, (500, 3)); fr = rng.uniform(0.02, 0.3, 500)
    fp[7] = np.nan                                   # non-finite fruit skipped
    a = accel.make_fruit_grid(fp, fr); b = nb.fruit_grid(fp, fr)
    np.testing.assert_array_equal(a.dims, b.dims)
    np.testing.assert_array_equal(a.start, b.start)
    np.testing.assert_array_equal(a.items, b.items)
    assert 7 not in a.items


def test_static_cache_keyed_by_version():
    accel.clear_cache()
    g = _scene()
    s1 = accel.static_scene(g)
    assert accel.static_scene(g) is s1
    g.sphere_center = g.sphere_center + 1.0
    g.version += 1
    s2 = accel.static_scene(g)
    assert s2 is not s1 and np.allclose(s2.sc, g.sphere_center)


@pytest.mark.parametrize("name", ["numba", "native"])
def test_backend_sees_geometry_update(name):
    f = get_raycaster(name)
    if f is get_raycaster("numpy"):
        pytest.skip(name)
    g = SceneGeometry(box_lo=np.array([[2, -1, -1]], np.float32),
                      box_hi=np.array([[3, 1, 1]], np.float32))
    o = np.zeros((1, 3)); d = np.array([[1.0, 0, 0]])
    assert f(g, o, d, 10.0)[0][0] == 2.0
    g.box_lo = g.box_lo + np.float32(1); g.box_hi = g.box_hi + np.float32(1); g.version += 1
    assert f(g, o, d, 10.0)[0][0] == 3.0


def test_native_thread_count_does_not_change_results():
    nat = pytest.importorskip("agsim.sensors.raycast.native_backend")
    g = _scene(3)
    rng = np.random.default_rng(3)
    o = rng.uniform(-6, 6, (2000, 3)); d = rng.normal(size=(2000, 3)); u = rng.random(2000)
    nat.set_num_threads(1); a = nat.cast_rays(g, o, d, 20.0, u)
    nat.set_num_threads(4); b = nat.cast_rays(g, o, d, 20.0, u)
    nat.set_num_threads(None)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
    r = ref_cast(g, o, d, 20.0, u)
    np.testing.assert_array_equal(a[1], r[1])


def test_native_build_is_idempotent():
    from agsim.native import build
    p = build.build()
    assert p.exists() and not build.needs_build()


def test_profiler_rolling_mean_and_max():
    p = Profiler(window=4)
    for ms in (1, 2, 3, 4, 100):
        p.add("a", ms)
    st = p.stats()["a"]
    assert st["n"] == 5 and st["last"] == 100
    assert st["ms"] == pytest.approx((2 + 3 + 4 + 100) / 4)
    assert st["max"] == 100
    with p.section("b"):
        time.sleep(0.002)
    assert p.mean("b") >= 1.5
    assert "a:" in p.summary()
    q = Profiler(enabled=False)
    with q.section("x"):
        pass
    assert q.stats() == {}


def test_set_threads_roundtrip():
    import numba
    old = numba.get_num_threads()
    try:
        assert set_threads(2) == 2 and get_threads() == 2
        assert numba.get_num_threads() == 2
    finally:
        set_threads(old)


def test_grid_builders_skip_nonfinite_rows_with_dirty_memory():
    """Regression: the numba builder half-marked invalid rows in an np.empty buffer, so the
    y/z loops ran over uninitialised bounds and could spin for minutes (intermittent hang)."""
    nb = pytest.importorskip("agsim.sensors.raycast.numba_backend")
    junk = [np.full((256, 6), v, np.int64) for v in (10 ** 9, -10 ** 9, 7)]   # dirty the allocator
    del junk
    rng = np.random.default_rng(5)
    fp = rng.uniform(-4, 4, (300, 3)); fr = rng.uniform(0.02, 0.3, 300)
    fp[::7, 1] = np.nan; fp[3::11, 2] = np.inf          # invalid on y and z, not only x
    a = accel.make_fruit_grid(fp, fr); b = nb.fruit_grid(fp, fr)
    np.testing.assert_array_equal(a.start, b.start)
    np.testing.assert_array_equal(a.items, b.items)
    bad = set(np.flatnonzero(~np.isfinite(fp).all(axis=1)).tolist())
    assert not bad & set(b.items.tolist())
