"""Oracle verification: every fast ray-cast backend vs the numpy reference.

Randomised scenes (spheres incl. density 0/1, capsules incl. degenerate
p0==p1, boxes, fruit, deliberate duplicates for index tie-breaks) and
adversarial rays: random inside/outside, starting inside spheres / capsules /
boxes / fruit, grazing (tangent) rays, axis-aligned, tiny (|d_k| < 1e-12)
and zero direction components, zero vectors, per-ray / scalar / inf
max_range, u given / None, random ground height.

Pass criterion per backend: kinds and indices identical to the oracle, finite
distances within 1e-6 relative (observed ~1e-13), inf pattern identical.
Non-grazing rays: ZERO mismatches allowed. On deliberately exactly-tangent
(grazing) rays a mismatch is accepted only as a documented *tie*: the
oracle's own answer flips to the backend's answer when the ray origin is
perturbed by ~1e-8 m (hit/miss decided by the sign of a discriminant that is
~1e-16, i.e. float64 ulp level -- summation order differs from np.einsum).
Ties must be < 15 % of grazing rays (exact tangency is a ulp-level coin flip); unexplained mismatches must be 0.

Run with ``-s`` to print mismatch statistics per backend.
"""
from __future__ import annotations

import numpy as np
import pytest

from agsim.sensors.raycast import cast_rays as ref_cast, get_raycaster
from agsim.world.base import SceneGeometry

BACKENDS = ["numba", "native", "torch"]
N_SEEDS = 24
RTOL = 1e-6


def random_scene(rng, n_s=None, n_c=None, n_b=None, n_f=None, ext=6.0):
    n_s = int(rng.integers(0, 60)) if n_s is None else n_s
    n_c = int(rng.integers(0, 60)) if n_c is None else n_c
    n_b = int(rng.integers(0, 6)) if n_b is None else n_b
    n_f = int(rng.integers(0, 120)) if n_f is None else n_f
    lo, hi = np.array([-ext, -ext, 0.0]), np.array([ext, ext, 4.0])
    sc = rng.uniform(lo, hi, (n_s, 3))
    sr = rng.uniform(0.1, 1.2, n_s)
    sd = rng.uniform(0, 1, n_s)
    if n_s:
        sd[rng.random(n_s) < 0.15] = 0.0
        sd[rng.random(n_s) < 0.15] = 1.0
    cp0 = rng.uniform(lo, hi, (n_c, 3))
    cp1 = cp0 + rng.normal(0, 1.0, (n_c, 3))
    if n_c:
        deg = rng.random(n_c) < 0.1
        cp1[deg] = cp0[deg]                       # degenerate capsule = sphere
    cr = rng.uniform(0.02, 0.3, n_c)
    blo = rng.uniform(lo, hi - 1, (n_b, 3))
    bhi = blo + rng.uniform(0.05, 2.0, (n_b, 3))
    fp = rng.uniform(lo, hi, (n_f, 3))
    fr = rng.uniform(0.03, 0.12, n_f)
    # duplicates -> exact index ties
    if n_f > 4:
        fp[1] = fp[0]; fr[1] = fr[0]
    if n_c > 4:
        cp0[3] = cp0[2]; cp1[3] = cp1[2]; cr[3] = cr[2]
    if n_b > 2:
        blo[2] = blo[1]; bhi[2] = bhi[1]
    g = SceneGeometry(
        sphere_center=sc.astype(np.float32), sphere_radius=sr.astype(np.float32),
        sphere_density=sd.astype(np.float32), sphere_owner=np.zeros(n_s, np.int32),
        capsule_p0=cp0.astype(np.float32), capsule_p1=cp1.astype(np.float32),
        capsule_radius=cr.astype(np.float32), capsule_rigid=np.ones(n_c, bool),
        capsule_owner=np.zeros(n_c, np.int32),
        box_lo=blo.astype(np.float32), box_hi=bhi.astype(np.float32))
    return g, fp, fr


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def adversarial_rays(rng, g, fp, fr, n=300, ext=6.0):
    """Return origins, dirs (R,3), grazing mask (R,) for the adversarial categories."""
    O, D, GZ = [], [], []
    lo, hi = np.array([-ext - 3, -ext - 3, -0.5]), np.array([ext + 3, ext + 3, 6.0])
    k = n // 10
    # 1. random
    O.append(rng.uniform(lo, hi, (3 * k, 3))); D.append(rng.normal(size=(3 * k, 3)))
    sc = g.sphere_center.astype(np.float64); sr = g.sphere_radius.astype(np.float64)
    cp0 = g.capsule_p0.astype(np.float64); cp1 = g.capsule_p1.astype(np.float64)
    cr = g.capsule_radius.astype(np.float64)
    blo = g.box_lo.astype(np.float64); bhi = g.box_hi.astype(np.float64)

    def pick(a, m):
        return rng.integers(0, a.shape[0], m)
    # 2. inside spheres / fruit, 3. inside capsules (body), 4. inside boxes
    for c, r in ((sc, sr), (fp, fr)):
        if c.shape[0]:
            j = pick(c, k)
            O.append(c[j] + _unit(rng.normal(size=(k, 3))) * (r[j] * rng.uniform(0, 0.9, k))[:, None])
            D.append(rng.normal(size=(k, 3)))
    if cp0.shape[0]:
        j = pick(cp0, k); s = rng.uniform(0, 1, k)[:, None]
        O.append(cp0[j] + s * (cp1[j] - cp0[j]) + rng.normal(0, 0.3, (k, 3)) * cr[j, None])
        D.append(rng.normal(size=(k, 3)))
    if blo.shape[0]:
        j = pick(blo, k)
        O.append(rng.uniform(blo[j], bhi[j])); D.append(rng.normal(size=(k, 3)))
    # 5. grazing / tangent rays to spheres, fruit, capsule caps
    for c, r in ((sc, sr), (fp, fr), (cp1, cr)):
        if c.shape[0]:
            j = pick(c, k)
            nrm = _unit(rng.normal(size=(k, 3)))
            t = _unit(np.cross(nrm, rng.normal(size=(k, 3))))
            O.append(c[j] + nrm * r[j, None] - 3.0 * t); D.append(t)
            GZ.append(sum(x.shape[0] for x in O) - k)
    # 6. aimed at primitive centres from outside
    allc = np.concatenate([sc, fp, cp0, 0.5 * (blo + bhi)]) if (sc.size + fp.size + cp0.size + blo.size) else None
    if allc is not None:
        j = pick(allc, 2 * k)
        oo = rng.uniform(lo, hi, (2 * k, 3)); O.append(oo); D.append(allc[j] - oo)
    # 7. axis-aligned, tiny components, zero vector
    ax = np.concatenate([np.eye(3), -np.eye(3)])
    m = 2 * k
    dd = ax[rng.integers(0, 6, m)].copy()
    tiny = rng.random(m) < 0.5
    dd[tiny] += rng.choice([1e-13, -1e-13, 1e-300, 0.0], (tiny.sum(), 3))
    O.append(rng.uniform(lo, hi, (m, 3))); D.append(dd)
    O.append(rng.uniform(lo, hi, (2, 3))); D.append(np.zeros((2, 3)))   # degenerate
    o = np.concatenate(O); d = np.concatenate(D)
    graze = np.zeros(o.shape[0], bool)
    for s0 in GZ:
        graze[s0:s0 + k] = True
    return o, d, graze


def _perturbed_ref_answers(g, o, d, mr, u, fp, fr, gz, n=16, eps=1e-8, seed=0):
    rng = np.random.default_rng(seed)
    outs = []
    for _ in range(n):
        oo = o + rng.normal(0, eps, o.shape)
        outs.append(ref_cast(g, oo, d, mr, u, fp, fr, ground_z=gz))
    return outs


def compare(name, g, o, d, mr, u, fp, fr, gz, graze=None):
    """-> dict(n, kind_mm, idx_mm, dist_mm, ties, unexplained, max_rel, nongraze_mm).
    Only mismatches on grazing rays may be explained as ties."""
    a = ref_cast(g, o, d, mr, u, fp, fr, ground_z=gz)
    b = get_raycaster(name)(g, o, d, mr, u, fp, fr, ground_z=gz)
    assert b[0].dtype == np.float64 and b[1].dtype == np.int8 and b[2].dtype == np.int32
    assert b[0].shape == a[0].shape
    fin = np.isfinite(a[0]) & np.isfinite(b[0])
    rel = np.zeros_like(a[0])
    rel[fin] = np.abs(a[0][fin] - b[0][fin]) / np.maximum(np.abs(a[0][fin]), 1e-9)
    bad_k = a[1] != b[1]
    bad_i = a[2] != b[2]
    bad_d = (np.isinf(a[0]) != np.isinf(b[0])) | (rel > RTOL)
    bad = bad_k | bad_i | bad_d
    ties = 0
    if bad.any():
        idx = np.nonzero(bad)[0]
        mr_b = np.broadcast_to(np.asarray(mr, np.float64), (o.shape[0],))[idx]
        u_b = None if u is None else np.asarray(u)[idx]
        outs = _perturbed_ref_answers(g, o[idx], d[idx], mr_b, u_b, fp, fr, gz)
        explained = np.zeros(idx.size, bool)
        for pd, pk, pi in outs:
            explained |= (pk == b[1][idx]) & (pi == b[2][idx])
        if graze is not None:
            explained &= graze[idx]
        ties = int(explained.sum())
    ng = int((bad & ~graze).sum()) if graze is not None else int(bad.sum())
    return dict(n=int(o.shape[0]), kind_mm=int(bad_k.sum()), idx_mm=int(bad_i.sum()),
                dist_mm=int(bad_d.sum()), ties=ties, unexplained=int(bad.sum()) - ties,
                max_rel=float(rel[~bad].max()) if (~bad).any() else 0.0, nongraze_mm=ng,
                n_graze=int(graze.sum()) if graze is not None else 0)


def _available(name):
    return get_raycaster(name) is not get_raycaster("numpy")


@pytest.mark.parametrize("name", BACKENDS)
def test_backend_matches_oracle(name):
    if not _available(name):
        pytest.skip(f"backend {name} unavailable")
    tot = dict(n=0, kind_mm=0, idx_mm=0, dist_mm=0, ties=0, unexplained=0, max_rel=0.0,
               nongraze_mm=0, n_graze=0)
    n_seeds = N_SEEDS if name != "torch" else N_SEEDS // 2
    for seed in range(n_seeds):
        rng = np.random.default_rng(1000 + seed)
        g, fp, fr = random_scene(rng)
        o, d, graze = adversarial_rays(rng, g, fp, fr, n=400)
        R = o.shape[0]
        mode = seed % 4
        mr = [np.inf, 6.0, rng.uniform(0.5, 15, R), 3.0][mode]
        u = None if mode == 3 else rng.random(R)
        gz = float(rng.uniform(-0.5, 0.5))
        use_fruit = seed % 5 != 4
        st = compare(name, g, o, d, mr, u, fp if use_fruit else None,
                     fr if use_fruit else None, gz, graze)
        for k in tot:
            tot[k] = max(tot[k], st[k]) if k == "max_rel" else tot[k] + st[k]
    print(f"\n[oracle] {name}: rays={tot['n']} kind_mm={tot['kind_mm']} idx_mm={tot['idx_mm']} "
          f"dist_mm={tot['dist_mm']} ties={tot['ties']} unexplained={tot['unexplained']} "
          f"max_rel_dist={tot['max_rel']:.2e} grazing_rays={tot['n_graze']} "
          f"non_grazing_mismatches={tot['nongraze_mm']}")
    assert tot["nongraze_mm"] == 0, tot
    assert tot["unexplained"] == 0, tot
    assert tot["ties"] <= 0.15 * tot["n_graze"], tot


@pytest.mark.parametrize("name", ["numba", "native"])
def test_dense_orchard_like(name):
    """Denser, larger scene (grid cells with many items, long rays)."""
    if not _available(name):
        pytest.skip(f"backend {name} unavailable")
    rng = np.random.default_rng(7)
    g, fp, fr = random_scene(rng, 300, 400, 8, 1500, ext=15.0)
    o, d, graze = adversarial_rays(rng, g, fp, fr, n=1500, ext=15.0)
    u = rng.random(o.shape[0])
    st = compare(name, g, o, d, 40.0, u, fp, fr, 0.0, graze)
    print(f"\n[oracle-dense] {name}: {st}")
    assert st["nongraze_mm"] == 0, st
    assert st["unexplained"] == 0, st
    assert st["ties"] <= 0.15 * st["n_graze"], st


@pytest.mark.parametrize("name", BACKENDS)
def test_empty_and_degenerate_inputs(name):
    if not _available(name):
        pytest.skip(f"backend {name} unavailable")
    f = get_raycaster(name)
    g = SceneGeometry()
    o = np.array([[0, 0, 1.0], [0, 0, 1.0], [0, 0, 1.0]])
    d = np.array([[0, 0, -1.0], [1, 0, 0], [0, 0, 0]])
    for args in ((None, None), (np.zeros((0, 3)), np.zeros(0))):
        a = ref_cast(g, o, d, 10.0, None, *args)
        b = f(g, o, d, 10.0, None, *args)
        np.testing.assert_array_equal(a[1], b[1]); np.testing.assert_array_equal(a[2], b[2])
        np.testing.assert_array_equal(a[0], b[0])
    # zero rays
    b = f(g, np.zeros((0, 3)), np.zeros((0, 3)), 10.0)
    assert b[0].shape == (0,) and b[1].dtype == np.int8 and b[2].dtype == np.int32


@pytest.mark.parametrize("name", ["numba", "native"])
def test_foliage_statistics_match_beer_lambert(name):
    """Property the implementation never sees: through-centre rays of a single
    sphere of density p are blocked with frequency p (binomial 5-sigma)."""
    if not _available(name):
        pytest.skip(f"backend {name} unavailable")
    p = 0.4
    g = SceneGeometry(sphere_center=np.array([[0, 0, 2.0]], np.float32),
                      sphere_radius=np.array([0.5], np.float32),
                      sphere_density=np.array([p], np.float32))
    n = 20000
    rng = np.random.default_rng(3)
    o = np.tile([-3.0, 0, 2.0], (n, 1)); d = np.tile([1.0, 0, 0], (n, 1))
    dist, kind, _ = get_raycaster(name)(g, o, d, 10.0, rng.random(n))
    frac = (kind == 2).mean()
    assert abs(frac - p) < 5 * np.sqrt(p * (1 - p) / n)
    hit = dist[kind == 2]
    assert hit.min() >= 2.5 - 1e-9 and hit.max() <= 3.5 + 1e-9
