#!/usr/bin/env python
"""Ray-casting benchmark: rays/s per backend on an orchard-like scene.

    python scripts/bench_raycast.py [--rays 100000] [--threads 4] [--quick]

Scene (default): 6 rows x 16 trees, ~2,000 foliage spheres, ~3,000 branch
capsules, 10,000 fruit spheres, a few boxes (bins/posts). Rays: 50 % LiDAR
pattern from robots in the lanes (360 deg x 16 channels, 30 m), 50 % camera
rays from 2 m away aimed into the canopy (8 m). The numpy reference and the
torch (CPU, brute force) backends are timed on a subset and extrapolated
(rays/s is per-ray cost; their cost is linear in R). Also checks that each
backend agrees with the reference on that subset.
Prints a markdown table (paste into docs/teams/perf.md).
"""
from __future__ import annotations

import argparse
import os
import platform
import time

import numpy as np


def orchard_scene(rng, rows=6, per_row=16, n_sph=2000, n_cap=3000, n_fruit=10000):
    from agsim.world.base import SceneGeometry
    T = rows * per_row
    tx = np.repeat(np.arange(rows) * 4.0, per_row)           # rows along y, 4 m apart
    ty = np.tile(np.arange(per_row) * 1.5, rows)               # 1.5 m tree spacing
    base = np.stack([tx, ty, np.zeros(T)], 1)
    ts = rng.integers(0, T, n_sph)
    sc = base[ts] + np.stack([rng.normal(0, 0.5, n_sph), rng.normal(0, 0.5, n_sph),
                              rng.uniform(1.0, 3.2, n_sph)], 1)
    sr = rng.uniform(0.2, 0.5, n_sph)
    sd = rng.uniform(0.2, 0.8, n_sph)
    # trunk + branches
    tc = rng.integers(0, T, n_cap - T)
    p0 = np.concatenate([base, base[tc] + [0, 0, 0] + np.c_[np.zeros((n_cap - T, 2)), rng.uniform(0.6, 2.8, n_cap - T)]])
    dirs = rng.normal(size=(n_cap - T, 3)); dirs[:, 2] = np.abs(dirs[:, 2]) * 0.3
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    p1 = np.concatenate([base + [0, 0, 1.0], p0[T:] + dirs * rng.uniform(0.3, 0.9, (n_cap - T, 1))])
    cr = np.concatenate([np.full(T, 0.08), rng.uniform(0.01, 0.04, n_cap - T)])
    tf = rng.integers(0, T, n_fruit)
    ang = rng.uniform(0, 2 * np.pi, n_fruit)
    rad = rng.uniform(0.3, 0.9, n_fruit)
    fp = base[tf] + np.stack([rad * np.cos(ang), rad * np.sin(ang), rng.uniform(0.8, 3.0, n_fruit)], 1)
    fr = rng.uniform(0.03, 0.045, n_fruit)
    blo = np.array([[-3, -2, 0], [22, -2, 0], [-3, 25, 0], [10, 25, 0.0]])
    bhi = blo + [1.2, 1.2, 0.8]
    g = SceneGeometry(
        sphere_center=sc.astype(np.float32), sphere_radius=sr.astype(np.float32),
        sphere_density=sd.astype(np.float32), sphere_owner=ts.astype(np.int32),
        capsule_p0=p0.astype(np.float32), capsule_p1=p1.astype(np.float32),
        capsule_radius=cr.astype(np.float32), capsule_rigid=np.ones(n_cap, bool),
        capsule_owner=np.zeros(n_cap, np.int32),
        box_lo=blo.astype(np.float32), box_hi=bhi.astype(np.float32))
    return g, fp, fr


def orchard_rays(rng, R, rows=6, per_row=16):
    nl = R // 2
    nscan = 16 * 360
    nrob = max(1, nl // nscan + 1)
    lane_x = (rng.integers(0, rows - 1, nrob) + 0.5) * 4.0
    rob = np.stack([lane_x, rng.uniform(0, per_row * 1.5, nrob), np.full(nrob, 0.8)], 1)
    az = np.deg2rad(np.arange(360.0)); el = np.deg2rad(np.linspace(-15, 15, 16))
    A, E = np.meshgrid(az, el)
    scan = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
    o1 = np.repeat(rob, nscan, 0)[:nl]; d1 = np.tile(scan, (nrob, 1))[:nl]
    nc = R - nl
    tgt = np.stack([rng.integers(0, rows, nc) * 4.0, rng.integers(0, per_row, nc) * 1.5,
                    rng.uniform(1.0, 3.0, nc)], 1) + rng.normal(0, 0.4, (nc, 3))
    o2 = tgt + np.c_[rng.choice([-2.0, 2.0], nc), rng.normal(0, 0.5, nc), rng.normal(0, 0.3, nc)]
    o = np.concatenate([o1, o2]); d = np.concatenate([d1, tgt - o2])
    mr = np.concatenate([np.full(nl, 30.0), np.full(nc, 8.0)])
    return o, d, mr, rng.random(R)


def timeit(fn, reps):
    best = np.inf
    for _ in range(reps):
        t0 = time.perf_counter(); out = fn(); best = min(best, time.perf_counter() - t0)
    return best, out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rays", type=int, nargs="+", default=[10000, 100000])
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--ref-rays", type=int, default=2000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    if a.quick:
        a.rays, a.ref_rays = [10000], 1000
    from agsim.perf import set_threads
    from agsim.sensors.raycast import available_backends, get_raycaster
    import torch
    rng = np.random.default_rng(0)
    g, fp, fr = orchard_scene(rng)
    backs = available_backends()
    print(f"# host: {platform.machine()} {os.cpu_count()} cores; backends: {backs}")
    print(f"# scene: {g.sphere_center.shape[0]} spheres, {g.capsule_p0.shape[0]} capsules, "
          f"{g.box_lo.shape[0]} boxes, {fp.shape[0]} fruit")
    ref = get_raycaster("numpy")
    o, d, mr, u = orchard_rays(rng, a.ref_rays)
    set_threads(max(a.threads))
    t_ref, r_ref = timeit(lambda: ref(g, o, d, mr, u, fp, fr), 1)
    ref_rps = a.ref_rays / t_ref
    rows = [("numpy (reference)", "1*", a.ref_rays, t_ref, ref_rps, "-")]
    if "torch" in backs:
        tb = get_raycaster("torch")
        for th in a.threads:
            set_threads(th); torch.set_num_threads(th)
            t, r = timeit(lambda: tb(g, o, d, mr, u, fp, fr), 1)
            ok = np.array_equal(r[1], r_ref[1]) and np.array_equal(r[2], r_ref[2])
            rows.append(("torch (CPU, brute force)", th, a.ref_rays, t, a.ref_rays / t, "yes" if ok else "NO"))
    for name in ("numba", "native"):
        if name not in backs:
            continue
        f = get_raycaster(name)
        r = f(g, o, d, mr, u, fp, fr)   # warm-up / JIT / build + correctness
        ok = np.array_equal(r[1], r_ref[1]) and np.array_equal(r[2], r_ref[2])
        for R in a.rays:
            oo, dd, mm, uu = orchard_rays(np.random.default_rng(R), R)
            for th in a.threads:
                set_threads(th)
                t, _ = timeit(lambda: f(g, oo, dd, mm, uu, fp, fr), 3)
                rows.append((name, th, R, t, R / t, "yes" if ok else "NO"))
    print("\n| backend | threads | rays | time / call (ms) | rays/s | speed-up vs ref | matches ref |")
    print("|---|---|---|---|---|---|---|")
    for n, th, R, t, rps, ok in rows:
        print(f"| {n} | {th} | {R:,} | {t * 1e3:.1f} | {rps:,.0f} | {rps / ref_rps:.0f}x | {ok} |")
    # per-call overhead: fruit grid rebuild + prep (1 ray)
    for name in ("numba", "native"):
        if name in backs:
            f = get_raycaster(name)
            t, _ = timeit(lambda: f(g, o[:1], d[:1], mr[:1], u[:1], fp, fr), 5)
            print(f"# {name}: per-call overhead (10k-fruit grid rebuild etc.) {t * 1e3:.2f} ms")
    print("# * numpy reference uses numpy's own threading (single-threaded elementwise).")


if __name__ == "__main__":
    main()
