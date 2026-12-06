"""Procedural orchard generator (deterministic given a numpy Generator).

Layout (REP-103, world frame ``map``):
  * rows run along +x; row j centre line at y = j * row_spacing (j = 0..rows-1)
  * tree i of row j at x = i * tree_spacing, z = terrain height
  * headlands of length ``headland`` beyond both row ends (x < 0, x > x_last)
  * lanes: rows+1 drivable alleys at y = (k - 0.5) * row_spacing, k = 0..rows
    (k = 0 and k = rows are the outer alleys)

Tree architectures (all branches are capsules; foliage = semi-transparent
spheres; fruit hang below branch points):
  * ``standard``      central-leader / vase-like free-standing tree, ~3.5 m
                       high, 3-D canopy of radius ~1.2-1.5 m (fruit throughout
                       the volume => heavy occlusion from one side)
  * ``v_trellis``      bi-axis tree, two planar canopies leaning +-~20-25 deg
                       into the alleys (Tatura/V systems), short fruiting units
  * ``fruiting_wall`` narrow planar 2-D canopy ("SNAP": simple, narrow,
                       accessible, productive), ~0.3-0.4 m thick, ~3 m high
  * ``mixed``          architectures cycle by row (standard, v_trellis, wall)

Capsule kinds: 0 trunk, 1 leader, 2 scaffold, 3 secondary/fruiting branch,
4 twig/spur, 5 trellis (posts, wires; owner -1).

The generator never uses ``foliage_density`` (only the per-sphere extinction
derived from it in the environment), so changing the density leaves every
primitive and fruit identical -- occlusion is then exactly monotone in it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .crops import crop_preset

K_TRUNK, K_LEADER, K_SCAFFOLD, K_SECONDARY, K_TWIG, K_TRELLIS = range(6)
ARCHS = ("standard", "v_trellis", "fruiting_wall")
E_WOOD = 4.0e9          # Pa, modulus of elasticity of green fruit-tree wood (approx.)
RHO_WOOD = 900.0        # kg/m^3 green wood
RHO_AIR = 1.2


def _unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def _rand_unit(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


@dataclass
class _Builder:
    rigid_radius: float
    p0: list = field(default_factory=list)
    p1: list = field(default_factory=list)
    r: list = field(default_factory=list)
    kind: list = field(default_factory=list)
    owner: list = field(default_factory=list)
    parent: list = field(default_factory=list)
    attach_t: list = field(default_factory=list)
    sc: list = field(default_factory=list)
    sr: list = field(default_factory=list)
    sowner: list = field(default_factory=list)
    bear_w: list = field(default_factory=list)   # fruit-bearing weight per capsule

    def cap(self, a, b, r, kind, owner, parent=-1, t=1.0, bear=0.0):
        self.p0.append(np.asarray(a, float)); self.p1.append(np.asarray(b, float))
        self.r.append(float(r)); self.kind.append(kind); self.owner.append(owner)
        self.parent.append(parent); self.attach_t.append(float(t)); self.bear_w.append(float(bear))
        return len(self.p0) - 1

    def sph(self, c, r, owner):
        self.sc.append(np.asarray(c, float)); self.sr.append(float(r)); self.sowner.append(owner)

    def point(self, ci, t):
        return self.p0[ci] + t * (self.p1[ci] - self.p0[ci])


# ------------------------------------------------------------------ trees
def _twigs(b, rng, parent, owner, n, outward, tmin=0.35, length=(0.12, 0.22),
           sphere_r=(0.15, 0.22), sphere_p=1.0):
    for _ in range(n):
        t = rng.uniform(tmin, 1.0)
        a = b.point(parent, t)
        d = _unit(0.7 * _rand_unit(rng) + 0.6 * outward + np.array([0, 0, -0.15]))
        ln = rng.uniform(*length)
        tip = a + d * ln
        b.cap(a, tip, rng.uniform(0.0032, 0.0048), K_TWIG, owner, parent, t, bear=ln * 1.0)
        if rng.random() < sphere_p:
            b.sph(tip + 0.05 * _rand_unit(rng), rng.uniform(*sphere_r), owner)


def _standard(b, rng, base, owner, H, Rc):
    z0 = base[2]
    trunk_top = rng.uniform(0.6, 0.8)
    lean = np.r_[rng.normal(0, 0.03, 2), 0.0]
    zs = [0.0, trunk_top, trunk_top + 0.4 * (H - trunk_top), trunk_top + 0.75 * (H - trunk_top), H]
    rs = [0.07, 0.055, 0.04, 0.022]
    pts = [base + np.array([0, 0, z]) + lean * z for z in zs]
    leader = []
    prev = -1
    for s in range(4):
        prev = b.cap(pts[s], pts[s + 1], rs[s], K_TRUNK if s == 0 else K_LEADER, owner, prev, 1.0)
        leader.append(prev)
    n_scaf = int(rng.integers(6, 9))
    hs = np.sort(rng.uniform(trunk_top + 0.1, H - 0.6, n_scaf))
    phi0 = rng.uniform(0, 2 * np.pi)
    for k, h in enumerate(hs):
        frac = (h - trunk_top) / max(H - trunk_top, 1e-6)
        length = Rc * (1.05 - 0.6 * frac) * rng.uniform(0.85, 1.1)
        th = np.deg2rad(rng.uniform(55, 72))
        ph = phi0 + k * np.deg2rad(137.5) + rng.normal(0, 0.2)
        d1 = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
        th2 = th + np.deg2rad(rng.uniform(10, 25))
        d2 = np.array([np.sin(th2) * np.cos(ph), np.sin(th2) * np.sin(ph), np.cos(th2)])
        # find leader segment containing h
        seg = int(np.clip(np.searchsorted(zs, h) - 1, 0, 3))
        tseg = (h - zs[seg]) / (zs[seg + 1] - zs[seg])
        start = b.point(leader[seg], tseg)
        mid = start + d1 * length * 0.55
        tip = mid + d2 * length * 0.45
        r0 = float(np.clip(0.03 * np.sqrt(length / 1.2), 0.018, 0.04))
        s1 = b.cap(start, mid, r0, K_SCAFFOLD, owner, leader[seg], tseg, bear=0.0)
        s2 = b.cap(mid, tip, r0 * 0.6, K_SCAFFOLD, owner, s1, 1.0, bear=0.2 * length * 0.45)
        outward = _unit(np.r_[d1[:2], 0.0])
        for (sc, n_sec) in ((s1, int(rng.integers(1, 3))), (s2, int(rng.integers(2, 4)))):
            for _ in range(n_sec):
                t = rng.uniform(0.25, 0.95)
                a = b.point(sc, t)
                d = _unit(0.5 * d1 + 0.8 * _rand_unit(rng) + np.array([0, 0, 0.25]))
                ln = rng.uniform(0.25, 0.5) * (1 - 0.3 * frac)
                tip2 = a + d * ln
                r2 = float(np.clip(0.011 * np.sqrt(ln / 0.4), 0.007, 0.013))
                sec = b.cap(a, tip2, r2, K_SECONDARY, owner, sc, t, bear=0.5 * ln)
                b.sph(a + 0.7 * (tip2 - a) + 0.08 * _rand_unit(rng), rng.uniform(0.24, 0.32), owner)
                _twigs(b, rng, sec, owner, int(rng.integers(1, 3)), outward,
                       sphere_r=(0.15, 0.21), sphere_p=0.7)
        _twigs(b, rng, s2, owner, 2, outward, tmin=0.3, sphere_r=(0.16, 0.22), sphere_p=0.5)
        b.sph(tip + 0.05 * _rand_unit(rng), rng.uniform(0.22, 0.3), owner)
    top = pts[-1]
    b.sph(top - np.array([0, 0, 0.25]), rng.uniform(0.28, 0.35), owner)
    b.sph(top - np.array([0, 0, 0.7]) + 0.15 * _rand_unit(rng), rng.uniform(0.3, 0.38), owner)


def _planar_arm(b, rng, owner, start, d_arm, Larm, side_vec, tree_spacing, spacing, fr_len,
                fr_r, sph_r, twig_len, both_faces=False, n_twigs=1):
    rs = [0.045, 0.032, 0.02]
    pts = [start + d_arm * Larm * f for f in (0.0, 0.35, 0.7, 1.0)]
    segs = []
    prev = -1
    for s in range(3):
        prev = b.cap(pts[s], pts[s + 1], rs[s], K_LEADER, owner, prev, 1.0)
        segs.append(prev)
    s = 0.25
    sgn = 1.0 if rng.random() < 0.5 else -1.0
    while s < Larm - 0.08:
        seg = min(int(s / Larm / 0.35), 2) if s / Larm < 0.7 else 2
        f0 = (0.0, 0.35, 0.7)[seg]
        tseg = (s / Larm - f0) / (0.35 if seg < 2 else 0.3)
        a = b.point(segs[seg], float(np.clip(tseg, 0, 1)))
        sv = side_vec * (1.0 if not both_faces or rng.random() < 0.5 else -1.0)
        d = _unit(np.array([sgn, 0, 0]) + sv * rng.normal(0.25, 0.12)
                  + np.array([0, 0, rng.normal(0.1, 0.12)]))
        ln = min(rng.uniform(*fr_len), 0.48 * tree_spacing)
        tip = a + d * ln
        fb = b.cap(a, tip, rng.uniform(*fr_r), K_SECONDARY, owner, segs[seg], tseg, bear=0.6 * ln)
        b.sph(a + 0.55 * (tip - a) + sv * 0.04 + 0.04 * _rand_unit(rng),
              rng.uniform(*sph_r), owner)
        _twigs(b, rng, fb, owner, n_twigs, sv * 0.8, tmin=0.4, length=twig_len,
               sphere_r=(sph_r[0] * 0.75, sph_r[1] * 0.75), sphere_p=0.5)
        sgn = -sgn
        s += spacing * rng.uniform(0.8, 1.2)
    b.sph(pts[-1], sph_r[1], owner)


def _v_trellis(b, rng, base, owner, H, beta, tree_spacing):
    b.cap(base, base + np.array([0, 0, 0.5]), 0.06, K_TRUNK, owner)
    start = base + np.array([0, 0, 0.5])
    for side in (1.0, -1.0):
        bb = beta + rng.normal(0, np.deg2rad(1.5))
        d_arm = _unit(np.array([rng.normal(0, 0.02), side * np.sin(bb), np.cos(bb)]))
        Larm = (H - 0.5) / np.cos(bb)
        side_vec = np.array([0.0, side, 0.0])   # outward (towards the alley)
        _planar_arm(b, rng, owner, start, d_arm, Larm, side_vec, tree_spacing, 0.22,
                    (0.2, 0.42), (0.0075, 0.011), (0.17, 0.24), (0.1, 0.18))


def _fruiting_wall(b, rng, base, owner, H, tree_spacing):
    b.cap(base, base + np.array([0, 0, 0.4]), 0.06, K_TRUNK, owner)
    start = base + np.array([0, 0, 0.4])
    d_arm = _unit(np.array([rng.normal(0, 0.015), rng.normal(0, 0.015), 1.0]))
    _planar_arm(b, rng, owner, start, d_arm, H - 0.4, np.array([0, 0.6, 0]),
                tree_spacing, 0.17, (0.14, 0.32), (0.006, 0.0095), (0.12, 0.17), (0.08, 0.14),
                both_faces=True, n_twigs=2)


# ------------------------------------------------------------------ orchard
@dataclass
class Layout:
    cap_p0: np.ndarray
    cap_p1: np.ndarray
    cap_r: np.ndarray
    cap_kind: np.ndarray
    cap_owner: np.ndarray
    cap_parent: np.ndarray
    cap_attach_t: np.ndarray
    cap_rigid: np.ndarray
    sph_c: np.ndarray
    sph_r: np.ndarray
    sph_owner: np.ndarray
    box_lo: np.ndarray
    box_hi: np.ndarray
    trees: list
    lanes: list
    bins: list
    stations: list
    bounds: tuple
    fruit: dict          # SoA arrays (see generate)
    crop: dict


def row_architecture(arch: str, row: int) -> str:
    if arch == "mixed":
        return ARCHS[row % 3]
    if arch not in ARCHS:
        raise ValueError(f"unknown architecture {arch!r}; use {ARCHS} or 'mixed'")
    return arch


def generate(cfg: dict, rng: np.random.Generator, terrain) -> Layout:
    rows = int(cfg.get("rows", 6))
    tpr = int(cfg.get("trees_per_row", 16))
    rsp = float(cfg.get("row_spacing", 3.6))
    tsp = float(cfg.get("tree_spacing", 1.2))
    arch = str(cfg.get("architecture", "v_trellis"))
    crop = crop_preset(str(cfg.get("crop", "apple")), cfg.get("crop_overrides"))
    fpt = cfg.get("fruits_per_tree", [60, 140])
    fpt = (int(fpt), int(fpt)) if np.isscalar(fpt) else (int(fpt[0]), int(fpt[1]))
    cluster_prob = float(cfg.get("cluster_prob", 0.45))
    headland = float(cfg.get("headland", 8.0))
    n_bins = int(cfg.get("bins_per_headland", 3))
    rigid_r = float(cfg.get("rigid_branch_radius", 0.0075))   # >= 15 mm diameter is rigid
    std_h = float(cfg.get("standard_height", 3.5))
    v_h = float(cfg.get("trellis_height", 3.2))
    wall_h = float(cfg.get("wall_height", 3.0))

    b = _Builder(rigid_radius=rigid_r)
    trees = []
    x_last = (tpr - 1) * tsp
    Rc = float(np.clip(0.5 * rsp - 0.55, 0.6, 1.5))
    for j in range(rows):
        a = row_architecture(arch, j)
        yrow = j * rsp
        for i in range(tpr):
            tid = j * tpr + i
            x = i * tsp + rng.normal(0, 0.03)
            y = yrow + rng.normal(0, 0.02)
            z = float(terrain.height(x, y))
            base = np.array([x, y, z])
            if a == "standard":
                H = std_h * rng.uniform(0.93, 1.07)
                _standard(b, rng, base, tid, H, Rc * rng.uniform(0.92, 1.05))
                cr = Rc
            elif a == "v_trellis":
                H = v_h * rng.uniform(0.96, 1.04)
                beta = float(np.clip(np.arcsin(np.clip((0.5 * rsp - 0.75) / (H - 0.5), 0, 1)),
                                     np.deg2rad(12), np.deg2rad(25)))
                _v_trellis(b, rng, base, tid, H, beta, tsp)
                cr = (H - 0.5) * np.tan(beta) + 0.25
            else:
                H = wall_h * rng.uniform(0.96, 1.04)
                _fruiting_wall(b, rng, base, tid, H, tsp)
                cr = 0.3
            trees.append({"id": tid, "pos": (float(x), float(y), z), "height": float(H),
                          "canopy_radius": float(cr), "row": j, "index_in_row": i,
                          "architecture": a})
    # trellis infrastructure (owner -1): posts every 8 trees + wires
    for j in range(rows):
        a = row_architecture(arch, j)
        if a == "standard":
            continue
        yrow = j * rsp
        xs = np.arange(-0.6, x_last + 0.7, 8 * tsp)
        if xs[-1] < x_last + 0.6:
            xs = np.r_[xs, x_last + 0.6]
        if a == "v_trellis":
            beta = np.deg2rad(20.0)
            for side in (1, -1):
                for x in xs:
                    zb = float(terrain.height(x, yrow))
                    b.cap([x, yrow, zb], [x, yrow + side * (v_h - 0.3) * np.tan(beta), zb + v_h - 0.3],
                          0.04, K_TRELLIS, -1)
                for zw in (1.3, 2.1, 2.9):
                    yw = yrow + side * (zw - 0.5) * np.tan(beta)
                    b.cap([xs[0], yw, zw], [xs[-1], yw, zw], 0.002, K_TRELLIS, -1)
        else:
            for x in xs:
                zb = float(terrain.height(x, yrow))
                b.cap([x, yrow, zb], [x, yrow, zb + wall_h], 0.04, K_TRELLIS, -1)
            for zw in (0.8, 1.6, 2.4):
                b.cap([xs[0], yrow + 0.1, zw], [xs[-1], yrow + 0.1, zw], 0.002, K_TRELLIS, -1)

    cap_p0 = np.array(b.p0); cap_p1 = np.array(b.p1)
    cap_r = np.array(b.r); cap_kind = np.array(b.kind, np.int8)
    cap_owner = np.array(b.owner, np.int32); cap_parent = np.array(b.parent, np.int32)
    cap_t = np.array(b.attach_t); bear_w = np.array(b.bear_w)
    cap_rigid = (cap_r >= rigid_r) | (cap_kind == K_TRELLIS)
    # trellis wires are rigid though thin (steel)

    # ------------------------------------------------------------ fruit
    fruit = _fruits(cfg, rng, crop, trees, cap_p0, cap_p1, cap_r, cap_owner, bear_w,
                    fpt, cluster_prob, terrain)

    # ------------------------------------------------------------ lanes, bins
    lanes = []
    for k in range(rows + 1):
        y = (k - 0.5) * rsp
        left = [t["id"] for t in trees if t["row"] == k]
        right = [t["id"] for t in trees if t["row"] == k - 1]
        half = []
        for rr in (k - 1, k):
            if 0 <= rr < rows:
                a = row_architecture(arch, rr)
                half.append({"standard": min(Rc * 0.75, 1.0), "v_trellis": 0.45,
                             "fruiting_wall": 0.3}[a])
            else:
                half.append(0.0)
        width = float(max(rsp - half[0] - half[1], 0.8)) if 0 < k < rows else float(rsp)
        lanes.append({"id": k, "p0": (-1.5, float(y)), "p1": (float(x_last + 1.5), float(y)),
                      "width": width, "trees_left": left, "trees_right": right})
    bins = []
    stations = []
    bin_size = np.array([1.2, 1.2, 0.6])     # standard apple bin, ~400 kg
    cap = int(cfg.get("bin_capacity", int(400.0 / max(_mean_mass(crop), 1e-3))))
    lo_list, hi_list = [], []
    for side, xb in ((0, -0.75 * headland), (1, x_last + 0.75 * headland)):
        ys = np.linspace(0, (rows - 1) * rsp, max(n_bins, 1)) if n_bins > 1 else [0.5 * (rows - 1) * rsp]
        for yb in list(ys)[:n_bins]:
            zb = float(terrain.height(xb, yb))
            pos = np.array([xb, yb, zb])
            lo = pos - np.array([bin_size[0] / 2, bin_size[1] / 2, 0])
            hi = pos + np.array([bin_size[0] / 2, bin_size[1] / 2, bin_size[2]])
            bins.append({"id": len(bins), "pos": (float(xb), float(yb), zb + bin_size[2]),
                         "capacity": cap, "count": 0, "size": tuple(bin_size.tolist()),
                         "headland": side})
            lo_list.append(lo); hi_list.append(hi)
        xs_ = -0.45 * headland if side == 0 else x_last + 0.45 * headland
        ys_ = float(((rows - 1) // 2) * rsp)
        stations.append({"id": len(stations), "pos": (float(xs_), ys_, float(terrain.height(xs_, ys_))),
                         "radius": 1.0, "kinds": ["drone", "tank", "small_4w", "large_4w"],
                         "power_w": 800.0})
    box_lo = np.array(lo_list).reshape(-1, 3); box_hi = np.array(hi_list).reshape(-1, 3)
    bounds = (-headland, x_last + headland, -rsp, (rows - 1) * rsp + rsp)
    return Layout(cap_p0, cap_p1, cap_r, cap_kind, cap_owner, cap_parent, cap_t, cap_rigid,
                  np.array(b.sc).reshape(-1, 3), np.array(b.sr), np.array(b.sowner, np.int32),
                  box_lo, box_hi, trees, lanes, bins, stations, bounds, fruit, crop)


def _overlaps(cells, cen, r):
    for m in range(cen.shape[0]):
        ci = np.floor(cen[m] / 0.1).astype(int)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for (c2, r2) in cells.get((ci[0] + dx, ci[1] + dy, ci[2] + dz), ()):
                        d = cen[m] - c2
                        if d @ d < (0.98 * (r[m] + r2)) ** 2:
                            return True
    return False


def _mean_mass(crop):
    r = crop["diam_mean"] / 2
    return crop["density"] * 4 / 3 * np.pi * r ** 3


def _fruits(cfg, rng, crop, trees, cp0, cp1, cr, cowner, bear_w, fpt, cluster_prob, terrain):
    n_cap = cp0.shape[0]
    anchors, rad, stem, cap_of, tval, tree_of, clus = [], [], [], [], [], [], []
    cl_counter = 0
    sizes = np.array([2, 3, 4, 5]); size_p = np.array([0.45, 0.3, 0.15, 0.1])
    order = np.argsort(cowner, kind="stable")
    owners_sorted = cowner[order]
    for tr in trees:
        tid = tr["id"]
        lo = np.searchsorted(owners_sorted, tid, "left"); hi = np.searchsorted(owners_sorted, tid, "right")
        caps = order[lo:hi]
        w = bear_w[caps]
        caps = caps[w > 0]; w = w[w > 0]
        if caps.size == 0:
            continue
        cw = np.cumsum(w / w.sum())
        cw[-1] = 1.0
        zg = tr["pos"][2] + 0.05     # local ground (terrain RMS is a few cm) + margin
        target = int(rng.integers(fpt[0], fpt[1] + 1))
        n = 0
        tries = 0
        cells: dict = {}   # 0.1 m hash of this tree's fruit (overlap rejection)
        fails = 0
        while n < target and tries < 25 * target and fails < 300:
            tries += 1
            fails += 1
            c = caps[min(int(np.searchsorted(cw, rng.random(), "right")), caps.size - 1)]
            t = rng.uniform(0.3, 1.0)
            site = cp0[c] + t * (cp1[c] - cp0[c])
            k = 1 if rng.random() >= cluster_prob else int(rng.choice(sizes, p=size_p))
            k = min(k, target - n)
            r = np.clip(rng.normal(crop["diam_mean"], crop["diam_sd"], k) / 2, 0.015, None)
            sl = np.clip(rng.normal(crop["stem_mean"], crop["stem_sd"], k), 0.003, None)
            if k == 1:
                offs = np.zeros((1, 3))
            else:
                rho = 1.0 * r.max() / np.sin(np.pi / k)   # touching ring
                a0 = rng.uniform(0, 2 * np.pi)
                ang = a0 + 2 * np.pi * np.arange(k) / k
                offs = np.stack([rho * np.cos(ang), rho * np.sin(ang), rng.normal(0, 0.01, k)], 1)
            anc = site[None, :] + offs - np.array([0, 0, cr[c]])
            zc = anc[:, 2] - sl - r
            if np.any(zc - r < zg + 0.25):
                continue
            cen = anc.copy(); cen[:, 2] = zc
            if _overlaps(cells, cen, r):
                continue
            fails = 0
            for m in range(k):
                cells.setdefault(tuple(np.floor(cen[m] / 0.1).astype(int)), []).append((cen[m], r[m]))
            cid = -1
            if k > 1:
                cid = cl_counter; cl_counter += 1
            for m in range(k):
                anchors.append(anc[m]); rad.append(r[m]); stem.append(sl[m]); cap_of.append(c)
                tval.append(t); tree_of.append(tid); clus.append(cid)
            n += k
    N = len(rad)
    anchors = np.array(anchors).reshape(N, 3)
    rad = np.array(rad); stem = np.array(stem)
    mass = crop["density"] * 4.0 / 3.0 * np.pi * rad ** 3 * rng.uniform(0.95, 1.05, N)
    H = np.array([t["height"] for t in trees])
    tree_of = np.array(tree_of, np.int32)
    hrel = (anchors[:, 2] - np.array([trees[i]["pos"][2] for i in tree_of])) / H[tree_of] if N else np.zeros(0)
    rip = rng.beta(crop["ripeness_a"], crop["ripeness_b"], N) + 0.12 * (hrel - 0.5)
    rip = np.clip(rip, 0.0, 1.0)
    cv = crop["detach_cv"]
    s2 = np.log(1 + cv * cv)
    base_f = crop["detach_mean"] * np.exp(rng.normal(-0.5 * s2, np.sqrt(s2), N))
    detach = base_f * np.clip(1.0 + crop["ripe_force_slope"] * (0.5 - rip), 0.3, 2.0)
    bend = crop["bend_factor"] * rng.uniform(0.85, 1.15, N)
    return dict(anchor=anchors, radius=rad, stem_len=stem, mass=mass, ripeness=rip,
                detach_force=detach, bend_factor=bend, tree_id=tree_of,
                cluster_id=np.array(clus, np.int32), branch_id=np.array(cap_of, np.int32),
                branch_t=np.array(tval))


def branch_nodes(lay: Layout, fruit_branch: np.ndarray, fruit_mass: np.ndarray,
                 fruit_t: np.ndarray, zeta: float = 0.1):
    """Compliant tip nodes for every fruit-bearing capsule.

    Stiffness: Euler-Bernoulli cantilever tip stiffness 3EI/L^3 of the bearing
    branch, in series with the parent's stiffness at the attachment point.
    Mass: 0.24 * branch mass (cantilever modal mass) + leaves + phi^2-weighted
    fruit masses. Returns dict of node arrays and per-fruit (node, phi).
    """
    caps, node_of = np.unique(fruit_branch, return_inverse=True)
    B = caps.size
    L = np.linalg.norm(lay.cap_p1[caps] - lay.cap_p0[caps], axis=1).clip(0.03)
    r = lay.cap_r[caps]
    I = np.pi * r ** 4 / 4
    k_self = 3 * E_WOOD * I / L ** 3
    par = lay.cap_parent[caps]
    k_par = np.full(B, np.inf)
    has = (par >= 0)
    has &= np.isin(lay.cap_kind[np.where(par >= 0, par, 0)], (K_SCAFFOLD, K_SECONDARY, K_TWIG))
    pp = par[has]
    Lp = np.linalg.norm(lay.cap_p1[pp] - lay.cap_p0[pp], axis=1)
    xp = (lay.cap_attach_t[caps][has] * Lp).clip(0.05)
    k_par[has] = 3 * E_WOOD * np.pi * lay.cap_r[pp] ** 4 / 4 / xp ** 3
    k = 1.0 / (1.0 / k_self + 1.0 / k_par)
    k = np.clip(k, 40.0, 2.0e4)
    xi = np.clip(fruit_t, 0.0, 1.0)
    phi = np.clip(xi ** 2 * (3 - xi) / 2, 0.2, 1.0)
    m = 0.24 * RHO_WOOD * np.pi * r ** 2 * L + 0.15 * L
    np.add.at(m, node_of, fruit_mass * phi ** 2)
    leaf_area = 0.3 * L + 0.01
    wcoef = 0.5 * RHO_AIR * 0.4 * leaf_area * 0.6     # 0.6: in-canopy wind shelter
    tip = lay.cap_p1[caps]
    return dict(caps=caps, k=k, m=m, zeta=np.full(B, zeta), wcoef=wcoef, tip=tip,
                node_of=node_of.astype(np.int32), phi=phi)
