"""Per-fruit silhouette visibility by ray casting through the canopy.

For fruit i (centre c, radius r) seen from eye e:
  * n sample points on the disc of radius 0.9 r through c facing e
    (Vogel/golden-angle spiral, rotated by a per-fruit golden-ratio angle);
  * one ray e -> sample, cut off just before it enters the fruit's own
    sphere, cast with the registered ray caster against foliage (stochastic
    Beer-Lambert spheres), branches, boxes and *other* fruit (opaque);
  * deterministic per-ray uniforms u_ik = frac(0.5 + 0.7548776662 i + 0.5698402910 k)
    (R2 low-discrepancy sequence) so results are repeatable and identical
    across ray-caster backends;
  * visibility = fraction of rays that reach the fruit unobstructed.

Culling: requested fruit are grouped by tree; for every group only the
primitives whose bounding sphere comes within (their radius + group radius)
of the segment eye->group centroid are passed on (conservative: no ray of
the group can hit anything else). With the reference numpy backend a
sub-``SceneGeometry`` is built; accelerated backends (numba/native/torch
cache a grid per geometry object) get the full static geometry and only the
fruit occluders are culled.
"""
from __future__ import annotations

import numpy as np

from agsim.sensors.raycast import HIT_NONE, get_raycaster
from agsim.world.base import SceneGeometry

R2A = 0.7548776662466927
R2B = 0.5698402909980532
GOLDEN_ANGLE = np.pi * (3.0 - np.sqrt(5.0))


def _seg_dist(c, a, b):
    """distance from points c (M,3) to segment a-b."""
    ab = b - a
    t = np.clip(((c - a) @ ab) / max(ab @ ab, 1e-12), 0.0, 1.0)
    return np.linalg.norm(c - (a + t[:, None] * ab), axis=1)


class Visibility:
    def __init__(self, geom: SceneGeometry, raycaster: str = "numpy"):
        self.geom = geom
        self.backend_name = raycaster
        self.cast = get_raycaster(raycaster)
        self.is_reference = self.cast is get_raycaster("numpy")
        g = geom
        self.s_c = g.sphere_center.astype(np.float64)
        self.s_r = g.sphere_radius.astype(np.float64)
        p0 = g.capsule_p0.astype(np.float64); p1 = g.capsule_p1.astype(np.float64)
        self.c_c = 0.5 * (p0 + p1)
        self.c_r = 0.5 * np.linalg.norm(p1 - p0, axis=1) + g.capsule_radius
        self.b_c = 0.5 * (g.box_lo + g.box_hi).astype(np.float64)
        self.b_r = 0.5 * np.linalg.norm((g.box_hi - g.box_lo).astype(np.float64), axis=1)

    def compute(self, eye, ids, fpos, frad, occluder_mask, tree_of, n_samples=8):
        eye = np.asarray(eye, np.float64).reshape(3)
        ids = np.asarray(ids, np.int64).reshape(-1)
        out = np.ones(ids.size)
        if ids.size == 0:
            return out
        n = max(int(n_samples), 1)
        k = np.arange(n)
        rho_k = 0.9 * np.sqrt((k + 0.5) / n)
        occ_idx = np.nonzero(occluder_mask)[0]
        occ_pos = fpos[occ_idx]; occ_r = frad[occ_idx]
        groups = tree_of[ids]
        for g in np.unique(groups):
            sel = np.nonzero(groups == g)[0]
            fid = ids[sel]
            c = fpos[fid]; r = frad[fid]
            v = c - eye
            dist = np.linalg.norm(v, axis=1)
            inside = dist <= r
            dhat = v / np.maximum(dist, 1e-12)[:, None]
            # disc basis
            tmp = np.where(np.abs(dhat[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
            e1 = np.cross(dhat, tmp)
            e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-12)
            e2 = np.cross(dhat, e1)
            rot = np.mod(fid * 0.6180339887498949, 1.0) * 2 * np.pi
            th = rot[:, None] + k[None, :] * GOLDEN_ANGLE
            rr = (r[:, None] * rho_k[None, :])
            P = (c[:, None, :] + rr[..., None] * (np.cos(th)[..., None] * e1[:, None, :]
                                                 + np.sin(th)[..., None] * e2[:, None, :]))
            D = P - eye
            D /= np.maximum(np.linalg.norm(D, axis=2, keepdims=True), 1e-12)
            D[inside] = (0.0, 0.0, 1.0)          # eye inside the fruit: dummy rays
            oc = eye - c                                           # (F,3)
            b = np.einsum("fkj,fj->fk", D, oc)
            cc = np.sum(oc * oc, 1) - r * r
            disc = np.maximum(b * b - cc[:, None], 0.0)
            tmax = np.maximum(-b - np.sqrt(disc) - 1e-4, 0.0)       # entry into own sphere
            u = np.mod(0.5 + fid[:, None] * R2A + k[None, :] * R2B, 1.0)
            # ---- culling around the group
            cen = c.mean(0)
            Rg = float(np.max(np.linalg.norm(c - cen, axis=1) + r)) + 1e-3
            om = _seg_dist(occ_pos, eye, cen) <= occ_r + Rg
            fp = occ_pos[om]; fr = occ_r[om]
            if self.is_reference:
                ms = _seg_dist(self.s_c, eye, cen) <= self.s_r + Rg
                mc = _seg_dist(self.c_c, eye, cen) <= self.c_r + Rg
                mb = _seg_dist(self.b_c, eye, cen) <= self.b_r + Rg if self.b_c.size else np.zeros(0, bool)
                G = self.geom
                geom = SceneGeometry(
                    sphere_center=G.sphere_center[ms], sphere_radius=G.sphere_radius[ms],
                    sphere_density=G.sphere_density[ms], sphere_owner=G.sphere_owner[ms],
                    capsule_p0=G.capsule_p0[mc], capsule_p1=G.capsule_p1[mc],
                    capsule_radius=G.capsule_radius[mc], capsule_rigid=G.capsule_rigid[mc],
                    capsule_owner=G.capsule_owner[mc], box_lo=G.box_lo[mb], box_hi=G.box_hi[mb])
            else:
                geom = self.geom
            R = sel.size * n
            dist_r, kind, _ = self.cast(geom, np.broadcast_to(eye, (R, 3)).copy(), D.reshape(R, 3),
                                        tmax.reshape(R), u=u.reshape(R), fruit_pos=fp,
                                        fruit_radius=fr, ground_z=-1e3)
            vis = (np.asarray(kind).reshape(sel.size, n) == HIT_NONE).mean(1)
            vis[inside] = 1.0
            out[sel] = vis
        return out
