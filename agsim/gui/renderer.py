"""ModernGL forward renderer for AgSim, tuned for software rasterisers.

Design for llvmpipe (no GPU):
  * everything is instanced (one draw per primitive type / LOD band);
  * internal render scale (render at e.g. 0.5-0.7x, upscale + FXAA in post);
  * per-chunk frustum culling + distance LOD on the CPU (numpy, ~0.2 ms);
  * front-to-back submission (robots, bark, foliage, fruit, then ground) so
    early-z rejects hidden ground pixels; sky drawn last at depth 1.0;
  * fruit as 2-triangle sphere impostors (10k fruit = 20k triangles);
  * tonemapping + fog done in the material shaders (LDR RGBA8 target,
    no extra full-screen HDR pass); shadow map only on the "high" preset.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import moderngl
import numpy as np

from . import meshes, shaderlib
from .glmath import aabbs_in_frustum, frustum_planes, look_at, ortho, spheres_in_frustum
from .quality import Quality, get as get_quality
from .scene import FrameScene, StaticScene, box_instances, foliage_clusters

F32 = np.float32


@dataclass
class CameraState:
    view: np.ndarray
    proj: np.ndarray
    eye: np.ndarray
    target: np.ndarray
    fov: float = 50.0
    near: float = 0.1
    far: float = 600.0

    @property
    def viewproj(self) -> np.ndarray:
        return (self.proj @ self.view).astype(F32)


@dataclass
class Environment3D:
    """Lighting / atmosphere parameters (linear colours)."""
    # late-afternoon "golden hour": low warm sun (long shadows), deep blue zenith
    sun_dir: tuple = (0.457, -0.791, 0.407)       # azimuth -60 deg, elevation 24 deg
    sun_col: tuple = (2.9, 2.3, 1.6)
    sky_zenith: tuple = (0.10, 0.27, 0.70)
    sky_horizon: tuple = (0.60, 0.72, 0.88)
    ground_bounce: tuple = (0.22, 0.24, 0.14)
    exposure: float = 0.85
    wind: tuple = (1.6, 0.9, 0.0)
    vignette: float = 0.35


def noise_texture(size: int = 256, cells: int = 16, seed: int = 3) -> np.ndarray:
    """Tileable value-noise texture (size, size, 4) uint8: R, G = independent
    value noise with ``cells`` lattice cells per tile (smoothstep interpolation),
    B = 2-octave fbm, A = white noise."""
    rng = np.random.default_rng(seed)

    def vn(c):
        lat = rng.random((c, c))
        x = np.arange(size) * c / size
        i0 = np.floor(x).astype(int)
        f = x - i0
        u = f * f * (3 - 2 * f)
        i1 = (i0 + 1) % c
        a = lat[i0][:, i0]; b = lat[i0][:, i1]; cc = lat[i1][:, i0]; d = lat[i1][:, i1]
        ux, uy = u[None, :], u[:, None]
        return (a * (1 - ux) + b * ux) * (1 - uy) + (cc * (1 - ux) + d * ux) * uy
    r, g = vn(cells), vn(cells)
    b = 0.65 * vn(cells) + 0.35 * vn(cells * 4)
    a = rng.random((size, size))
    img = np.stack([r, g, b, a], -1)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


class ChunkedInstances:
    """Static instance data bucketed into an XY grid of chunks.

    Rows are sorted by (chunk, tier); per frame ``gather`` frustum-tests chunk
    AABBs, picks a LOD band per chunk by distance and concatenates the
    visible slices front-to-back into one array per band."""

    def __init__(self, data: np.ndarray, centers: np.ndarray, radii: np.ndarray,
                 cell: float = 4.0, tiers: np.ndarray | None = None, margin: float = 0.4):
        n = len(data)
        self.n = n
        self.stride = data.shape[1] if data.ndim == 2 else 0
        tiers = np.zeros(n, np.int32) if tiers is None else tiers.astype(np.int32)
        self.n_tiers = int(tiers.max()) + 1 if n else 1
        if n == 0:
            self.data = data.astype(F32)
            self.lo = self.hi = np.zeros((0, 3))
            self.ranges = np.zeros((0, self.n_tiers, 2), np.int64)
            self.ctr = np.zeros((0, 3))
            return
        ij = np.floor(centers[:, :2] / cell).astype(np.int64)
        ij -= ij.min(0)
        cid = ij[:, 0] * (ij[:, 1].max() + 1) + ij[:, 1]
        order = np.lexsort((tiers, cid))
        self.data = np.ascontiguousarray(data[order].astype(F32))
        cid, tiers = cid[order], tiers[order]
        c, r = centers[order], radii[order]
        uniq, start = np.unique(cid, return_index=True)
        end = np.r_[start[1:], n]
        k = len(uniq)
        self.lo = np.empty((k, 3)); self.hi = np.empty((k, 3))
        self.ranges = np.zeros((k, self.n_tiers, 2), np.int64)
        for i, (s, e) in enumerate(zip(start, end)):
            self.lo[i] = (c[s:e] - r[s:e, None]).min(0) - margin
            self.hi[i] = (c[s:e] + r[s:e, None]).max(0) + margin
            t = tiers[s:e]
            for tier in range(self.n_tiers):
                idx = np.nonzero(t == tier)[0]
                if len(idx):
                    self.ranges[i, tier] = (s + idx[0], s + idx[-1] + 1)
                else:
                    self.ranges[i, tier] = (s, s)
        self.ctr = (self.lo + self.hi) * 0.5

    @property
    def n_chunks(self) -> int:
        return len(self.lo)

    def gather(self, planes, eye, band_edges, draw_dist, tier_dist=None, min_dist=0.0):
        """Return (list of arrays per band, n_visible_chunks). Chunks nearer than ``min_dist``
        are skipped (they are drawn by a finer LOD)."""
        nb = len(band_edges) + 1
        if self.n == 0:
            return [self.data[:0]] * nb, 0
        vis = aabbs_in_frustum(planes, self.lo, self.hi)
        d = np.linalg.norm(np.maximum(np.maximum(self.lo - eye, eye - self.hi), 0.0), axis=1)
        vis &= (d < draw_dist) & (d >= min_dist)
        idx = np.nonzero(vis)[0]
        idx = idx[np.argsort(d[idx])]
        band = np.searchsorted(np.asarray(band_edges), d[idx], side="right")
        out = []
        for b in range(nb):
            sl = []
            for ci in idx[band == b]:
                for tier in range(self.n_tiers):
                    if tier_dist is not None and tier > 0 and d[ci] > tier_dist[tier]:
                        continue
                    s, e = self.ranges[ci, tier]
                    if e > s:
                        sl.append(self.data[s:e])
            out.append(np.concatenate(sl) if sl else self.data[:0])
        return out, len(idx)


class DynBuffer:
    """Growable dynamic instance buffer + lazily built VAOs per program/mesh."""

    def __init__(self, ctx, stride_bytes: int, cap: int = 64):
        self.ctx = ctx
        self.stride = stride_bytes
        self.cap = max(cap, 1)
        self.buf = ctx.buffer(reserve=self.cap * stride_bytes, dynamic=True)
        self.n = 0
        self.vaos: dict = {}

    def upload(self, arr: np.ndarray) -> int:
        arr = np.ascontiguousarray(arr, F32)
        n = len(arr)
        if n > self.cap:
            while self.cap < n:
                self.cap *= 2
            self.buf.release()
            self.buf = self.ctx.buffer(reserve=self.cap * self.stride, dynamic=True)
            for v in self.vaos.values():
                v.release()
            self.vaos.clear()
        if n:
            self.buf.write(arr.tobytes())
        self.n = n
        return n

    def vao(self, key, prog, mesh_vbo, mesh_fmt, mesh_attrs, inst_fmt, inst_attrs, ibo=None):
        v = self.vaos.get(key)
        if v is None:
            content = [(self.buf, inst_fmt + "/i", *inst_attrs)]
            if mesh_vbo is not None:
                content.insert(0, (mesh_vbo, mesh_fmt, *mesh_attrs))
            v = self.ctx.vertex_array(prog, content, index_buffer=ibo, index_element_size=4)
            self.vaos[key] = v
        return v

    def release(self):
        for v in self.vaos.values():
            v.release()
        self.vaos.clear()
        self.buf.release()


class Renderer:
    """Owns all GL resources. Usage::

        r = Renderer(ctx, "medium")
        r.set_static(static_scene)
        stats = r.render(frame_scene, camera_state, (w, h), ctx.screen)
    """

    GEOM_PROGS = ("foliage", "bark", "fruit", "robot", "ground")

    def __init__(self, ctx: moderngl.Context, quality: str | Quality = "medium"):
        self.ctx = ctx
        self.env = Environment3D()
        self.static: StaticScene | None = None
        self.q: Quality = get_quality(quality) if isinstance(quality, str) else quality
        self.stats: dict = {}
        self.gpu_sync = False          # ctx.finish() per section for exact profiler timings
        self.fog_scale = 1.0           # map mode lowers the aerial haze (camera ~60 m up)
        self._fbo = None
        self._fbo_size = (0, 0)
        self._shadow = None
        self.shadow_mat = np.eye(4, dtype=F32)
        self._quad = ctx.buffer(meshes.quad_corners().tobytes())
        self._tri = ctx.buffer(np.array([[-1, -1], [3, -1], [-1, 3]], F32).tobytes())
        self._line_quad = ctx.buffer(np.array([[0, -1], [1, -1], [0, 1], [1, 1]], F32).tobytes())
        self._build_meshes()
        self._noise = ctx.texture((256, 256), 4, noise_texture(256, 16).tobytes())
        self._noise.build_mipmaps()
        self._noise.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self._noise.repeat_x = self._noise.repeat_y = True
        self.bufs = {
            "foliage": [DynBuffer(ctx, 24, 1024) for _ in range(3)],
            "bark": [DynBuffer(ctx, 32, 2048) for _ in range(2)],
            "fruit": DynBuffer(ctx, 32, 16384),
            "box": DynBuffer(ctx, 96, 256), "cylinder": DynBuffer(ctx, 96, 256),
            "sphere": DynBuffer(ctx, 96, 64),
            "sh_foliage": [DynBuffer(ctx, 24, 1024)], "sh_bark": [DynBuffer(ctx, 32, 2048)],
            "blob": DynBuffer(ctx, 32, 256), "halo": DynBuffer(ctx, 32, 16),
            "lines": DynBuffer(ctx, 48, 256), "points": DynBuffer(ctx, 36, 1024),
        }
        self._ground_vbo = None
        self.foliage_chunks = ChunkedInstances(np.zeros((0, 6), F32), np.zeros((0, 3)), np.zeros(0))
        self.cluster_chunks = None
        self.bark_chunks = ChunkedInstances(np.zeros((0, 8), F32), np.zeros((0, 3)), np.zeros(0))
        self.static_boxes = np.zeros((0, 24), F32)
        self.static_blobs = np.zeros((0, 8), F32)
        self.programs: dict = {}
        self.depth_programs: dict = {}
        self.set_quality(self.q)

    # ------------------------------------------------------------ resources
    def _build_meshes(self):
        ctx = self.ctx
        self.ico = {}
        for sd in range(4):
            v, i = meshes.icosphere(sd)
            self.ico[sd] = (ctx.buffer(v.tobytes()), ctx.buffer(i.tobytes()), len(i))
        self.prim_mesh = {}
        for name, (v, i) in (("box", meshes.box()), ("cylinder", meshes.cylinder(12)),
                             ("sphere", meshes.sphere_pn(1))):
            self.prim_mesh[name] = (ctx.buffer(v.tobytes()), ctx.buffer(i.tobytes()), len(i))
        self.caps = {}

    def _capsule_mesh(self, seg, rings):
        key = (seg, rings)
        if key not in self.caps:
            v, i = meshes.capsule(seg, rings)
            self.caps[key] = (self.ctx.buffer(v.tobytes()), self.ctx.buffer(i.tobytes()), len(i))
        return self.caps[key]

    def defines(self, depth=False) -> dict:
        q = self.q
        d = {"OCTAVES": q.ground_octaves, "LEAF_DETAIL": q.leaf_detail, "CLOUDS": q.clouds,
             "FXAA": q.fxaa}
        if q.shadow_map and not depth:
            d["SHADOWS"] = True
        if depth:
            d["DEPTH_PASS"] = True
        return d

    def set_quality(self, q: str | Quality) -> None:
        self.q = get_quality(q) if isinstance(q, str) else q
        for p in list(self.programs.values()) + list(self.depth_programs.values()):
            p.release()
        for group in self.bufs.values():
            for b in (group if isinstance(group, list) else [group]):
                for v in b.vaos.values():
                    v.release()
                b.vaos.clear()
        self._sky_vao = self._post_vao = self._ground_vao = None
        self._ground_depth_vao = None
        d = self.defines()
        self.programs = {n: shaderlib.build(self.ctx, n, d) for n in shaderlib.PROGRAMS
                         if n != "imgui"}
        self.programs["foliage_imp"] = shaderlib.build(self.ctx, "foliage", dict(d, IMPOSTOR=True))
        # far band: flat impostor depth (early-z) and single-octave leaves
        self.programs["foliage_far"] = shaderlib.build(
            self.ctx, "foliage", dict(d, IMPOSTOR=True, IMPOSTOR_FLAT=True, LEAF_DETAIL=False))
        self.programs["ground"] = shaderlib.build(self.ctx, "ground", dict(d, BAKED=True))
        self.programs["ground_bake"] = shaderlib.build(self.ctx, "ground", dict(d, BAKE=True))
        self.depth_programs = {}
        if self.q.shadow_map:
            dd = self.defines(depth=True)
            self.depth_programs = {n: shaderlib.build(self.ctx, n, dd)
                                   for n in ("foliage", "bark", "robot", "fruit")}
            self.depth_programs["foliage_imp"] = shaderlib.build(self.ctx, "foliage",
                                                                 dict(dd, IMPOSTOR=True))
            sz = self.q.shadow_map
            if self._shadow is None or self._shadow[0].size != (sz, sz):
                if self._shadow:
                    for o in self._shadow:
                        o.release()
                tex = self.ctx.depth_texture((sz, sz))
                tex.compare_func = "<="
                tex.repeat_x = tex.repeat_y = False
                tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                self._shadow = (tex, self.ctx.framebuffer(depth_attachment=tex))
        self._fbo_size = (0, 0)       # force re-create at new render scale
        if self.static is not None:
            self.set_static(self.static)

    def _ensure_fbo(self, size):
        w = max(16, int(size[0] * self.q.render_scale))
        h = max(16, int(size[1] * self.q.render_scale))
        if self._fbo_size == (w, h):
            return
        if self._fbo:
            for o in self._fbo:
                o.release()
        color = self.ctx.texture((w, h), 4)
        color.filter = (moderngl.LINEAR, moderngl.LINEAR)
        color.repeat_x = color.repeat_y = False
        depth = self.ctx.depth_renderbuffer((w, h))
        self._fbo = (color, depth, self.ctx.framebuffer([color], depth))
        self._fbo_size = (w, h)

    # ------------------------------------------------------------ static scene
    def set_static(self, s: StaticScene) -> None:
        self.static = s
        n = len(s.sphere_radius)
        rng = np.random.default_rng(7)
        fol = np.zeros((n, 6), F32)
        fol[:, :3] = s.sphere_center
        fol[:, 3] = s.sphere_radius
        fol[:, 4] = s.sphere_density
        fol[:, 5] = rng.random(n) * 100.0
        self.foliage_chunks = ChunkedInstances(fol, s.sphere_center, s.sphere_radius)
        # canopy LOD: ~6 member spheres per cluster impostor beyond the near band
        cl = foliage_clusters(s.sphere_center, s.sphere_radius, s.sphere_density, s.sphere_owner)
        self.cluster_chunks = ChunkedInstances(cl, cl[:, :3], cl[:, 3]) if len(cl) else None
        c = len(s.capsule_radius)
        bark = np.zeros((c, 8), F32)
        bark[:, :3] = s.capsule_p0
        bark[:, 3] = s.capsule_radius
        bark[:, 4:7] = s.capsule_p1
        bark[:, 7] = rng.random(c)
        mid = (s.capsule_p0 + s.capsule_p1) * 0.5
        half = np.linalg.norm(s.capsule_p1 - s.capsule_p0, axis=1) * 0.5 + s.capsule_radius
        tiers = (s.capsule_radius < 0.025).astype(np.int32)
        self.bark_chunks = ChunkedInstances(bark, mid, half, tiers=tiers)
        self.static_boxes = box_instances(s.box_lo, s.box_hi, s.box_color) if len(s.box_lo) \
            else np.zeros((0, 24), F32)
        # soft canopy shadow / AO blobs under every tree, offset away from the sun
        nt = len(s.tree_pos)
        sun = np.asarray(self.env.sun_dir, float)
        sun = sun / np.linalg.norm(sun)
        blobs = np.zeros((nt, 8), F32)
        if nt:
            k = 0.35 if self.q.shadow_map else 1.0
            off = -sun[:2] / max(sun[2], 0.3) * (s.tree_height[:, None] * 0.45) * k
            blobs[:, 0:2] = s.tree_pos[:, :2] + off
            blobs[:, 2] = s.tree_canopy * (1.25 + 0.3 * k)
            blobs[:, 3] = s.tree_canopy * 1.1
            blobs[:, 4] = 0.30 if self.q.shadow_map else 0.55
            blobs[:, 5] = math.atan2(off[0, 1], off[0, 0]) if nt else 0.0
            blobs[:, 6] = s.tree_pos[:, 2]
        self.static_blobs = blobs
        # ground: big quad around the field (fog hides the edge)
        x0, x1, y0, y1 = s.bounds
        cx, cy, R = (x0 + x1) / 2, (y0 + y1) / 2, 600.0
        g = np.array([[cx - R, cy - R], [cx + R, cy - R], [cx - R, cy + R], [cx + R, cy + R]], F32)
        if self._ground_vbo is not None:
            self._ground_vbo.release()
        self._ground_vbo = self.ctx.buffer(g.tobytes())
        self._ground_vao = None
        self._ground_depth_vao = None
        self._bake_ground()

    def _bake_ground(self) -> None:
        """Render the static ground albedo (rows, lanes, fbm) into a mipmapped texture covering
        the field + margin (<= ~4 cm/texel, max 2048 px); the per-frame ground shader then does
        one texture fetch instead of looping over every lane and row per pixel."""
        s = self.static
        x0, x1, y0, y1 = s.bounds
        m = 12.0
        rect = (x0 - m, y0 - m, x1 + m, y1 + m)
        sx, sy = rect[2] - rect[0], rect[3] - rect[1]
        texel = max(sx, sy) / 2048.0
        texel = max(texel, 0.04)
        size = (max(64, int(math.ceil(sx / texel))), max(64, int(math.ceil(sy / texel))))
        if getattr(self, "_ground_tex", None) is not None:
            self._ground_tex.release()
        tex = self.ctx.texture(size, 4)
        fbo = self.ctx.framebuffer([tex])
        quad = self.ctx.buffer(np.array([[rect[0], rect[1]], [rect[2], rect[1]], [rect[0], rect[3]],
                                         [rect[2], rect[3]]], F32).tobytes())
        prog = self.programs["ground_bake"]
        self._apply(prog, self._common_uniforms(
            CameraState(np.eye(4), np.eye(4), np.zeros(3), np.zeros(3)), 0.0, np.eye(4, dtype=F32)))
        self._apply(prog, self._ground_uniforms())
        self._apply(prog, {"u_bake_rect": tuple(map(float, rect))})
        vao = self.ctx.vertex_array(prog, [(quad, "2f", "in_pos")])
        self._noise.use(6)
        fbo.use()
        self.ctx.viewport = (0, 0, *size)
        self.ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND | moderngl.CULL_FACE)
        vao.render(moderngl.TRIANGLE_STRIP)
        vao.release(); quad.release(); fbo.release()
        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        tex.repeat_x = tex.repeat_y = False
        self._ground_tex = tex
        self._ground_rect = rect

    # ------------------------------------------------------------ uniforms
    def _common_uniforms(self, cam: CameraState, t: float, viewproj) -> dict:
        e = self.env
        sun = np.asarray(e.sun_dir, float)
        sun /= np.linalg.norm(sun)
        inv_view = np.linalg.inv(cam.view.astype(np.float64))
        u = {
            "u_viewproj": viewproj.T.astype(F32).tobytes(),
            "u_cam_pos": tuple(float(x) for x in cam.eye),
            "u_cam_right": tuple(float(x) for x in inv_view[:3, 0]),
            "u_cam_up": tuple(float(x) for x in inv_view[:3, 1]),
            "u_time": float(t),
            "u_sun_dir": tuple(sun),
            "u_sun_col": e.sun_col, "u_sky_zenith": e.sky_zenith, "u_sky_horizon": e.sky_horizon,
            "u_ground_bounce": e.ground_bounce,
            "u_fog_density": float(self.q.fog_density * self.fog_scale),
            "u_wind": tuple(e.wind), "u_exposure": float(e.exposure),
            "u_ground_z": float(self.static.ground_z if self.static else 0.0),
            "u_noise": 6,
        }
        if self.q.shadow_map:
            u["u_shadow_mat"] = self.shadow_mat.T.astype(F32).tobytes()
            u["u_shadow_tex"] = 5
        return u

    def _apply(self, prog, uni):
        shaderlib.set_uniforms(prog, uni)

    def _sync(self, name, t0):
        if self.gpu_sync:
            self.ctx.finish()
        t1 = time.perf_counter()
        self.stats["ms_" + name] = self.stats.get("ms_" + name, 0.0) + (t1 - t0) * 1000.0
        return t1

    # ------------------------------------------------------------ drawing helpers
    def _draw_foliage(self, progs, bufs, bands, lods, uni, tag):
        """lods[b] >= 0: icosphere subdivision for band b; -1: sphere impostors."""
        tris = 0
        for b, arr in enumerate(bands):
            buf = bufs[b]
            n = buf.upload(arr)
            if n == 0:
                continue
            sd = lods[min(b, len(lods) - 1)]
            if sd < 0:
                far = b >= self.q.flat_band and "foliage_far" in progs
                prog = progs["foliage_far" if far else "foliage_imp"]
                self._apply(prog, uni)
                vao = buf.vao((tag, "far" if far else "imp"), prog, self._quad, "2f", ["in_corner"], "4f 2f",
                              ["in_sphere", "in_info"])
                vao.render(moderngl.TRIANGLE_STRIP, instances=n)
                tris += 2 * n
                continue
            prog = progs["foliage"]
            self._apply(prog, uni)
            vbo, ibo, ni = self.ico[sd]
            vao = buf.vao((tag, sd), prog, vbo, "3f", ["in_pos"], "4f 2f",
                          ["in_sphere", "in_info"], ibo)
            vao.render(moderngl.TRIANGLES, instances=n)
            tris += n * ni // 3
        return tris

    def _draw_bark(self, prog, bufs, bands, lods, uni, tag):
        self._apply(prog, uni)
        tris = 0
        for b, arr in enumerate(bands):
            buf = bufs[b]
            n = buf.upload(arr)
            if n == 0:
                continue
            seg, rings = lods[min(b, len(lods) - 1)]
            vbo, ibo, ni = self._capsule_mesh(seg, rings)
            vao = buf.vao((tag, seg, rings), prog, vbo, "3f 1f 1f",
                          ["in_off", "in_t", "in_u"], "4f 4f", ["in_p0r", "in_p1s"], ibo)
            vao.render(moderngl.TRIANGLES, instances=n)
            tris += n * ni // 3
        return tris

    def _upload_prims(self, prims):
        for typ in ("box", "cylinder", "sphere"):
            arr = prims.get(typ)
            if typ == "box" and len(self.static_boxes):
                arr = self.static_boxes if arr is None else np.concatenate([arr, self.static_boxes])
            self.bufs[typ].upload(arr if arr is not None else np.zeros((0, 24), F32))

    def _draw_prims(self, prog, uni, tag):
        self._apply(prog, uni)
        tris = 0
        for typ in ("box", "cylinder", "sphere"):
            buf = self.bufs[typ]
            if buf.n == 0:
                continue
            vbo, ibo, ni = self.prim_mesh[typ]
            vao = buf.vao((tag, typ), prog, vbo, "3f 3f", ["in_pos", "in_normal"],
                          "4f 4f 4f 4f 4f 4f",
                          ["in_m0", "in_m1", "in_m2", "in_m3", "in_color", "in_mat"], ibo)
            vao.render(moderngl.TRIANGLES, instances=buf.n)
            tris += buf.n * ni // 3
        return tris

    def _draw_fruit(self, prog, uni, tag):
        buf = self.bufs["fruit"]
        if buf.n == 0:
            return 0
        self._apply(prog, uni)
        vao = buf.vao((tag,), prog, self._quad, "2f", ["in_corner"], "4f 4f",
                      ["in_pr", "in_info"])
        vao.render(moderngl.TRIANGLE_STRIP, instances=buf.n)
        return buf.n * 2

    def fruit_instances(self, fr: FrameScene, planes, eye) -> np.ndarray:
        if fr.fruit_pos is None or len(fr.fruit_pos) == 0:
            return np.zeros((0, 8), F32)
        pos = np.asarray(fr.fruit_pos)
        n = len(pos)
        state = np.asarray(fr.fruit_state) if fr.fruit_state is not None else np.zeros(n, np.int8)
        rad = np.asarray(fr.fruit_radius) if fr.fruit_radius is not None else np.full(n, 0.04)
        keep = state != 3                                        # IN_BIN: shown as bin fill
        d2 = np.einsum("ij,ij->i", pos - eye, pos - eye)
        keep &= (d2 < self.q.fruit_dist ** 2) | ((state == 1) | (state == 2))
        idx = np.nonzero(keep)[0]
        if len(idx):
            idx = idx[spheres_in_frustum(planes, pos[idx], rad[idx] + 0.15)]
        out = np.empty((len(idx), 8), F32)
        out[:, :3] = pos[idx]
        out[:, 3] = rad[idx]
        out[:, 4] = fr.fruit_ripeness[idx] if fr.fruit_ripeness is not None else 0.8
        out[:, 5] = state[idx]
        out[:, 6] = fr.fruit_bruise[idx] if fr.fruit_bruise is not None else 0.0
        out[:, 7] = (idx % 97) * 0.173
        return out

    # ------------------------------------------------------------ shadow map
    def _render_shadow(self, focus, t):
        tex, fbo = self._shadow
        sun = np.asarray(self.env.sun_dir, float)
        sun /= np.linalg.norm(sun)
        ext = 30.0
        focus = np.asarray(focus, float)
        # texel snapping to avoid shimmering while the camera moves
        texel = 2 * ext / self.q.shadow_map
        lv = look_at(focus + sun * 80.0, focus, (0, 0, 1))
        fp = lv[:3, :3] @ focus
        snap = np.floor(fp[:2] / texel) * texel - fp[:2]
        lp = ortho(-ext - snap[0], ext - snap[0], -ext - snap[1], ext - snap[1], 1.0, 200.0)
        light_vp = (lp @ lv).astype(F32)
        self.shadow_mat = light_vp
        self._noise.use(6)
        fbo.use()
        fbo.clear(depth=1.0)
        ctx = self.ctx
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE | moderngl.BLEND)
        uni = self._common_uniforms(CameraState(lv, lp, focus + sun * 80, focus), t, light_vp)
        planes = frustum_planes(light_vp)
        dp = self.depth_programs
        fb, _ = self.foliage_chunks.gather(planes, focus, [], 1e9)
        self._draw_foliage(dp, self.bufs["sh_foliage"], fb, (-1,), uni, "shfol")
        bb, _ = self.bark_chunks.gather(planes, focus, [], 1e9, tier_dist=[1e9, 0.0])
        self._draw_bark(dp["bark"], self.bufs["sh_bark"], bb, (self.q.capsule_lod[1],), uni, "shbark")
        self._draw_prims(dp["robot"], uni, "shprim")
        self._draw_fruit(dp["fruit"], uni, "shfruit")

    # ------------------------------------------------------------ main entry
    def can_composite_ui(self, target=None) -> bool:
        """True if render() will run the post pass (which can composite a cached UI texture)."""
        return not (self.q.render_scale >= 0.999 and not self.q.fxaa
                    and (target is None or target is self.ctx.screen))

    def render(self, fr: FrameScene, cam: CameraState, size, target=None, ui_tex=None) -> dict:
        """Render one frame into ``target`` (framebuffer, default ctx.screen)
        covering ``size`` (w, h) pixels. ``ui_tex``: premultiplied RGBA texture of the
        dashboard, composited in the post pass. Returns stats (counts, ms per section)."""
        ctx = self.ctx
        t0 = time.perf_counter()
        self.stats = {"tris": 0}
        st = self.stats
        if target is None:
            target = ctx.screen
        # direct mode: no offscreen target / post pass (saves a full-screen pass
        # and a pipeline flush on llvmpipe) when no upscale/FXAA is needed
        direct = (self.q.render_scale >= 0.999 and not self.q.fxaa and target is ctx.screen)
        if direct:
            color, fbo = None, target
            w, h = int(size[0]), int(size[1])
        else:
            self._ensure_fbo(size)
            color, depth, fbo = self._fbo
            w, h = self._fbo_size
        vp = cam.viewproj
        planes = frustum_planes(vp)
        eye = np.asarray(cam.eye, float)
        uni = self._common_uniforms(cam, fr.t, vp)
        uni["u_viewport"] = (float(w), float(h))
        uni["u_near"] = float(cam.near)
        uni["u_inv_viewproj"] = np.linalg.inv(vp.astype(np.float64)).T.astype(F32).tobytes()
        uni["u_halo_color"] = (0.25, 0.85, 1.0)
        uni["u_px_size"] = float(2.0 * math.tan(math.radians(cam.fov) * 0.5) / h)
        q = self.q

        # --- CPU culling / LOD
        if self.cluster_chunks is not None and q.foliage_lod[1] < 0:
            # near + mid bands: every leaf sphere; far band: cluster impostors (1 m overlap so
            # there are no holes at the boundary). Mid-range clusters looked like smooth balls.
            near_mid, n0 = self.foliage_chunks.gather(planes, eye, [q.lod_dist[0]], q.lod_dist[1])
            far, n1 = self.cluster_chunks.gather(planes, eye, [], q.draw_dist,
                                                 min_dist=max(q.lod_dist[1] - 1.0, 0.0))
            fbands, st["chunks_foliage"] = near_mid + far, n0 + n1
        else:
            fbands, st["chunks_foliage"] = self.foliage_chunks.gather(planes, eye, q.lod_dist, q.draw_dist)
        bbands, st["chunks_bark"] = self.bark_chunks.gather(
            planes, eye, [q.lod_dist[0]], q.draw_dist, tier_dist=[1e9, q.twig_dist])
        fruit = self.fruit_instances(fr, planes, eye)
        prims = dict(fr.prims)
        st["inst_foliage"] = int(sum(len(b) for b in fbands))
        st["inst_bark"] = int(sum(len(b) for b in bbands))
        st["inst_fruit"] = len(fruit)
        st["inst_prims"] = int(sum(len(v) for v in prims.values())) + len(self.static_boxes)
        t = self._sync("cull", t0)

        # --- uploads + shadow map
        self.bufs["fruit"].upload(fruit)
        self._upload_prims(prims)
        if q.shadow_map:
            focus = fr.focus if fr.focus is not None else cam.target
            self._render_shadow(focus, fr.t)
            uni["u_shadow_mat"] = self.shadow_mat.T.astype(F32).tobytes()
            self._shadow[0].use(5)
            t = self._sync("shadow", t)

        # --- opaque scene, front-to-back-ish
        self._noise.use(6)
        fbo.use()
        ctx.viewport = (0, 0, w, h)
        fbo.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND | moderngl.CULL_FACE)
        ctx.depth_func = "<"
        P = self.programs
        st["tris"] += self._draw_prims(P["robot"], uni, "prim")
        t = self._sync("robots", t)
        ctx.enable(moderngl.CULL_FACE)
        st["tris"] += self._draw_bark(P["bark"], self.bufs["bark"], bbands, q.capsule_lod, uni, "bark")
        t = self._sync("bark", t)
        st["tris"] += self._draw_foliage(P, self.bufs["foliage"], fbands, q.foliage_lod,
                                         uni, "fol")
        t = self._sync("foliage", t)
        ctx.disable(moderngl.CULL_FACE)
        st["tris"] += self._draw_fruit(P["fruit"], uni, "fruit")
        t = self._sync("fruit", t)
        # ground
        gp = self.programs["ground"]
        self._apply(gp, uni)
        self._ground_tex.use(4)
        self._apply(gp, {"u_ground_tex": 4, "u_bake_rect": tuple(map(float, self._ground_rect)),
                         "u_field": tuple(map(float, self.static.field_rect))})
        if self._ground_vao is None:
            self._ground_vao = ctx.vertex_array(gp, [(self._ground_vbo, "2f", "in_pos")])
        self._ground_vao.render(moderngl.TRIANGLE_STRIP)
        t = self._sync("ground", t)
        # decals: blob shadows (multiply) + halos (additive)
        ctx.enable(moderngl.BLEND)
        ctx.depth_mask = False
        ctx.depth_func = "<="
        blobs = fr.blobs if len(fr.blobs) else np.zeros((0, 8), F32)
        allb = np.concatenate([self.static_blobs, blobs[blobs[:, 7] < 0.5]]) if len(blobs) \
            else self.static_blobs
        halos = blobs[blobs[:, 7] >= 0.5] if len(blobs) else blobs
        bp = self.programs["blob"]
        self._apply(bp, uni)
        for name, arr, func in (("blob", allb, (moderngl.DST_COLOR, moderngl.ZERO)),
                                ("halo", halos, (moderngl.ONE, moderngl.ONE))):
            buf = self.bufs[name]
            n = buf.upload(arr)
            if n:
                ctx.blend_func = func
                vao = buf.vao(("blob",), bp, self._quad, "2f", ["in_corner"], "4f 4f",
                              ["in_blob", "in_style"])
                vao.render(moderngl.TRIANGLE_STRIP, instances=n)
        ctx.blend_func = moderngl.DEFAULT_BLENDING
        ctx.disable(moderngl.BLEND)
        ctx.depth_mask = True
        # sky last: only uncovered pixels (depth == 1)
        sp = self.programs["sky"]
        self._apply(sp, uni)
        if self._sky_vao is None:
            self._sky_vao = ctx.vertex_array(sp, [(self._tri, "2f", "in_pos")])
        self._sky_vao.render(moderngl.TRIANGLES)
        ctx.depth_func = "<"
        t = self._sync("sky", t)
        # overlays (no depth test, alpha blended)
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.DEFAULT_BLENDING
        if len(fr.lines):
            lp = self.programs["lines"]
            self._apply(lp, uni)
            buf = self.bufs["lines"]
            n = buf.upload(fr.lines)
            vao = buf.vao(("lines",), lp, self._line_quad, "2f", ["in_corner"], "4f 4f 4f",
                          ["in_p0w", "in_p1d", "in_color"])
            vao.render(moderngl.TRIANGLE_STRIP, instances=n)
        if len(fr.points):
            pp = self.programs["points"]
            self._apply(pp, uni)
            buf = self.bufs["points"]
            n = buf.upload(fr.points)
            vao = buf.vao(("points",), pp, self._quad, "2f", ["in_corner"], "4f 4f 1f",
                          ["in_ps", "in_color", "in_shape"])
            vao.render(moderngl.TRIANGLE_STRIP, instances=n)
        ctx.disable(moderngl.BLEND)
        t = self._sync("overlay", t)
        # --- post: upscale + FXAA + vignette
        st["internal_res"] = (w, h)
        if direct:
            st["ms_render_cpu"] = (time.perf_counter() - t0) * 1000.0
            return st
        target.use()
        ctx.viewport = (0, 0, int(size[0]), int(size[1]))
        pp = self.programs["post"]
        color.use(0)
        if ui_tex is not None:
            ui_tex.use(1)
        self._apply(pp, {"u_tex": 0, "u_ui": 1, "u_has_ui": 1.0 if ui_tex is not None else 0.0,
                         "u_vignette": float(self.env.vignette)})
        if self._post_vao is None:
            self._post_vao = ctx.vertex_array(pp, [(self._tri, "2f", "in_pos")])
        self._post_vao.render(moderngl.TRIANGLES)
        self._sync("post", t)
        st["internal_res"] = (w, h)
        st["ms_render_cpu"] = (time.perf_counter() - t0) * 1000.0
        return st

    def _ground_uniforms(self) -> dict:
        s = self.static
        lanes = np.zeros((24, 4), F32)
        lw = np.zeros(24, F32)
        rows = np.zeros((24, 4), F32)
        nl = nr = 0
        rect = (-1e4, -1e4, 1e4, 1e4)
        if s is not None:
            nl = len(s.lanes)
            for i, l in enumerate(s.lanes):
                lanes[i] = l[:4]
                lw[i] = l[4]
            nr = len(s.rows)
            for i, r in enumerate(s.rows):
                rows[i] = r
            rect = s.field_rect
        return {"u_lanes": lanes.tobytes(), "u_lane_w": lw.tobytes(), "u_n_lanes": nl,
                "u_rows": rows.tobytes(), "u_n_rows": nr,
                "u_row_w": float(s.row_width if s else 1.0), "u_field": tuple(map(float, rect))}

    def read_pixels(self, size, target=None) -> np.ndarray:
        """(H,W,3) uint8 top-down image of ``target`` (default screen)."""
        fb = target or self.ctx.screen
        data = fb.read(viewport=(0, 0, int(size[0]), int(size[1])), components=3)
        img = np.frombuffer(data, np.uint8).reshape(int(size[1]), int(size[0]), 3)
        return img[::-1].copy()

    def release(self):
        for p in list(self.programs.values()) + list(self.depth_programs.values()):
            p.release()
        for group in self.bufs.values():
            for b in (group if isinstance(group, list) else [group]):
                b.release()
