"""Render quality presets.

Tuned for llvmpipe (software GL, 8 ARM cores) at 1280x720:
  low    >= 50 FPS  (render scale 0.45, bilinear upscale, impostor foliage, coarse LOD)
  medium >= 30 FPS  (render scale 0.6, impostor foliage beyond 10 m, clouds)
  high   best looks  (full res, FXAA, shadow map, fine LOD, clouds)
See docs/teams/gui.md for measured numbers (scripts/bench_gui.py).
"""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Quality:
    name: str
    render_scale: float          # internal resolution multiplier (upscaled in post)
    fxaa: bool
    msaa: int                    # 0/1 = off; >1 = MSAA samples (alpha-to-coverage foliage)
    shadow_map: int              # 0 = blob shadows only, else shadow map size
    foliage_lod: tuple           # icosphere subdiv per LOD band (near, mid, far)
    lod_dist: tuple              # band boundaries (m): near < d0 <= mid < d1 <= far
    draw_dist: float             # foliage / bark chunk cull distance (m)
    fruit_dist: float            # fruit impostor cull distance (m)
    twig_dist: float             # thin branches (r < 2.5 cm) culled beyond this (m)
    capsule_lod: tuple           # (segments, cap_rings) near, far
    ground_octaves: int          # fbm octaves in ground shader
    clouds: bool
    fog_density: float
    leaf_detail: bool            # high-frequency leaf cutout pattern
    flat_band: int = 2           # impostor bands >= this skip gl_FragDepth (early-z, cheaper)

    def with_(self, **kw) -> "Quality":
        return replace(self, **kw)


PRESETS: dict[str, Quality] = {
    "low": Quality("low", render_scale=0.45, fxaa=False, msaa=0, shadow_map=0,
                   foliage_lod=(0, -1, -1), lod_dist=(8.0, 25.0), draw_dist=70.0,
                   fruit_dist=25.0, twig_dist=6.0, capsule_lod=((5, 0), (4, 0)),
                   ground_octaves=1, clouds=False, fog_density=0.006, leaf_detail=False, flat_band=1),
    "medium": Quality("medium", render_scale=0.6, fxaa=False, msaa=0, shadow_map=0,
                      foliage_lod=(1, -1, -1), lod_dist=(10.0, 30.0), draw_dist=95.0,
                      fruit_dist=40.0, twig_dist=12.0, capsule_lod=((6, 0), (4, 0)),
                      ground_octaves=2, clouds=True, fog_density=0.0045, leaf_detail=True, flat_band=2),
    "high": Quality("high", render_scale=1.0, fxaa=True, msaa=0, shadow_map=1024,
                    foliage_lod=(2, 1, -1), lod_dist=(14.0, 35.0), draw_dist=140.0,
                    fruit_dist=70.0, twig_dist=30.0, capsule_lod=((8, 1), (6, 0)),
                    ground_octaves=3, clouds=True, fog_density=0.0035, leaf_detail=True, flat_band=3),
}


def get(name: str) -> Quality:
    try:
        return PRESETS[name]
    except KeyError:
        raise KeyError(f"unknown quality preset {name!r}; choose from {list(PRESETS)}") from None
