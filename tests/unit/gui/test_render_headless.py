"""Headless rendering of the REAL Simulation (small_test): pixel statistics of the image, renderer
instance counts, culling, LOD, the cached dashboard and the screenshot CLI."""
import math
import os

import numpy as np
import pytest

CFG = "configs/scenarios/small_test.yaml"
W, H = 640, 360


@pytest.fixture(scope="module")
def app():
    from agsim.gui.app import App, headless_context, load_sim
    sim, note = load_sim(CFG)
    assert note.startswith("Simulation("), note           # real sim, not the demo fallback
    for _ in range(200):
        sim.step()
    ctx, fbo = headless_context(W, H)
    a = App(sim, ctx, (W, H), "medium", ui=False, threaded=False, target=fbo)
    a.runner.paused = True
    yield a
    a.close()


def _look(app, yaw_deg, pitch_deg, dist, target=None, fov=50.0):
    c = app.camera
    c.mode = "orbit"
    c.yaw, c.pitch, c.dist, c.fov = math.radians(yaw_deg), math.radians(pitch_deg), dist, fov
    if target is not None:
        c.target = np.asarray(target, float)
    c._eye = None                                           # snap, no easing
    app.frame(1 / 30)
    return app.read_frame().astype(np.float32)


def test_pixel_statistics_sky_ground_fruit(app):
    s = app.static
    ctr = s.center + (0, 0, 1.5)
    img = _look(app, -120, 6, s.extent * 0.6, ctr)
    assert img.shape == (H, W, 3)
    top = img[: H // 8].reshape(-1, 3)
    # bluish sky at the top of a low-angle view
    assert top[:, 2].mean() > top[:, 0].mean() + 10, top.mean(0)
    assert top.mean() > 90                                   # daylight, not black
    # nothing is pure black (no missing geometry / NaNs); ground is visible and lit
    assert (img.sum(-1) < 6).mean() < 0.002
    bottom = img[-H // 6:].reshape(-1, 3)
    assert bottom.mean() > 40
    # whole image has real content (not a flat clear colour)
    assert img.std() > 20


def test_fruit_pixels_present(app):
    snap = app.runner.snapshot()
    pos = np.asarray(snap["fruit"]["pos"])
    tgt = pos[np.argmin(np.linalg.norm(pos - pos.mean(0), axis=1))]
    img = _look(app, -100, 15, 4.0, tgt, fov=45)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    fruit = (r > g * 1.35) & (r > b * 1.6) & (r > 90)        # red / orange apples
    assert fruit.sum() > 40, fruit.sum()
    assert app.renderer.stats["inst_fruit"] > 10


def test_instance_counts_and_culling(app):
    s = app.static
    _look(app, -125, 28, s.extent * 0.55, s.center + (0, 0, 1))
    st = dict(app.renderer.stats)
    assert st["inst_foliage"] > 50 and st["inst_bark"] > 50 and st["inst_fruit"] > 50
    assert st["inst_prims"] > 10                             # robot primitives + bins
    assert 0 < st["tris"] < 300_000
    # looking straight away from the orchard: frustum culling removes the canopy
    away = s.center + np.array([0.0, 0.0, 1.0])
    c = app.camera
    c.target = away + np.array([-200.0, 0.0, 0.0])
    c.yaw, c.pitch, c.dist = 0.0, math.radians(5), 205.0       # eye near the centre, looking -x far away
    c._eye = None
    app.frame(1 / 30)
    assert app.renderer.stats["inst_foliage"] < st["inst_foliage"] * 0.5


def test_quality_presets_and_lod(app):
    from agsim.gui.quality import PRESETS
    s = app.static
    counts = {}
    for name in PRESETS:
        app.set_quality(name)
        _look(app, -125, 28, s.extent * 0.55, s.center + (0, 0, 1))
        counts[name] = app.renderer.stats["tris"]
        assert app.renderer.stats["internal_res"][0] == max(16, int(W * PRESETS[name].render_scale))
    assert counts["low"] < counts["medium"] < counts["high"], counts
    # canopy cluster LOD has far fewer instances than leaf spheres
    assert app.renderer.cluster_chunks is not None
    assert app.renderer.cluster_chunks.n < app.renderer.foliage_chunks.n / 3
    app.set_quality("medium")


def test_ground_bake_texture(app):
    r = app.renderer
    tex = r._ground_tex
    assert tex.size[0] >= 64 and tex.size[1] >= 64
    data = np.frombuffer(tex.read(), np.uint8).reshape(tex.size[1], tex.size[0], 4)
    assert data[..., :3].mean() > 60 and data[..., 1].mean() > data[..., 2].mean()   # greenish


def test_dashboard_cached_and_drawn(app):
    """With the UI on, the dashboard is rasterised into the cache texture only every ui_period."""
    app.ui = True
    app.ui_period = 0.1
    n0 = app.ui_redraws
    for _ in range(12):
        app.frame(1 / 60)                                    # 0.2 s
    assert 1 <= app.ui_redraws - n0 <= 4
    img = app.read_frame().astype(np.float32)
    app.ui = False
    app.frame(1 / 60)
    bare = app.read_frame().astype(np.float32)
    # the fleet panel (left) and top bar are composited over the 3D view
    assert np.abs(img[60:300, 10:150] - bare[60:300, 10:150]).mean() > 15
    assert np.abs(img[:30] - bare[:30]).mean() > 15


def test_map_mode_top_down(app):
    app.set_camera_mode("map")
    app.camera._eye = None
    app.frame(1 / 30)
    st = app.cam_state
    assert st.eye[2] - st.target[2] > 10 and np.linalg.norm(st.eye[:2] - st.target[:2]) < 0.1
    app.set_camera_mode("orbit")


def test_screenshot_cli(tmp_path):
    from agsim.gui.app import main
    out = tmp_path / "shot.png"
    assert main(["--cfg", CFG, "--screenshot", str(out), "--frames", "3", "--width", "480",
                 "--height", "270", "--quality", "low"]) == 0
    from PIL import Image
    im = Image.open(out)
    assert im.size == (480, 270) and os.path.getsize(out) > 20_000
