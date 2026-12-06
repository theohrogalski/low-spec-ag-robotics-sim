#!/usr/bin/env python
"""Regenerate the GUI screenshots in docs/screenshots/ (headless, standalone GL).

    python scripts/gui_screenshots.py              # DemoScene
    python scripts/gui_screenshots.py --cfg configs/scenarios/orchard_default.yaml --warmup 20
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agsim.gui.app import SHOT_DIR, load_sim, run_headless  # noqa: E402


def cam(yaw, pitch, dist, target=None, mode=None, select=-1):
    def setup(app):
        c = app.camera
        if target is not None:
            c.target = app.static.center + target
        c.yaw, c.pitch, c.dist = math.radians(yaw), math.radians(pitch), dist
        if select >= 0:
            app.select(select)
        if mode:
            app.set_camera_mode(mode)
        c._eye = None
    return setup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=None)
    ap.add_argument("--warmup", type=float, default=75.0)
    ap.add_argument("--out", default=SHOT_DIR)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    shots = {
        # name: (quality, ui, setup, select)
        "gui_dashboard_medium": ("medium", True, cam(-120, 24, 24, (0, 0, 1.0)), 4),
        "preset_low": ("low", False, cam(-125, 22, 26, (0, 0, 1.0)), -1),
        "preset_medium": ("medium", False, cam(-125, 22, 26, (0, 0, 1.0)), -1),
        "preset_high": ("high", False, cam(-125, 22, 26, (0, 0, 1.0)), -1),
        "hero_high": ("high", False, cam(-150, 9, 13, (-6, -6, 1.6)), -1),
        "follow_harvester_high": ("high", False, None, 4),
        "map_topdown": ("medium", True, cam(0, 89, 30, mode="map"), -1),
        "fpv_drone": ("medium", True, None, 2),
        "sensors_panel": ("medium", True, cam(-120, 30, 14, (0, 0, 1.0)), 2),
    }
    for name, (q, ui, setup, sel) in shots.items():
        if a.only and a.only not in name:
            continue
        sim, note = load_sim(a.cfg, demo=a.cfg is None)
        mode = {"follow_harvester_high": "follow", "fpv_drone": "fpv"}.get(name)

        def full_setup(app, setup=setup, sel=sel, mode=mode, name=name):
            if setup:
                setup(app)
            if sel >= 0:
                app.select(sel)
            if mode:
                app.set_camera_mode(mode)
            if name == "sensors_panel":
                app.dashboard.tab_request = "Sensors"
            if name == "gui_dashboard_medium":
                app.dashboard.tab_request = "Metrics"
            app.camera._eye = None
        path = run_headless(sim, os.path.join(a.out, name + ".png"), frames=6, quality=q, ui=ui,
                            setup=full_setup, prewarm=a.warmup)
        print(path, os.path.getsize(path) // 1024, "KiB", flush=True)


if __name__ == "__main__":
    main()
