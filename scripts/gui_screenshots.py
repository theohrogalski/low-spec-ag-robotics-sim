#!/usr/bin/env python
"""Regenerate the presentation screenshots in docs/screenshots/ from the REAL Simulation
(headless standalone GL, llvmpipe is fine). Each PNG is 1600x900 (16:9) and < 2 MB.

    python scripts/gui_screenshots.py                      # all shots, orchard_default
    python scripts/gui_screenshots.py --only closeup       # one shot
    python scripts/gui_screenshots.py --cfg configs/scenarios/small_test.yaml --size 960x540

Shots: hero_orchard, closeup_arm_drone, dashboard, map_mode, sensor_view, preset_{low,medium,high}.
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ.setdefault("LP_NUM_THREADS", "4")

from agsim.gui.app import SHOT_DIR, App, headless_context, load_sim  # noqa: E402

CLEAN = ("belief", "belief_confirmed", "tasks", "paths", "frustums", "lidar", "labels")


def make_app(cfg, size, quality, ui, warmup, seed=None):
    sim, note = load_sim(cfg, seed=seed)
    ctx, fbo = headless_context(*size)
    app = App(sim, ctx, size, quality, ui=ui, threaded=False, target=fbo)
    app.ui_period = 0.0
    if warmup > 0:
        app.prewarm(warmup)
    app.runner.paused = True
    return app, note


def orbit(app, yaw, pitch, dist, target, fov=50.0):
    c = app.camera
    c.mode = "orbit"
    c.target = np.asarray(target, float)
    c.yaw, c.pitch, c.dist, c.fov = math.radians(yaw), math.radians(pitch), dist, fov
    c._eye = None


def clean(app):
    for k in CLEAN:
        setattr(app.flags, k, False)


def render(app, path, frames=4):
    for _ in range(frames):
        app.frame(1 / 30)
    app.screenshot(path)
    kb = os.path.getsize(path) // 1024
    assert kb < 2048, f"{path} is {kb} KiB"
    return kb


def robots(app):
    return {r["id"]: r for r in (app.runner.snapshot() or {}).get("robots", [])}


# ------------------------------------------------------------------ shots
def hero(a, out):
    app, _ = make_app(a.cfg, a.size, "high", False, a.warmup)
    clean(app)
    s = app.static
    x0, x1, y0, y1 = s.bounds
    orbit(app, -138, 13, max(x1 - x0, y1 - y0) * 0.62, (x0 + (x1 - x0) * 0.42, y0 + (y1 - y0) * 0.42, 1.0), 48)
    kb = render(app, out)
    app.close()
    return kb


def closeup(a, out):
    """A ground harvester picking with its arm while a picker drone works the same tree."""
    app, _ = make_app(a.cfg, a.size, "high", False, 0.0)
    sim, dt = app.sim, app.sim.dt
    rows = np.asarray(app.static.rows or [(0, 0, 1, 0)], float)
    u = rows[0, 2:4] - rows[0, 0:2]
    u /= np.linalg.norm(u)                               # tree-row (= lane) direction
    best = None
    for k in range(int(a.closeup_max / dt)):
        sim.step()
        if k % 25:
            continue
        snap = sim.snapshot()
        rs = snap["robots"]
        ground = [r for r in rs if r.get("kind") != "drone" and "pick" in (r.get("status") or "")
                  and r.get("ee_pos") is not None]
        drones = [r for r in rs if r.get("kind") == "drone" and "pick" in (r.get("status") or "")]
        for g in ground:
            for d in drones:
                v = np.asarray(d["pose"][:2]) - np.asarray(g["pose"][:2])
                along, lateral = abs(float(v @ u)), abs(float(v @ np.array([-u[1], u[0]])))
                arm = np.linalg.norm(np.asarray(g["ee_pos"]) - np.asarray(g["pose"][:3]) - (0, 0, 0.6))
                score = along + 3.0 * lateral - 0.5 * arm
                # same lane (no tree row in between), a few metres apart along it
                if lateral < 1.6 and 1.0 < along < 7.0 and (best is None or score < best[0]):
                    best = (score, sim.t, g["id"], d["id"])
        if best is not None and sim.t > a.warmup and best[1] > a.warmup * 0.5:
            break
    app.runner._take_snapshot(force=True)
    clean(app)
    rs = robots(app)
    if best is None:                                     # fallback: first ground robot
        gid = next(i for i, r in rs.items() if r.get("kind") != "drone")
        did = next(i for i, r in rs.items() if r.get("kind") == "drone")
    else:
        gid, did = best[2], best[3]
    g, d = rs[gid], rs[did]
    pg, pd = np.asarray(g["pose"][:3]), np.asarray(d["pose"][:3])
    tgt = pg * 0.5 + pd * 0.5 + (0, 0, 0.8)
    span = np.linalg.norm(pg[:2] - pd[:2])
    # look down the lane from behind the ground robot: arm in front, drone beyond it
    side = u if float((pg[:2] - pd[:2]) @ u) > 0 else -u
    yaw = math.degrees(math.atan2(side[1], side[0])) + 12.0
    orbit(app, yaw, 9, 3.2 + span * 0.8, tgt, 52)
    print(f"  closeup t={app.sim.t:.1f}s {gid} + {did} (span {span:.1f} m)")
    kb = render(app, out)
    app.close()
    return kb


def dashboard(a, out):
    app, _ = make_app(a.cfg, a.size, "medium", True, a.warmup * 1.5)
    rs = list(robots(app))
    sel = next((i for i, r in enumerate(rs) if r.startswith("harvester")), 0)
    app.select(sel)
    app.dashboard.tab_request = "Metrics"
    s = app.static
    orbit(app, -128, 24, s.extent * 0.48, s.center + (0, 0, 1.0))
    kb = render(app, out, 6)
    app.close()
    return kb


def map_mode(a, out):
    app, _ = make_app(a.cfg, a.size, "medium", True, a.warmup)
    app.set_quality("high")
    app.set_camera_mode("map")
    app.flags.belief_confirmed = False                 # assigned/picked/failed only: readable
    app.dashboard.tab_request = "Events"
    app.camera._eye = None
    kb = render(app, out, 6)
    app.close()
    return kb


def sensor_view(a, out):
    app, _ = make_app(a.cfg, a.size, "medium", True, a.warmup)
    rs = list(robots(app))
    sel = next((i for i, r in enumerate(rs) if r.startswith("harvester")), 0)
    app.select(sel)
    app.set_camera_mode("follow")
    app.dashboard.tab_request = "Sensors"
    app.frame(1 / 30)                                  # tab becomes active...
    app.frame(1 / 30)                                  # ...and enables the robot's camera
    app.runner.step_once(int(0.6 / app.sim.dt))        # let it render a few frames
    app.dashboard.tab_request = "Sensors"
    app.camera._eye = None
    kb = render(app, out, 6)
    app.close()
    return kb


def presets(a, out_dir):
    res = {}
    for q in ("low", "medium", "high"):
        app, _ = make_app(a.cfg, a.size, q, False, a.warmup)
        s = app.static
        orbit(app, -128, 22, s.extent * 0.5, s.center + (0, 0, 1.0))
        res[q] = render(app, os.path.join(out_dir, f"preset_{q}.png"))
        app.close()
    return res


SHOTS = {"hero_orchard": hero, "closeup_arm_drone": closeup, "dashboard": dashboard,
         "map_mode": map_mode, "sensor_view": sensor_view}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", default="configs/scenarios/orchard_default.yaml")
    ap.add_argument("--warmup", type=float, default=40.0, help="sim seconds before the shot")
    ap.add_argument("--closeup-max", type=float, default=150.0, help="max sim s to search the close-up")
    ap.add_argument("--size", default="1600x900")
    ap.add_argument("--out", default=SHOT_DIR)
    ap.add_argument("--only", default=None)
    ap.add_argument("--presets", action="store_true", help="also preset_{low,medium,high}.png")
    a = ap.parse_args()
    a.size = tuple(int(v) for v in a.size.lower().split("x"))
    os.makedirs(a.out, exist_ok=True)
    for name, fn in SHOTS.items():
        if a.only and a.only not in name:
            continue
        path = os.path.join(a.out, name + ".png")
        kb = fn(a, path)
        print(f"{path}  {kb} KiB", flush=True)
    if a.presets and not a.only:
        print(presets(a, a.out))


if __name__ == "__main__":
    main()
