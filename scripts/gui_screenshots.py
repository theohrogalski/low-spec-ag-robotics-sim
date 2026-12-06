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


def _row_side(rows, p):
    """Unit vector (xy) from the nearest tree-row line to point p, and the row direction."""
    best = None
    for x0, y0, x1, y1 in rows:
        a, b = np.array([x0, y0]), np.array([x1, y1])
        u = (b - a) / max(np.linalg.norm(b - a), 1e-6)
        q = a + u * np.clip((p - a) @ u, 0, np.linalg.norm(b - a))
        d = np.linalg.norm(p - q)
        if best is None or d < best[0]:
            best = (d, (p - q) / max(d, 1e-6), u)
    return best[1], best[2]


def closeup(a, out):
    """A ground harvester picking with its arm while a drone works close by. The sim is stepped
    until the first such moment (after 15 sim-s) and frozen there."""
    app, _ = make_app(a.cfg, a.size, "high", False, 0.0)
    sim, dt = app.sim, app.sim.dt
    rows = list(app.static.rows) or [(0.0, 0.0, 1.0, 0.0)]
    pick, best = None, None
    for k in range(int(a.closeup_max / dt)):
        sim.step()
        if k % 20 or sim.t < 15.0:
            continue
        rs = sim.snapshot()["robots"]
        ground = [r for r in rs if r.get("kind") != "drone" and "pick" in (r.get("status") or "")]
        drones = [r for r in rs if r.get("kind") == "drone"]
        pickers = [r for r in drones if "pick" in (r.get("status") or "") or "picker" in r["id"]]
        drones = pickers or drones
        for g in ground:
            for d in drones:
                dd = float(np.linalg.norm(np.asarray(d["pose"][:2]) - np.asarray(g["pose"][:2])))
                if best is None or dd < best[0]:
                    best = (dd, g["id"], d["id"])
                if dd < 4.5:
                    pick = (g["id"], d["id"])
        if pick:
            break
    app.runner._take_snapshot(force=True)
    clean(app)
    rs = robots(app)
    if pick or best:
        gid, did = pick or (best[1], best[2])
    else:
        gid = next(i for i, r in rs.items() if r.get("kind") != "drone")
        did = next(i for i, r in rs.items() if r.get("kind") == "drone")
    g, d = rs[gid], rs[did]
    pg, pd = np.asarray(g["pose"][:3]), np.asarray(d["pose"][:3])
    span = float(np.linalg.norm(pg[:2] - pd[:2]))
    side, u = _row_side(rows, pg[:2])
    tgt = pg * 0.6 + pd * 0.4 + (0, 0, 0.9)
    dist, pitch = 5.5 + span * 0.6, math.radians(15)
    # lanes are only ~3.6 m wide, so a low eye inside one sits in foliage: stand on the headland
    # (outside the row ends, eye clear of every row segment) and look into the lane
    outw = u if float((pg[:2] - np.asarray(app.static.center[:2])) @ u) > 0 else -u
    pref = outw + side * 0.45
    pref_yaw = math.atan2(pref[1], pref[0])

    def view_ok(yaw):
        dv = np.array([math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), math.sin(pitch)])
        eye = tgt + dv * dist
        fwd = -dv
        for q in (pg + (0, 0, 0.6), pd):                 # both robots well inside the frame
            w = q - eye
            if np.linalg.norm(w) < 4.0 or (w @ fwd) / np.linalg.norm(w) < math.cos(math.radians(20)):
                return False
        rd, _ = min(((np.linalg.norm(eye[:2] - (np.array(r_[:2]) + np.clip(
            (eye[:2] - r_[:2]) @ _u(r_), 0, np.hypot(r_[2] - r_[0], r_[3] - r_[1])) * _u(r_))), 0)
            for r_ in rows), key=lambda t: t[0])
        others = [np.asarray(r_["pose"][:3]) for r_ in rs.values()]
        return rd > 2.4 and min(np.linalg.norm(eye - q) for q in others) > 3.5  # clear of canopy/robots

    def _u(r_):
        v = np.array([r_[2] - r_[0], r_[3] - r_[1]], float)
        return v / max(np.linalg.norm(v), 1e-6)

    yaws = sorted((pref_yaw + math.radians(k) for k in range(-180, 180, 6)),
                  key=lambda y: abs(math.atan2(math.sin(y - pref_yaw), math.cos(y - pref_yaw))))
    ok = [y for y in yaws if view_ok(y)]
    yaw = ok[0] if ok else pref_yaw
    orbit(app, math.degrees(yaw), math.degrees(pitch), dist, tgt, 50)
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
