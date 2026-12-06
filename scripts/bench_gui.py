#!/usr/bin/env python
"""GUI FPS benchmark: renders the default orchard for each quality preset in a
real GLFW window (1280x720 by default, vsync off) with the camera slowly
orbiting, the sim running and the dashboard on, and reports mean / p5 FPS.

    python scripts/bench_gui.py                       # DemoScene, all presets
    python scripts/bench_gui.py --cfg configs/scenarios/orchard_default.yaml
    python scripts/bench_gui.py --presets low --seconds 8 --no-ui --headless

Numbers depend on machine load (llvmpipe uses all cores); the load average is
printed alongside. Results for this machine are recorded in docs/teams/gui.md.
"""
import argparse
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def bench_preset(app, seconds, sim_running, glfw=None):
    app.camera.frame_all()
    app.camera.dist = app.static.extent * 0.75
    app.runner.paused = not sim_running
    times = []
    t_end = time.perf_counter() + seconds
    last = time.perf_counter()
    k = 0
    while time.perf_counter() < t_end:
        now = time.perf_counter()
        dt = now - last
        last = now
        app.camera.yaw += 0.15 * dt                      # slow orbit
        if glfw:
            glfw.poll_events()
        app.frame(dt)
        if glfw:
            glfw.swap_buffers(app.window)
        else:
            app.ctx.finish()
        if k >= 5:                                       # skip warm-up frames
            times.append(dt)
        k += 1
    ft = np.array(times[1:]) * 1000
    return {"fps": 1000 / ft.mean(), "p5_fps": 1000 / np.percentile(ft, 95), "ms": ft.mean(),
            "frames": len(ft), "tris": app.renderer.stats.get("tris", 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=None)
    ap.add_argument("--presets", default="low,medium,high")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--no-ui", action="store_true")
    ap.add_argument("--no-sim", action="store_true", help="pause the sim (pure rendering)")
    ap.add_argument("--headless", action="store_true", help="standalone context (no window)")
    a = ap.parse_args()
    from agsim.gui.app import App, create_window, headless_context, load_sim
    sim, note = load_sim(a.cfg, demo=a.cfg is None)
    if getattr(sim, "is_demo", False):
        for _ in range(int(20 / sim.dt)):
            sim.step()
    size = (a.width, a.height)
    glfw = None
    if a.headless:
        ctx, fbo = headless_context(*size)
        win = None
    else:
        import glfw as _g
        glfw = _g
        win, ctx = create_window(*size, "AgSim bench")
        fbo = None
    app = App(sim, ctx, size, "medium", window=win, ui=not a.no_ui, threaded=False, target=fbo)
    app.dashboard.show_ui = not a.no_ui
    print(f"scene={note} size={size[0]}x{size[1]} ui={not a.no_ui} sim={'off' if a.no_sim else 'on'} "
          f"renderer={ctx.info['GL_RENDERER']}")
    print(f"load average before: {os.getloadavg()[0]:.2f} (cores={os.cpu_count()})")
    res = {}
    for p in a.presets.split(","):
        app.set_quality(p)
        r = bench_preset(app, a.seconds, not a.no_sim, glfw)
        res[p] = r
        print(f"{p:7s} {r['fps']:6.1f} FPS  (p5 {r['p5_fps']:5.1f}, {r['ms']:5.1f} ms/frame, "
              f"{r['frames']} frames, {r['tris']:,} tris)  load {os.getloadavg()[0]:.2f}", flush=True)
    app.close()
    if glfw:
        glfw.terminate()
    return res


if __name__ == "__main__":
    main()
