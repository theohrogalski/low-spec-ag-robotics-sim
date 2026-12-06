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
    prof, nprof = {}, 0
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
        ts = time.perf_counter()
        if glfw:
            glfw.swap_buffers(app.window)
        else:
            app.ctx.finish()
        if k >= 5:                                       # skip warm-up frames
            times.append(dt)
            for kk, v in dict(app.prof, swap=(time.perf_counter() - ts) * 1000).items():
                prof[kk] = prof.get(kk, 0.0) + v
            nprof += 1
        k += 1
    ft = np.array(times[1:]) * 1000
    return {"fps": 1000 / ft.mean(), "p5_fps": 1000 / np.percentile(ft, 95), "ms": ft.mean(),
            "frames": len(ft), "tris": app.renderer.stats.get("tris", 0),
            "draws": app.renderer.stats.get("draws", 0),
            "prof_ms": {k: round(v / max(nprof, 1), 2) for k, v in prof.items()}}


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
    ap.add_argument("--sim-mode", default="auto", choices=["auto", "process", "thread", "inline"])
    ap.add_argument("--json", default="", help="append results (JSON lines) to this file")
    a = ap.parse_args()
    from agsim.gui.app import App, create_window, headless_context, load_sim, make_runner
    sim, note = load_sim(a.cfg, demo=a.cfg is None)
    runner = make_runner(sim, None if getattr(sim, "is_demo", False) else a.cfg, mode=a.sim_mode)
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
    app = App(sim, ctx, size, "medium", window=win, ui=not a.no_ui, target=fbo, runner=runner)
    app.dashboard.show_ui = not a.no_ui
    print(f"scene={note} sim_mode={type(runner).__name__}{'(thread)' if getattr(runner, 'threaded', 0) and type(runner).__name__ == 'SimRunner' else ''} size={size[0]}x{size[1]} ui={not a.no_ui} sim={'off' if a.no_sim else 'on'} "
          f"renderer={ctx.info['GL_RENDERER']}")
    print(f"load average before: {os.getloadavg()[0]:.2f} (cores={os.cpu_count()})")
    res = {}
    for p in a.presets.split(","):
        app.set_quality(p)
        r = bench_preset(app, a.seconds, not a.no_sim, glfw)
        res[p] = r
        print(f"{p:7s} {r['fps']:6.1f} FPS  (p5 {r['p5_fps']:5.1f}, {r['ms']:5.1f} ms/frame, "
              f"{r['frames']} frames, {r['tris']:,} tris)  load {os.getloadavg()[0]:.2f}", flush=True)
        print("        " + "  ".join(f"{k} {v:.1f}" for k, v in r["prof_ms"].items()), flush=True)
    if a.json:
        import json
        with open(a.json, "a") as f:
            f.write(json.dumps({"scene": note, "size": size, "ui": not a.no_ui, "sim": not a.no_sim,
                                "load": os.getloadavg()[0], "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                "results": res}) + "\n")
    app.close()
    if glfw:
        glfw.terminate()
    return res


if __name__ == "__main__":
    main()
