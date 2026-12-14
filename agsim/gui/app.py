"""AgSim GUI application (``agsim-gui``).

    agsim-gui                                   # demo scene (or real sim if --cfg)
    agsim-gui --cfg configs/scenarios/orchard_default.yaml fleet.0.count=3
    agsim-gui --quality low --speed 4
    agsim-gui --screenshot out.png --frames 30  # headless (standalone GL context)

Where the sim steps (``--sim-mode``): the built-in DemoScene inline within a
per-frame budget; the real Simulation (``--cfg``) by default in a child process
(simproc), so physics and slow brains never compete with rendering for the GIL.
``--sim-mode thread`` / ``inline`` keep it in-process. See docs/teams/gui.md.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import moderngl
import numpy as np

from .camera import Camera
from .frame_builder import FrameBuilder, OverlayFlags
from .glmath import project
from .renderer import Renderer
from .scene import static_from_env
from .simrunner import SimRunner

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SHOT_DIR = os.path.join(REPO, "docs", "screenshots")


# ---------------------------------------------------------------- sim loading
def load_sim(cfg: str | None, overrides=None, demo: bool = False, seed: int | None = None):
    """Real ``agsim.core.sim.Simulation`` if a config is given and importable,
    otherwise the GUI's DemoScene. Returns (sim, note)."""
    if cfg and not demo:
        try:
            from agsim.core.sim import Simulation
            sim = Simulation(cfg, overrides=list(overrides or []), seed=seed, record=False)
            return sim, f"Simulation({os.path.basename(cfg)})"
        except Exception as e:  # noqa: BLE001
            print(f"[agsim-gui] real Simulation unavailable ({type(e).__name__}: {e}); using DemoScene",
                  file=sys.stderr)
    from .demo import DemoScene
    return DemoScene(seed=42 if seed is None else seed), "DemoScene"


def make_runner(sim, cfg=None, overrides=None, seed=None, mode="auto"):
    """Runner for ``sim``. mode: ``process`` (real sim stepped in a child process; ``sim`` is then
    only the shadow used for static geometry/robot specs), ``thread`` (background thread in this
    process), ``inline`` (stepped in the render loop within a frame budget), ``auto`` (process for
    the real Simulation, inline for DemoScene). Falls back to a thread if the process fails."""
    if mode == "auto":
        mode = "inline" if getattr(sim, "is_demo", False) or not cfg else "process"
    if mode == "process":
        try:
            from .simproc import ProcessRunner
            r = ProcessRunner(cfg, overrides, seed if seed is not None else getattr(sim, "seed", None))
            try:
                sim.close()               # the shadow never steps: release its resources (bus etc.)
            except Exception:  # noqa: BLE001
                pass
            return r
        except Exception as e:  # noqa: BLE001
            print(f"[agsim-gui] sim process failed ({e}); stepping in a thread", file=sys.stderr)
            mode = "thread"
    return SimRunner(sim, threaded=(mode == "thread"))


class App:
    def __init__(self, sim, ctx: moderngl.Context, size=(1280, 720), quality="medium",
                 window=None, ui=True, threaded=None, target=None, runner=None):
        from imgui_bundle import imgui, implot

        from . import theme
        from .dashboard import Dashboard
        from .imgui_backend import ImGuiModernGL
        self.sim = sim
        self.ctx = ctx
        self.size = tuple(size)
        self.window = window
        self.ui = ui
        self.target = target
        self.gl_info = f"{ctx.info.get('GL_RENDERER', '?')} · GL {ctx.version_code}"
        self.renderer = Renderer(ctx, quality)
        if runner is None:
            if threaded is None:
                threaded = not getattr(sim, "is_demo", False)
            runner = SimRunner(sim, threaded=threaded)
        self.runner = runner
        self.process_mode = type(runner).__name__ == "ProcessRunner"
        self.bus = runner.bus if runner.bus is not None else getattr(sim, "bus", None)
        self.flags = OverlayFlags()
        self.selected = -1
        self.allocator = ((getattr(sim, "cfg", {}) or {}).get("coordination", {}) or {}).get(
            "allocator", getattr(sim, "allocator", ""))
        self.prof: dict = {}
        self.recording = False
        self._rec_dir = None
        self._rec_n = 0
        self._geom_version = None
        self._snap_geom = None            # geometry_version last seen in a snapshot
        self.static = None
        self._load_static()
        self.builder = FrameBuilder(sim.robots)
        self.camera = Camera(self.static.center, self.static.extent)
        self.cam_state = None
        # imgui
        self.imgui_ctx = imgui.create_context()
        implot.create_context()
        io = imgui.get_io()
        io.set_ini_filename("")
        io.config_flags |= imgui.ConfigFlags_.nav_enable_keyboard
        theme.load_fonts(16.0)
        theme.apply_style()
        self.imgui_renderer = ImGuiModernGL(ctx)
        self.dashboard = Dashboard(self)
        self.platform = None
        self.ui_cache = True              # composite a cached dashboard texture (see _ui_cached)
        self.ui_period = 0.1              # s between dashboard re-rasterisations when idle
        self._ui_fbo = None
        self._ui_events = -2
        self._ui_dirty_t = 1e9
        self.ui_redraws = 0
        self._drag = None
        self._press = None
        if window is not None:
            self._init_window_input()

    # ------------------------------------------------------------ scene
    def _load_static(self):
        env = self.sim.env
        self.static = static_from_env(env)
        self._geom_version = getattr(env.geometry, "version", 0)
        self.renderer.set_static(self.static)

    def set_quality(self, name):
        self.renderer.set_quality(name)

    def select(self, i):
        self.selected = i
        self.camera.follow_idx = i

    def set_camera_mode(self, mode):
        if mode in ("follow", "fpv") and self.selected < 0:
            self.select(0)
        self.camera.set_mode(mode, self.selected)
        if mode == "map":
            self.flags.belief_confirmed = True

    def reset(self, seed=None):
        if self.process_mode and seed is not None and seed != getattr(self.sim, "seed", None):
            self.sim.reset(seed)          # shadow sim: regenerate the same orchard as the child
            self._load_static()
            self.builder = FrameBuilder(self.sim.robots)
        self.runner.call("reset", seed)
        self.dashboard.hist.reset()

    def prewarm(self, seconds: float) -> None:
        """Advance the sim ``seconds`` (blocking) while recording metric history."""
        for snap in self.runner.prewarm(seconds):
            self.dashboard.record(snap)

    # ------------------------------------------------------------ capture
    def read_frame(self) -> np.ndarray:
        fb = self.target or self.ctx.screen
        w, h = self.size
        data = fb.read(viewport=(0, 0, w, h), components=3, alignment=1)
        return np.frombuffer(data, np.uint8).reshape(h, w, 3)[::-1].copy()

    def screenshot(self, path: str | None = None) -> str:
        from PIL import Image
        if path is None:
            os.makedirs(SHOT_DIR, exist_ok=True)
            path = os.path.join(SHOT_DIR, time.strftime("agsim_%Y%m%d_%H%M%S.png"))
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        Image.fromarray(self.read_frame()).save(path, optimize=True)
        return path

    def toggle_recording(self):
        self.recording = not self.recording
        if self.recording:
            self._rec_dir = os.path.join(SHOT_DIR, time.strftime("rec_%Y%m%d_%H%M%S"))
            os.makedirs(self._rec_dir, exist_ok=True)
            self._rec_n = 0
            self.dashboard.toast(f"recording frames -> {self._rec_dir}")
        else:
            self.dashboard.toast(f"saved {self._rec_n} frames (ffmpeg -i frame_%05d.png out.mp4)")

    # ------------------------------------------------------------ input
    def _init_window_input(self):
        import glfw

        from .imgui_backend import GlfwPlatform
        self.platform = GlfwPlatform(self.window)
        self.platform.user_key = self._on_key
        self.platform.user_scroll = lambda dx, dy: self.camera.zoom(dy)

    def _on_key(self, key, mods):
        import glfw
        run = self.runner
        if key == glfw.KEY_SPACE:
            run.paused = not run.paused
        elif key in (glfw.KEY_1, glfw.KEY_2, glfw.KEY_3, glfw.KEY_4):
            self.set_camera_mode(("orbit", "follow", "map", "fpv")[key - glfw.KEY_1])
        elif key == glfw.KEY_F:
            self.set_camera_mode("follow")
        elif key == glfw.KEY_TAB:
            n = len(self.sim.robots)
            if n:
                self.select((self.selected + 1) % n)
        elif key == glfw.KEY_H:
            self.dashboard.show_ui = not self.dashboard.show_ui
        elif key == glfw.KEY_P:
            self.dashboard.toast(f"saved {self.screenshot()}")
        elif key == glfw.KEY_Q:
            from .quality import PRESETS
            names = list(PRESETS)
            self.set_quality(names[(names.index(self.renderer.q.name) + 1) % len(names)])
        elif key == glfw.KEY_R:
            self.reset(self.dashboard.seed)
        elif key == glfw.KEY_HOME:
            self.camera.frame_all()
        elif key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(self.window, True)

    def _mouse(self):
        import glfw
        from imgui_bundle import imgui
        io = imgui.get_io()
        win = self.window
        x, y = glfw.get_cursor_pos(win)
        buttons = [glfw.get_mouse_button(win, b) == glfw.PRESS for b in range(3)]
        if self._drag is None:
            if any(buttons) and not io.want_capture_mouse:
                self._drag = (x, y, buttons.index(True))
                self._press = (x, y)
            return
        lx, ly, b = self._drag
        if not buttons[b]:
            if self._press and b == 0 and abs(x - self._press[0]) + abs(y - self._press[1]) < 4:
                self._pick(x, y)
            self._drag = None
            return
        dx, dy = x - lx, y - ly
        if b == 0:
            self.camera.orbit(dx, dy)
        else:
            self.camera.pan(dx, dy)
        self._drag = (x, y, b)
        # WASD pan
        for k, (px, py) in ((glfw.KEY_W, (0, 8)), (glfw.KEY_S, (0, -8)), (glfw.KEY_A, (-8, 0)),
                            (glfw.KEY_D, (8, 0))):
            if glfw.get_key(win, k) == glfw.PRESS and not io.want_capture_keyboard:
                self.camera.pan(px, py)

    def _pick(self, x, y):
        snap = self.runner.snapshot()
        if not snap or self.cam_state is None:
            return
        rs = snap.get("robots") or []
        if not rs:
            return
        pts = np.array([np.asarray(r["pose"][:3], float) for r in rs])
        xy, vis = project(self.cam_state.viewproj, pts, *self.size)
        d = np.hypot(xy[:, 0] - x, xy[:, 1] - y)
        d[~vis] = 1e9
        i = int(np.argmin(d))
        if d[i] < 45:
            self.select(i)
            self.dashboard.tab_request = None

    # ------------------------------------------------------------ frame
    def frame(self, dt: float) -> None:
        from imgui_bundle import imgui
        prof = {}
        t0 = time.perf_counter()
        self.runner.tick(dt)
        t1 = time.perf_counter()
        prof["sim (inline)"] = (t1 - t0) * 1000
        snap = self.runner.snapshot()
        gv = None if snap is None else snap.get("geometry_version")
        if gv is not None and gv != self._snap_geom:
            if self._snap_geom is not None and not self.process_mode:
                self._load_static()       # in-process sim regenerated its geometry
            self._snap_geom = gv
        if self.window is not None:
            self._mouse()
        w, h = self.size
        rs = (snap or {}).get("robots") or []
        self.cam_state = self.camera.update(dt, rs, w / max(h, 1))
        self.renderer.fog_scale = 0.15 if self.camera.mode == "map" else 1.0
        fr = self.builder.build(snap or {}, self.flags, self.selected, self.bus,
                                self.static.ground_z)
        fr.focus = self.cam_state.target
        t2 = time.perf_counter()
        prof["build frame"] = (t2 - t1) * 1000
        ui_tex, dd, bg_addr = None, None, None
        if self.ui:
            io = imgui.get_io()
            if self.platform is not None:
                self.platform.new_frame()
            else:
                io.display_size = imgui.ImVec2(w, h)
                io.delta_time = max(dt, 1e-4)
            imgui.new_frame()
            self.dashboard.draw(snap, dt)
            bg_list = imgui.get_background_draw_list()     # only valid inside the frame
            imgui.render()
            dd = imgui.get_draw_data()
            if self.ui_cache and self.renderer.can_composite_ui(self.target):
                bg_addr = bg_list.vtx_buffer.data_address()
                ui_tex = self._ui_cached(dd, bg_addr, (w, h), dt)
        t3 = time.perf_counter()
        prof["ui"] = (t3 - t2) * 1000
        self.renderer.render(fr, self.cam_state, (w, h), self.target, ui_tex=ui_tex)
        t4 = time.perf_counter()
        prof["render (submit)"] = (t4 - t3) * 1000
        if dd is not None:
            if self.target is not None:
                self.target.use()
            if ui_tex is None:
                self.imgui_renderer.render(dd, (w, h))
            else:                                    # 3D-anchored labels: live, every frame
                self.imgui_renderer.render(dd, (w, h),
                                           include=lambda cl: cl.vtx_buffer.data_address() == bg_addr)
        prof["ui"] += (time.perf_counter() - t4) * 1000
        self.prof = prof
        if self.recording:
            from PIL import Image
            self._rec_n += 1
            Image.fromarray(self.read_frame()).save(os.path.join(self._rec_dir, f"frame_{self._rec_n:05d}.png"))

    def _ui_cached(self, dd, bg_addr, size, dt):
        """Dashboard (all draw lists but the 3D labels) rasterised into a premultiplied texture,
        re-drawn only when dirty: every ``ui_period`` s, on input over the UI, on resize. Its big
        blended panels cost ~5 ms/frame of llvmpipe fill at 1280x720 (4 threads); the cached
        texture is composited for ~free inside the post pass."""
        import moderngl as mgl
        if self._ui_fbo is None or self._ui_fbo[0].size != tuple(size):
            if self._ui_fbo is not None:
                for o in self._ui_fbo:
                    o.release()
            tex = self.ctx.texture(tuple(size), 4)
            tex.filter = (mgl.NEAREST, mgl.NEAREST)
            self._ui_fbo = (tex, self.ctx.framebuffer([tex]))
            self._ui_dirty_t = 1e9
        self._ui_dirty_t += dt
        ev = self.platform.n_events if self.platform is not None else -1
        dirty = ev != self._ui_events or self._ui_dirty_t >= self.ui_period
        if dirty:
            self._ui_events = ev
            self._ui_dirty_t = 0.0
            tex, fbo = self._ui_fbo
            fbo.use()
            fbo.clear(0.0, 0.0, 0.0, 0.0)
            self.imgui_renderer.render(dd, size, include=lambda cl: cl.vtx_buffer.data_address() != bg_addr)
            self.ui_redraws += 1
        return self._ui_fbo[0]

    def close(self):
        self.runner.stop()
        try:
            self.sim.close()
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------- windows
def create_window(width, height, title="AgSim", visible=True, vsync=False):
    import glfw
    if not glfw.init():
        raise RuntimeError("glfw.init failed (no display?)")
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
    glfw.window_hint(glfw.DEPTH_BITS, 24)
    glfw.window_hint(glfw.VISIBLE, bool(visible))
    win = glfw.create_window(width, height, title, None, None)
    if not win:
        glfw.terminate()
        raise RuntimeError("could not create GLFW window")
    glfw.make_context_current(win)
    glfw.swap_interval(1 if vsync else 0)
    ctx = moderngl.create_context()
    return win, ctx


def headless_context(width, height):
    """Standalone (EGL/GLX) context + offscreen framebuffer with depth."""
    ctx = moderngl.create_standalone_context(require=330)
    color = ctx.renderbuffer((width, height), 4)
    depth = ctx.depth_renderbuffer((width, height))
    fbo = ctx.framebuffer([color], depth)
    return ctx, fbo


def warmup(sim, seconds: float):
    dt = float(getattr(sim, "dt", 0.01))
    for _ in range(int(seconds / dt)):
        sim.step()


def run_headless(sim, out: str, frames=30, size=(1280, 720), quality="medium", ui=True,
                 camera=None, select=-1, dt=1 / 30, setup=None, prewarm=0.0) -> str:
    ctx, fbo = headless_context(*size)
    app = App(sim, ctx, size, quality, window=None, ui=ui, threaded=False, target=fbo)
    app.ui_period = 0.0                       # screenshots: dashboard always up to date
    if prewarm > 0:
        app.prewarm(prewarm)
    if select >= 0:
        app.select(select)
    if camera:
        app.set_camera_mode(camera)
    if setup:
        setup(app)
    app.runner.paused = True
    for i in range(max(frames, 2)):
        app.frame(dt)
    path = app.screenshot(out)
    app.close()
    return path


def run_window(app: App, max_frames: int = 0, vsync=False) -> dict:
    import glfw
    last = time.perf_counter()
    n = 0
    t_start = last
    while not glfw.window_should_close(app.window):
        glfw.poll_events()
        fw, fh = glfw.get_framebuffer_size(app.window)
        if fw == 0 or fh == 0:
            time.sleep(0.05)
            continue
        app.size = (fw, fh)
        now = time.perf_counter()
        dt = now - last
        last = now
        app.frame(dt)
        glfw.swap_buffers(app.window)
        n += 1
        if max_frames and n >= max_frames:
            break
    el = time.perf_counter() - t_start
    return {"frames": n, "seconds": el, "fps": n / max(el, 1e-9)}


# ---------------------------------------------------------------- CLI
def build_parser():
    p = argparse.ArgumentParser(prog="agsim-gui", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("overrides", nargs="*", help="dotted config overrides, e.g. fleet.0.count=3")
    p.add_argument("--cfg", default=None, help="scenario YAML (uses agsim.core.sim.Simulation)")
    p.add_argument("--demo", action="store_true", help="force the built-in DemoScene")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--quality", default="medium", choices=["low", "medium", "high"])
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--speed", type=float, default=1.0, help="sim speed x real time")
    p.add_argument("--paused", action="store_true")
    p.add_argument("--no-ui", action="store_true", help="hide the dashboard")
    p.add_argument("--camera", default=None, choices=["orbit", "follow", "map", "fpv"])
    p.add_argument("--select", type=int, default=-1, help="selected robot index")
    p.add_argument("--screenshot", default=None, help="render headless and save PNG, then exit")
    p.add_argument("--frames", type=int, default=30, help="frames to render before --screenshot")
    p.add_argument("--warmup", type=float, default=None,
                   help="sim seconds to run before the first frame (default 40 demo / 0 real)")
    p.add_argument("--vsync", action="store_true")
    p.add_argument("--sim-mode", default="auto", choices=["auto", "process", "thread", "inline"],
                   help="where the sim steps (auto: child process for the real sim, inline for demo)")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    cfg = args.cfg
    if cfg is None and not args.demo and args.overrides:
        cfg = os.path.join(REPO, "configs", "scenarios", "orchard_default.yaml")
    sim, note = load_sim(cfg, args.overrides, args.demo, args.seed)
    wu = args.warmup if args.warmup is not None else (40.0 if getattr(sim, "is_demo", False) else 0.0)
    print(f"[agsim-gui] scene: {note}", file=sys.stderr)
    if args.screenshot:
        path = run_headless(sim, args.screenshot, args.frames, (args.width, args.height), args.quality,
                            ui=not args.no_ui, camera=args.camera, select=args.select, prewarm=wu)
        print(path)
        return 0
    runner = make_runner(sim, cfg if not getattr(sim, "is_demo", False) else None, args.overrides,
                         args.seed, args.sim_mode)
    win, ctx = create_window(args.width, args.height, "AgSim — orchard harvesting simulator",
                             vsync=args.vsync)
    app = App(sim, ctx, (args.width, args.height), args.quality, window=win, ui=True, runner=runner)
    if wu > 0:
        app.prewarm(wu)
    app.runner.speed = args.speed
    app.runner.paused = args.paused
    app.dashboard.show_ui = not args.no_ui
    if args.select >= 0:
        app.select(args.select)
    if args.camera:
        app.set_camera_mode(args.camera)
    try:
        run_window(app, vsync=args.vsync)
    finally:
        app.close()
        import glfw
        glfw.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
