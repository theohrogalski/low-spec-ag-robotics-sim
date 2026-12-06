"""ImGui dashboard: top bar (sim controls, camera, quality, capture), fleet
panel (robot cards with brain hot-swap), and a tabbed inspector (metrics
charts, events, agent trace, sensors, profiler, scene settings)."""
from __future__ import annotations

import json
import math
from collections import deque

import moderngl
import numpy as np
from imgui_bundle import icons_fontawesome_6 as fa
from imgui_bundle import imgui, implot

from . import theme
from .frame_builder import kind_color
from .glmath import project
from .quality import PRESETS

V2 = imgui.ImVec2
V4 = imgui.ImVec4

KIND_ICON = {"drone": fa.ICON_FA_HELICOPTER, "tank": fa.ICON_FA_ROBOT,
             "small_4w": fa.ICON_FA_TRUCK_PICKUP, "large_4w": fa.ICON_FA_TRUCK}
SPEEDS = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64]
LEFT_W, RIGHT_W, TOP_H = 318, 400, 46


def col32(c, a=None):
    c = tuple(c)
    if a is not None:
        c = (*c[:3], a)
    elif len(c) == 3:
        c = (*c, 1.0)
    return imgui.get_color_u32(V4(*c))


def pill(text, color, text_color=(0.05, 0.06, 0.08, 1)):
    dl = imgui.get_window_draw_list()
    p = imgui.get_cursor_screen_pos()
    sz = imgui.calc_text_size(text)
    pad = 6
    dl.add_rect_filled(p, V2(p.x + sz.x + 2 * pad, p.y + sz.y + 2), col32(color), 8)
    dl.add_text(V2(p.x + pad, p.y + 1), col32(text_color), text)
    imgui.dummy(V2(sz.x + 2 * pad, sz.y + 2))


def bar(frac, color, w, h=6, label=None, inline=False):
    """Rounded progress bar. inline=True: vertically centred on a text line."""
    dl = imgui.get_window_draw_list()
    p = imgui.get_cursor_screen_pos()
    if inline:
        lh = imgui.get_text_line_height()
        p = V2(p.x, p.y + (lh - h) / 2)
    dl.add_rect_filled(p, V2(p.x + w, p.y + h), col32((0.2, 0.22, 0.26, 1)), h / 2)
    f = float(np.clip(frac, 0, 1))
    if f > 0:
        dl.add_rect_filled(p, V2(p.x + max(w * f, h), p.y + h), col32(color), h / 2)
    imgui.dummy(V2(w, imgui.get_text_line_height() if inline else h))


class History:
    """Metric time series sampled every ``period`` sim-seconds."""

    def __init__(self, period=0.5, cap=4000):
        self.period = period
        self.cap = cap
        self.last_t = -1e9
        self.data: dict[str, deque] = {}

    def reset(self):
        self.data.clear()
        self.last_t = -1e9

    def add(self, t, values: dict):
        if t < self.last_t:                    # sim was reset
            self.reset()
        if t - self.last_t < self.period:
            return
        self.last_t = t
        self.data.setdefault("t", deque(maxlen=self.cap)).append(t)
        for k, v in values.items():
            self.data.setdefault(k, deque(maxlen=self.cap)).append(float(v))

    def arr(self, k):
        return np.asarray(self.data.get(k, ()), np.float64)


def fruit_counts(snap) -> dict:
    st = np.asarray(snap.get("fruit", {}).get("state", np.zeros(0)))
    return {"on_tree": int((st == 0).sum()), "held": int(((st == 1) | (st == 2)).sum()),
            "in_bin": int((st == 3).sum()), "dropped": int((st == 4).sum()),
            "damaged": int((st == 5).sum()), "total": int(st.size)}


class Dashboard:
    def __init__(self, app):
        self.app = app
        self.hist = History()
        self.frame_ms = deque(maxlen=300)
        self.show_ui = True
        self.tab_request = None
        self.seed = int(getattr(app.sim, "seed", getattr(app.sim, "_seed", 42)) or 42)
        self.sensor_tex: dict = {}
        self.msg = ""
        self.msg_t = 0.0
        self._brain_types = None
        self._allocators = None
        self._cam_view_rid = None         # robot whose camera renders for the sensors tab
        self.ev_filter = ""
        self.ev_hide_tasks = False
        self._sensors_seen_t = 1e9

    # ------------------------------------------------------------ helpers
    def brain_types(self):
        if self._brain_types is None:
            sim = self.app.sim
            if hasattr(sim, "available_brains"):
                self._brain_types = list(sim.available_brains())
            else:
                try:
                    from agsim.core.registry import available
                    self._brain_types = available("brain")
                except Exception:
                    self._brain_types = []
                named = list((getattr(sim, "cfg", {}) or {}).get("brains", {}) or {})
                self._brain_types = named + [b for b in self._brain_types if b not in named]
        return self._brain_types

    def allocators(self):
        if self._allocators is None:
            sim = self.app.sim
            if hasattr(sim, "available_allocators"):
                self._allocators = list(sim.available_allocators())
            else:
                try:
                    from agsim.core.registry import available
                    self._allocators = available("allocator")
                except Exception:
                    self._allocators = ["greedy", "hungarian", "auction", "llm"]
        return self._allocators

    def toast(self, text):
        self.msg, self.msg_t = text, 4.0

    def record(self, snap):
        if snap is None:
            return
        m = snap.get("metrics") or {}
        fc = fruit_counts(snap)
        e = m.get("energy_wh", m.get("energy_j", 0.0) / 3600.0 if "energy_j" in m else 0.0)
        self.hist.add(float(snap.get("t", 0.0)), {
            "in_bin": fc["in_bin"], "dropped": fc["dropped"], "damaged": fc["damaged"],
            "success": float(m.get("pick_success_rate", 0.0) or 0.0) * 100.0,
            "energy": float(e or 0.0),
            "belief": len((snap.get("belief") or {}).get("est_pos", ())),
        })

    # ------------------------------------------------------------ main
    def draw(self, snap, dt):
        app = self.app
        self.frame_ms.append(dt * 1000.0)
        self._sensors_seen_t += dt
        if self._cam_view_rid is not None and self._sensors_seen_t > 1.0:   # tab hidden: stop rendering
            app.runner.camera_view(self._cam_view_rid, False)
            self._cam_view_rid = None
        self.record(snap)
        io = imgui.get_io()
        W, H = io.display_size.x, io.display_size.y
        if app.flags.labels and snap is not None:
            self.draw_labels(snap, W, H)
        if not self.show_ui:
            self.draw_hint(W, H)
            return
        self.top_bar(snap, W)
        self.fleet_panel(snap, H)
        self.inspector(snap, W, H)
        self.status_strip(snap, W, H)
        if self.msg_t > 0:
            self.msg_t -= dt
            imgui.set_next_window_pos(V2(W / 2, H - 70), imgui.Cond_.always, V2(0.5, 1))
            imgui.set_next_window_bg_alpha(0.9)
            imgui.begin("##toast", None, imgui.WindowFlags_.no_decoration | imgui.WindowFlags_.always_auto_resize
                        | imgui.WindowFlags_.no_inputs)
            imgui.text_colored(V4(*theme.ACCENT), fa.ICON_FA_CIRCLE_CHECK + "  " + self.msg
                               if hasattr(fa, "ICON_FA_CIRCLE_CHECK") else self.msg)
            imgui.end()

    def draw_hint(self, W, H):
        dl = imgui.get_foreground_draw_list()
        dl.add_text(V2(14, H - 26), col32((1, 1, 1, 0.55)), "H: show dashboard")

    # ------------------------------------------------------------ 3D labels
    def draw_labels(self, snap, W, H):
        app = self.app
        rs = snap.get("robots") or []
        if not rs or app.cam_state is None:
            return
        pts = np.array([np.asarray(r["pose"][:3], float) + (0, 0, 0.9 if r.get("kind") != "drone" else 0.45)
                        for r in rs])
        xy, vis = project(app.cam_state.viewproj, pts, W, H)
        dl = imgui.get_background_draw_list()
        font = theme.FONTS.get("bold")
        for i, r in enumerate(rs):
            if not vis[i]:
                continue
            x, y = xy[i]
            if x < LEFT_W or x > W - RIGHT_W or y < TOP_H:
                if self.show_ui:
                    continue
            d = np.linalg.norm(pts[i] - app.cam_state.eye)
            if d > 60:
                continue
            c = kind_color(r.get("kind", ""))
            sel = i == app.selected
            text = f"{KIND_ICON.get(r.get('kind'), '')} {r['id']}"
            if font is not None:
                imgui.push_font(font, 0.0)
            sz = imgui.calc_text_size(text)
            if font is not None:
                imgui.pop_font()
            x0, y0 = x - sz.x / 2 - 8, y - sz.y - 12
            bg = (0.06, 0.07, 0.09, 0.82) if not sel else (*[v * 0.45 for v in c], 0.95)
            dl.add_rect_filled(V2(x0, y0), V2(x0 + sz.x + 16, y0 + sz.y + 6), col32(bg), 9)
            dl.add_rect(V2(x0, y0), V2(x0 + sz.x + 16, y0 + sz.y + 6), col32(c, 0.9 if sel else 0.5), 9, 1.5)
            dl.add_triangle_filled(V2(x - 5, y0 + sz.y + 6), V2(x + 5, y0 + sz.y + 6), V2(x, y - 2),
                                   col32(bg))
            dl.add_text(font, 0.0, V2(x0 + 8, y0 + 3), col32((1, 1, 1, 0.95)), text) if font is not None \
                else dl.add_text(V2(x0 + 8, y0 + 3), col32((1, 1, 1, 0.95)), text)
            # tiny battery bar under the pill
            b = float(r.get("battery", 1.0))
            bc = theme.OK if b > 0.4 else (theme.ACCENT2 if b > 0.2 else theme.DANGER)
            dl.add_rect_filled(V2(x0 + 8, y0 + sz.y + 2), V2(x0 + 8 + sz.x * b, y0 + sz.y + 4), col32(bc), 1)

    # ------------------------------------------------------------ top bar
    def top_bar(self, snap, W):
        app, run = self.app, self.app.runner
        imgui.set_next_window_pos(V2(0, 0))
        imgui.set_next_window_size(V2(W, TOP_H))
        flags = (imgui.WindowFlags_.no_decoration | imgui.WindowFlags_.no_move |
                 imgui.WindowFlags_.no_saved_settings | imgui.WindowFlags_.no_bring_to_front_on_focus)
        imgui.push_style_var(imgui.StyleVar_.window_rounding, 0)
        imgui.push_style_var(imgui.StyleVar_.window_padding, V2(12, 8))
        imgui.begin("##top", None, flags)
        big = theme.FONTS.get("big")
        if big is not None:
            imgui.push_font(big, 0.0)
        imgui.text_colored(V4(*theme.ACCENT), fa.ICON_FA_SEEDLING)
        imgui.same_line()
        imgui.text("AgSim")
        if big is not None:
            imgui.pop_font()
        imgui.same_line()
        imgui.text_disabled("orchard" + (" · demo" if getattr(app.sim, "is_demo", False) else ""))
        imgui.same_line(0, 24)
        # play / pause / step
        if imgui.button((fa.ICON_FA_PLAY if run.paused else fa.ICON_FA_PAUSE) + "##pp", V2(34, 0)):
            run.paused = not run.paused
        if imgui.is_item_hovered():
            imgui.set_tooltip("Play / pause  (Space)")
        imgui.same_line()
        if imgui.button(fa.ICON_FA_FORWARD_STEP + "##st", V2(34, 0)):
            run.paused = True
            run.step_once(max(1, int(round(0.1 / run.dt))))
        if imgui.is_item_hovered():
            imgui.set_tooltip("Step 0.1 s")
        imgui.same_line()
        if imgui.button(fa.ICON_FA_ARROW_ROTATE_LEFT + "##rst", V2(34, 0)):
            app.reset(self.seed)
            self.toast(f"reset (seed {self.seed})")
        if imgui.is_item_hovered():
            imgui.set_tooltip("Reset the simulation  (R)")
        imgui.same_line()
        imgui.set_next_item_width(110)
        idx = int(np.argmin([abs(math.log(s / run.speed)) for s in SPEEDS]))
        ch, idx = imgui.slider_int("##speed", idx, 0, len(SPEEDS) - 1, f"x{SPEEDS[idx]:g}")
        if ch:
            run.speed = float(SPEEDS[idx])
        if imgui.is_item_hovered():
            imgui.set_tooltip("Simulation speed (x real time)")
        imgui.same_line()
        t = float(snap.get("t", 0.0)) if snap else 0.0
        imgui.text(f"{fa.ICON_FA_CLOCK if hasattr(fa, 'ICON_FA_CLOCK') else ''} {int(t // 60):02d}:{t % 60:05.2f}")
        imgui.same_line()
        imgui.text_disabled(f"x{run.achieved_speed:.2f}")
        # camera modes
        imgui.same_line(0, 28)
        for mode, icon, tip in (("orbit", fa.ICON_FA_ARROWS_ROTATE, "Orbit (1)"),
                                ("follow", fa.ICON_FA_LOCATION_CROSSHAIRS, "Follow selected (2)"),
                                ("map", fa.ICON_FA_MAP, "Top-down map (3)"),
                                ("fpv", fa.ICON_FA_VIDEO, "Robot first-person (4)")):
            active = app.camera.mode == mode
            if active:
                imgui.push_style_color(imgui.Col_.button, V4(0.12, 0.50, 0.46, 1))
            if imgui.button(icon + "##cam" + mode, V2(34, 0)):
                app.set_camera_mode(mode)
            if active:
                imgui.pop_style_color()
            if imgui.is_item_hovered():
                imgui.set_tooltip(tip)
            imgui.same_line()
        # right side: quality, capture, fps
        right = W - 420
        imgui.same_line(max(imgui.get_cursor_pos_x() + 8, right))
        imgui.set_next_item_width(92)
        names = list(PRESETS)
        qi = names.index(app.renderer.q.name) if app.renderer.q.name in names else 1
        ch, qi = imgui.combo("##quality", qi, names)
        if ch:
            app.set_quality(names[qi])
        if imgui.is_item_hovered():
            imgui.set_tooltip("Render quality preset (Q)")
        imgui.same_line()
        if imgui.button(fa.ICON_FA_CAMERA + "##shot", V2(34, 0)):
            p = app.screenshot()
            self.toast(f"saved {p}")
        if imgui.is_item_hovered():
            imgui.set_tooltip("Screenshot -> docs/screenshots/ (P)")
        imgui.same_line()
        rec = app.recording
        if rec:
            imgui.push_style_color(imgui.Col_.button, V4(0.75, 0.15, 0.18, 1))
        if imgui.button(fa.ICON_FA_CIRCLE_DOT + "##rec", V2(34, 0)):
            app.toggle_recording()
        if rec:
            imgui.pop_style_color()
        if imgui.is_item_hovered():
            imgui.set_tooltip("Record video frames (PNG sequence)")
        imgui.same_line()
        fps = 1000.0 / max(np.mean(list(self.frame_ms)[-30:]) if self.frame_ms else 16.0, 1e-3)
        c = theme.OK if fps >= 30 else (theme.ACCENT2 if fps >= 15 else theme.DANGER)
        imgui.text_colored(V4(*c), f"{fps:5.1f} FPS")
        imgui.same_line()
        if imgui.button(fa.ICON_FA_EYE_SLASH + "##hide", V2(34, 0)):
            self.show_ui = False
        if imgui.is_item_hovered():
            imgui.set_tooltip("Hide dashboard (H)")
        imgui.end()
        imgui.pop_style_var(2)

    # ------------------------------------------------------------ fleet
    def fleet_panel(self, snap, H):
        app = self.app
        imgui.set_next_window_pos(V2(8, TOP_H + 8))
        imgui.set_next_window_size(V2(LEFT_W, H - TOP_H - 48))
        imgui.begin(fa.ICON_FA_ROBOT + "  Fleet", None, imgui.WindowFlags_.no_move |
                    imgui.WindowFlags_.no_resize | imgui.WindowFlags_.no_collapse |
                    imgui.WindowFlags_.no_saved_settings)
        rs = (snap or {}).get("robots") or []
        fc = fruit_counts(snap) if snap else {}
        if fc:
            tot = max(fc["total"], 1)
            imgui.text_colored(V4(*theme.MUTED), "HARVEST")
            big = theme.FONTS.get("big")
            if big is not None:
                imgui.push_font(big, 0.0)
            imgui.text(f"{fc['in_bin']:,}")
            if big is not None:
                imgui.pop_font()
            imgui.same_line()
            imgui.text_disabled(f"/ {tot:,} fruit  ({100 * fc['in_bin'] / tot:.1f}%)")
            # stacked status bar
            dl = imgui.get_window_draw_list()
            p = imgui.get_cursor_screen_pos()
            w = imgui.get_content_region_avail().x
            x = p.x
            for k, c in (("in_bin", theme.OK), ("held", theme.ACCENT2), ("dropped", (0.6, 0.45, 0.3, 1)),
                         ("damaged", theme.DANGER), ("on_tree", (0.25, 0.30, 0.36, 1))):
                ww = w * fc[k] / tot
                if ww > 0.5:
                    dl.add_rect_filled(V2(x, p.y), V2(x + ww, p.y + 8), col32(c))
                x += ww
            imgui.dummy(V2(w, 10))
            imgui.text_disabled(f"held {fc['held']}   dropped {fc['dropped']}   damaged {fc['damaged']}")
            imgui.separator()
        for i, r in enumerate(rs):
            self.robot_card(i, r)
        imgui.end()

    def robot_card(self, i, r):
        app = self.app
        sel = i == app.selected
        kc = kind_color(r.get("kind", ""))
        imgui.push_id(f"card{i}")
        bg = (0.13, 0.16, 0.19, 1.0) if not sel else (0.12, 0.24, 0.25, 1.0)
        imgui.push_style_color(imgui.Col_.child_bg, V4(*bg))
        h = 112 if sel else 84
        imgui.begin_child("card", V2(0, h), imgui.ChildFlags_.none,
                          imgui.WindowFlags_.no_scrollbar)
        dl = imgui.get_window_draw_list()
        p0 = imgui.get_window_pos()
        dl.add_rect_filled(p0, V2(p0.x + 4, p0.y + h), col32(kc), 3)
        imgui.set_cursor_pos(V2(12, 8))
        imgui.text_colored(V4(*kc, 1), KIND_ICON.get(r.get("kind"), fa.ICON_FA_ROBOT))
        imgui.same_line()
        bold = theme.FONTS.get("bold")
        if bold is not None:
            imgui.push_font(bold, 0.0)
        imgui.text(r["id"])
        if bold is not None:
            imgui.pop_font()
        if imgui.is_item_clicked():
            app.select(i)
        imgui.same_line(imgui.get_window_width() - 132)
        # brain hot-swap
        types = self.brain_types()
        cur = r.get("brain", "")
        items = types if cur in types else [cur] + types
        bi = items.index(cur) if cur in items else 0
        imgui.set_next_item_width(120)
        ch, bi = imgui.combo("##brain", bi, items)
        if ch and items[bi] != cur:
            name = items[bi]
            app.runner.call("set_brain", r["id"], name)
            self.toast(f"{r['id']}: brain -> {name}")
        if imgui.is_item_hovered():
            imgui.set_tooltip("Hot-swap this robot's brain (sim.set_brain)")
        imgui.set_cursor_pos_x(12)
        b = float(r.get("battery", 1.0))
        bc = theme.OK if b > 0.4 else (theme.ACCENT2 if b > 0.2 else theme.DANGER)
        icon = fa.ICON_FA_BATTERY_FULL if b > 0.75 else fa.ICON_FA_BATTERY_HALF if b > 0.35 \
            else fa.ICON_FA_BATTERY_QUARTER
        imgui.text_colored(V4(*bc), icon)
        imgui.same_line()
        bar(b, bc, 70, inline=True)
        imgui.same_line()
        imgui.text_disabled(f"{b * 100:3.0f}%")
        cap = int(r.get("payload_capacity", 0) or 0)
        if cap > 0:
            imgui.same_line(0, 12)
            imgui.text_colored(V4(*theme.MUTED), fa.ICON_FA_BOX_OPEN)
            imgui.same_line()
            bar(r.get("payload", 0) / cap, theme.ACCENT2, 44, inline=True)
            imgui.same_line()
            imgui.text_disabled(f"{r.get('payload', 0)}/{cap}")
        imgui.set_cursor_pos_x(12)
        st = str(r.get("status") or "idle")
        if r.get("collided"):
            imgui.text_colored(V4(*theme.DANGER), fa.ICON_FA_TRIANGLE_EXCLAMATION + " collision")
            imgui.same_line()
        imgui.text_colored(V4(0.80, 0.86, 0.92, 1), st[:44])
        if sel:
            imgui.set_cursor_pos_x(12)
            imgui.text_disabled(f"task: {str(r.get('task') or '-')[:40]}")
            imgui.set_cursor_pos_x(12)
            p = r["pose"]
            hf = r.get("held_fruit", -1)
            imgui.text_disabled(f"xyz {p[0]:6.1f} {p[1]:6.1f} {p[2]:5.2f}   yaw {math.degrees(p[5]):4.0f}°"
                                + (f"   holding #{hf}" if hf is not None and hf >= 0 else ""))
        imgui.end_child()
        if imgui.is_item_clicked():
            app.select(i)
        imgui.pop_style_color()
        imgui.pop_id()

    # ------------------------------------------------------------ inspector
    def inspector(self, snap, W, H):
        imgui.set_next_window_pos(V2(W - RIGHT_W - 8, TOP_H + 8))
        imgui.set_next_window_size(V2(RIGHT_W, H - TOP_H - 48))
        imgui.begin(fa.ICON_FA_CHART_LINE + "  Inspector", None, imgui.WindowFlags_.no_move |
                    imgui.WindowFlags_.no_resize | imgui.WindowFlags_.no_collapse |
                    imgui.WindowFlags_.no_saved_settings)
        if imgui.begin_tab_bar("tabs"):
            for name, fn in (("Metrics", self.tab_metrics), ("Events", self.tab_events),
                             ("Agent", self.tab_trace), ("Sensors", self.tab_sensors),
                             ("Profiler", self.tab_profiler), ("Scene", self.tab_scene)):
                flags = imgui.TabItemFlags_.set_selected if self.tab_request == name else 0
                if imgui.begin_tab_item(name, None, flags)[0]:
                    fn(snap)
                    imgui.end_tab_item()
            self.tab_request = None
            imgui.end_tab_bar()
        imgui.end()

    def _plot(self, title, series, h=120, ylim=None, fmt="%g"):
        t = self.hist.arr("t")
        fl = implot.Flags_.no_menus | implot.Flags_.no_box_select
        if len(series) == 1:
            fl |= implot.Flags_.no_legend
        if implot.begin_plot(title, V2(-1, h), fl):
            implot.setup_axes("", "", implot.AxisFlags_.no_tick_labels if False else 0,
                              implot.AxisFlags_.auto_fit)
            implot.setup_axis_limits(implot.ImAxis_.x1, float(t[0]) if len(t) else 0.0,
                                     float(max(t[-1], 10.0)) if len(t) else 10.0, implot.Cond_.always)
            if ylim:
                implot.setup_axis_limits(implot.ImAxis_.y1, ylim[0], ylim[1], implot.Cond_.always)
            for label, key, color, fill in series:
                y = self.hist.arr(key)
                n = min(len(t), len(y))
                if n < 2:
                    continue
                if fill:
                    implot.plot_shaded(label, t[-n:], y[-n:], 0.0, spec=_spec(color, fill=0.18))
                implot.plot_line(label, t[-n:], y[-n:], spec=_spec(color))
            implot.end_plot()

    def tab_metrics(self, snap):
        m = (snap or {}).get("metrics") or {}
        fc = fruit_counts(snap) if snap else {"in_bin": 0, "dropped": 0, "damaged": 0}
        t = float((snap or {}).get("t", 0.0))
        # KPI tiles
        tiles = [("Harvested", f"{fc['in_bin']:,}", theme.OK),
                 ("Pick success", f"{100 * float(m.get('pick_success_rate', 0) or 0):.0f}%", theme.ACCENT),
                 ("Fruit / h", f"{fc['in_bin'] / max(t, 1e-6) * 3600:,.0f}", theme.ACCENT2),
                 ("Lost", f"{fc['dropped'] + fc['damaged']}", theme.DANGER)]
        w = (imgui.get_content_region_avail().x - 3 * 8) / 4
        for k, (name, val, c) in enumerate(tiles):
            imgui.push_style_color(imgui.Col_.child_bg, V4(0.12, 0.14, 0.17, 1))
            imgui.begin_child(f"tile{k}", V2(w, 58), imgui.ChildFlags_.none, imgui.WindowFlags_.no_scrollbar)
            imgui.set_cursor_pos(V2(8, 6))
            imgui.text_colored(V4(*theme.MUTED), name)
            imgui.set_cursor_pos_x(8)
            big = theme.FONTS.get("big")
            if big is not None:
                imgui.push_font(big, 0.0)
            imgui.text_colored(V4(*c), val)
            if big is not None:
                imgui.pop_font()
            imgui.end_child()
            imgui.pop_style_color()
            if k < 3:
                imgui.same_line(0, 8)
        self._plot("Harvested fruit##h", [("in bin", "in_bin", theme.OK, True)], 130)
        self._plot("Pick success (%)##s", [("success", "success", theme.ACCENT, False)], 100, (0, 100))
        self._plot("Drops & damage##d", [("dropped", "dropped", (0.75, 0.55, 0.35, 1), False),
                                          ("damaged", "damaged", theme.DANGER, False)], 100)
        self._plot("Energy (Wh)##e", [("energy", "energy", theme.ACCENT2, True)], 100)
        if imgui.collapsing_header("All metrics"):
            if imgui.begin_table("mt", 2, imgui.TableFlags_.row_bg | imgui.TableFlags_.borders_inner_h):
                for k, v in m.items():
                    if isinstance(v, (int, float, np.floating, np.integer)):
                        imgui.table_next_row()
                        imgui.table_next_column()
                        imgui.text_disabled(str(k))
                        imgui.table_next_column()
                        imgui.text(f"{v:,.3f}" if isinstance(v, (float, np.floating)) else f"{v:,}")
                imgui.end_table()

    def tab_events(self, snap):
        ev = list((snap or {}).get("events") or [])
        colors = {"fruit_picked": theme.OK, "fruit_detached": theme.OK, "fruit_dropped": (0.9, 0.6, 0.3, 1),
                  "fruit_damaged": theme.DANGER, "collision": theme.DANGER, "brain_swapped": theme.ACCENT,
                  "allocator_swapped": theme.ACCENT, "unloaded": theme.ACCENT2}
        imgui.set_next_item_width(170)
        _, self.ev_filter = imgui.input_text_with_hint("##evf", "filter (type / robot)", self.ev_filter)
        imgui.same_line()
        _, self.ev_hide_tasks = imgui.checkbox("hide task events", self.ev_hide_tasks)
        flt = self.ev_filter.strip().lower()
        imgui.begin_child("evs", V2(0, 0))
        mono = theme.FONTS.get("mono")
        if mono is not None:
            imgui.push_font(mono, 0.0)
        shown = 0
        for e in reversed(ev):
            if shown >= 200:
                break
            typ = str(e.get("type", "?"))
            if self.ev_hide_tasks and "task" in typ:
                continue
            if flt and flt not in typ.lower() and flt not in str(e.get("robot_id", "")).lower():
                continue
            shown += 1
            c = colors.get(typ, theme.MUTED if "task" in typ else theme.TEXT)
            imgui.text_disabled(f"{float(e.get('t', 0)):8.2f}")
            imgui.same_line()
            imgui.text_colored(V4(*c), typ)
            rest = {k: v for k, v in e.items() if k not in ("t", "type")}
            if rest:
                imgui.same_line()
                imgui.text_disabled(", ".join(f"{k}={_short(v)}" for k, v in list(rest.items())[:4]))
        if mono is not None:
            imgui.pop_font()
        imgui.end_child()

    def tab_trace(self, snap):
        app = self.app
        traces = (snap or {}).get("brain_traces") or {}
        rs = (snap or {}).get("robots") or []
        ids = [r["id"] for r in rs]
        if not ids:
            return
        sel = app.selected if 0 <= app.selected < len(ids) else 0
        rid = ids[sel]
        imgui.text(f"{fa.ICON_FA_BRAIN}  {rid}")
        imgui.same_line()
        imgui.text_disabled(f"brain: {rs[sel].get('brain', '?')}")
        tr = traces.get(rid) or []
        if not tr:
            imgui.text_disabled("No trace from this brain (LLM / VLA brains publish thoughts &")
            imgui.text_disabled("tool calls here). Switch the brain to 'llm' in the Fleet panel.")
            return
        imgui.begin_child("trace", V2(0, 0))
        for e in reversed(tr):
            if not isinstance(e, dict):
                imgui.text_wrapped(str(e))
                continue
            kind = str(e.get("kind", e.get("type", "")))
            t = e.get("t", "")
            if kind in ("tool_call", "tool"):
                imgui.text_colored(V4(*theme.ACCENT2), f"{fa.ICON_FA_WAND_MAGIC_SPARKLES} {t}  "
                                   f"{e.get('name', e.get('tool', ''))}")
                args = e.get("args", e.get("input"))
                if args is not None:
                    mono = theme.FONTS.get("mono")
                    if mono is not None:
                        imgui.push_font(mono, 0.0)
                    imgui.text_wrapped(json.dumps(args, default=str)[:400])
                    if mono is not None:
                        imgui.pop_font()
            elif kind in ("tool_result", "result"):
                imgui.text_colored(V4(*theme.OK), f"{fa.ICON_FA_CIRCLE_CHECK if hasattr(fa, 'ICON_FA_CIRCLE_CHECK') else ''} {t}  result")
                imgui.text_wrapped(_short(e.get("result", e.get("text", "")), 400))
            else:
                imgui.text_colored(V4(*theme.ACCENT), f"{fa.ICON_FA_BRAIN} {t}  {kind}")
                imgui.text_wrapped(_short(e.get("text", e.get("content", {k: v for k, v in e.items()
                                                                            if k not in ('t', 'kind')})), 600))
            imgui.spacing()
        imgui.end_child()

    def _tex_for(self, key, rgb: np.ndarray):
        h, w = rgb.shape[:2]
        ent = self.sensor_tex.get(key)
        if ent is None or ent[0].size != (w, h):
            if ent is not None:
                ent[0].release()
            t = self.app.ctx.texture((w, h), 3, alignment=1)
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            ref = self.app.imgui_renderer.register_texture(t)
            ent = (t, ref)
            self.sensor_tex[key] = ent
        ent[0].write(np.ascontiguousarray(rgb, np.uint8).tobytes())
        return ent[1]

    def tab_sensors(self, snap):
        from agsim.sensors.msgs import DepthMsg, DetectionsMsg, ImageMsg, LaserScanMsg, PointCloudMsg
        app = self.app
        rs = (snap or {}).get("robots") or []
        if not rs:
            return
        sel = app.selected if 0 <= app.selected < len(rs) else 0
        rid = rs[sel]["id"]
        robot = app.sim.robots[sel] if sel < len(app.sim.robots) else None
        imgui.text(f"{fa.ICON_FA_SATELLITE_DISH}  {rid}")
        bus = app.bus
        if robot is None or bus is None:
            return
        # cameras only render pixels while somebody looks at them (see simrunner.set_camera_view)
        self._sensors_seen_t = 0.0
        if self._cam_view_rid != rid:
            if self._cam_view_rid is not None:
                app.runner.camera_view(self._cam_view_rid, False)
            app.runner.camera_view(rid, True)
            self._cam_view_rid = rid
        msgs = {}
        det_w = None
        for name, s in getattr(robot, "sensors", {}).items():
            topic = f"/{rid}/{getattr(s, 'topic_suffix', name)}"
            msgs[name] = (topic, bus.latest(topic))
            dts = getattr(s, "depth_topic_suffix", None)
            if dts:
                msgs[name + ":depth"] = (f"/{rid}/{dts}", bus.latest(f"/{rid}/{dts}"))
            if det_w is None and isinstance(msgs[name][1], DetectionsMsg) and hasattr(s, "cam"):
                det_w = float(s.cam.width)
        dets = next((m for _, m in msgs.values() if isinstance(m, DetectionsMsg)), None)
        avail_w = imgui.get_content_region_avail().x
        any_img = False
        for name, (topic, m) in msgs.items():
            if isinstance(m, ImageMsg):
                any_img = True
                img = m.data
                h, w = img.shape[:2]
                ref = self._tex_for(topic, img[..., :3])
                dw = avail_w
                dh = dw * h / w
                imgui.text_disabled(f"{topic}  {w}x{h}  t={m.header.stamp:.2f}")
                p = imgui.get_cursor_screen_pos()
                imgui.image(ref, V2(dw, dh))
                if dets is not None:
                    dl = imgui.get_window_draw_list()
                    s = dw / (det_w or w)                     # bboxes are in detector pixels
                    for d in dets.detections[:200]:
                        u0, v0, u1, v1 = d.bbox
                        c = theme.OK if d.fruit_id >= 0 else theme.DANGER
                        dl.add_rect(V2(p.x + u0 * s, p.y + v0 * s), V2(p.x + u1 * s, p.y + v1 * s),
                                    col32(c, 0.9), 2, 1.5)
                    imgui.text_disabled(f"{len(dets.detections)} detections "
                                        f"(green = true fruit, red = false positive)")
            elif isinstance(m, DepthMsg):
                any_img = True
                d = np.nan_to_num(np.asarray(m.data, np.float32), nan=0.0)
                lo, hi = np.percentile(d[d > 0], (2, 98)) if (d > 0).any() else (0, 1)
                x = np.clip((d - lo) / max(hi - lo, 1e-3), 0, 1)
                rgb = (np.stack([x ** 0.6, 0.25 + 0.6 * x * (1 - x) * 2, 1 - x], -1) * 255).astype(np.uint8)
                rgb[d <= 0] = 0
                ref = self._tex_for(topic, rgb)
                h, w = d.shape
                imgui.text_disabled(f"{topic}  depth {lo:.1f}-{hi:.1f} m")
                imgui.image(ref, V2(avail_w, avail_w * h / w))
        if not any_img:
            imgui.text_disabled("No camera images on the bus for this robot")
            imgui.text_disabled("(enable image publishing in the sensor config).")
        if dets is not None and not any_img:
            imgui.text(f"{len(dets.detections)} detections")
        imgui.separator()
        if imgui.begin_table("topics", 2, imgui.TableFlags_.row_bg):
            for name, (topic, m) in msgs.items():
                imgui.table_next_row()
                imgui.table_next_column()
                imgui.text_disabled(topic)
                imgui.table_next_column()
                if m is None:
                    imgui.text_disabled("-")
                elif isinstance(m, PointCloudMsg):
                    imgui.text(f"{len(m.points)} pts")
                elif isinstance(m, LaserScanMsg):
                    imgui.text(f"{len(m.ranges)} rays")
                elif isinstance(m, DetectionsMsg):
                    imgui.text(f"{len(m.detections)} det")
                else:
                    imgui.text(type(m).__name__)
            imgui.end_table()

    def tab_profiler(self, snap):
        app = self.app
        ft = np.asarray(self.frame_ms, np.float32)
        if len(ft):
            imgui.text(f"frame {ft[-30:].mean():.1f} ms   ({1000 / max(ft[-30:].mean(), 1e-3):.1f} FPS)"
                       f"   p95 {np.percentile(ft, 95):.1f} ms")
        if implot.begin_plot("##ft", V2(-1, 110), implot.Flags_.no_menus | implot.Flags_.no_legend):
            implot.setup_axes("", "ms", implot.AxisFlags_.no_tick_labels, 0)
            implot.setup_axis_limits(implot.ImAxis_.y1, 0, max(50.0, float(ft.max()) if len(ft) else 50),
                                     implot.Cond_.always)
            implot.setup_axis_limits(implot.ImAxis_.x1, 0, 300, implot.Cond_.always)
            if len(ft) > 1:
                xs = np.arange(len(ft), dtype=np.float64)
                implot.plot_shaded("ms", xs, ft.astype(np.float64), 0.0, spec=_spec(theme.ACCENT, fill=0.2))
                implot.plot_line("ms", xs, ft.astype(np.float64), spec=_spec(theme.ACCENT))
            implot.end_plot()
        sections = dict(app.prof)
        rs = app.renderer.stats
        for k, v in rs.items():
            if k.startswith("ms_") and k != "ms_render_cpu":
                sections["render/" + k[3:]] = v
        total = max(sum(v for k, v in sections.items() if not k.startswith("render/")), 1e-3)
        if imgui.begin_table("prof", 3, imgui.TableFlags_.row_bg):
            imgui.table_setup_column("section")
            imgui.table_setup_column("ms", imgui.TableColumnFlags_.width_fixed, 60)
            imgui.table_setup_column("", imgui.TableColumnFlags_.width_fixed, 120)
            for k, v in sections.items():
                imgui.table_next_row()
                imgui.table_next_column()
                (imgui.text_disabled if k.startswith("render/") else imgui.text)(("   " if k.startswith("render/") else "") + k)
                imgui.table_next_column()
                imgui.text(f"{v:6.2f}")
                imgui.table_next_column()
                bar(v / total, theme.ACCENT if not k.startswith("render/") else theme.MUTED, 110)
            imgui.end_table()
        ch, app.renderer.gpu_sync = imgui.checkbox("exact GPU timings (glFinish per pass, slower)",
                                                   app.renderer.gpu_sync)
        imgui.separator()
        imgui.text_disabled(f"internal res {rs.get('internal_res', '?')}   triangles {rs.get('tris', 0):,}")
        imgui.text_disabled(f"instances: foliage {rs.get('inst_foliage', 0)}  bark {rs.get('inst_bark', 0)}  "
                            f"fruit {rs.get('inst_fruit', 0)}  prims {rs.get('inst_prims', 0)}")
        run = app.runner
        imgui.text_disabled(f"sim step {run.step_ms:.2f} ms   achieved x{run.achieved_speed:.2f}   "
                            f"{'threaded' if run.threaded else 'inline'}")
        if run.error:
            imgui.text_colored(V4(*theme.DANGER), run.error[:200])
        imgui.text_disabled(app.gl_info)

    def tab_scene(self, snap):
        app = self.app
        f = app.flags
        imgui.text_colored(V4(*theme.MUTED), "OVERLAYS")
        for attr, label in (("belief", "Belief markers (assigned / picked / failed)"),
                            ("belief_confirmed", "  + candidate & confirmed tracks"), ("tasks", "Task lines"),
                            ("paths", "Planned paths"), ("frustums", "Sensor frustums"),
                            ("lidar", "LiDAR points (selected)"), ("labels", "Robot labels"),
                            ("shadows", "Robot drop shadows")):
            _, v = imgui.checkbox(label, getattr(f, attr))
            setattr(f, attr, v)
        imgui.separator()
        imgui.text_colored(V4(*theme.MUTED), "COORDINATION")
        al = self.allocators()
        cur = app.allocator if app.allocator in al else (al[0] if al else "")
        ai = al.index(cur) if cur in al else 0
        imgui.set_next_item_width(160)
        ch, ai = imgui.combo("allocator", ai, al)
        if ch:
            name = al[ai]
            app.allocator = name
            app.runner.call("set_allocator", name)
            self.toast(f"allocator -> {name}")
        imgui.separator()
        imgui.text_colored(V4(*theme.MUTED), "SIMULATION")
        imgui.set_next_item_width(120)
        _, self.seed = imgui.input_int("seed", self.seed)
        imgui.same_line()
        if imgui.button(fa.ICON_FA_ARROW_ROTATE_LEFT + " Reset"):
            app.reset(self.seed)
        imgui.separator()
        imgui.text_colored(V4(*theme.MUTED), "LIGHTING")
        e = app.renderer.env
        sun = np.asarray(e.sun_dir, float)
        az = math.degrees(math.atan2(sun[1], sun[0]))
        el = math.degrees(math.asin(sun[2] / np.linalg.norm(sun)))
        c1, az = imgui.slider_float("sun azimuth", az, -180, 180, "%.0f°")
        c2, el = imgui.slider_float("sun elevation", el, 5, 85, "%.0f°")
        if c1 or c2:
            a, b = math.radians(az), math.radians(el)
            e.sun_dir = (math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.sin(b))
            app.renderer.set_static(app.renderer.static)
        _, e.exposure = imgui.slider_float("exposure", e.exposure, 0.3, 2.0)
        w = np.asarray(e.wind, float)
        c3, ws = imgui.slider_float("wind (m/s)", float(np.hypot(w[0], w[1])), 0.0, 8.0)
        if c3:
            d = w[:2] / max(np.hypot(w[0], w[1]), 1e-6) if np.hypot(w[0], w[1]) > 0 else np.array([0.87, 0.5])
            e.wind = (d[0] * ws, d[1] * ws, 0.0)
        imgui.separator()
        imgui.text_disabled("Mouse: LMB orbit · RMB/MMB pan · wheel zoom · click robot = select")
        imgui.text_disabled("Keys: Space play · 1-4 camera · F follow · Tab next robot")
        imgui.text_disabled("      Q quality · P screenshot · H hide UI · R reset")

    # ------------------------------------------------------------ status strip
    def status_strip(self, snap, W, H):
        imgui.set_next_window_pos(V2(LEFT_W + 16, H - 34))
        imgui.set_next_window_size(V2(W - LEFT_W - RIGHT_W - 32, 28))
        imgui.set_next_window_bg_alpha(0.75)
        imgui.push_style_var(imgui.StyleVar_.window_padding, V2(10, 5))
        imgui.begin("##status", None, imgui.WindowFlags_.no_decoration | imgui.WindowFlags_.no_inputs |
                    imgui.WindowFlags_.no_saved_settings)
        b = (snap or {}).get("belief") or {}
        st = np.asarray(b.get("status", ()), int)
        legend = [("candidate", 0), ("confirmed", 1), ("assigned", 2), ("picked", 3), ("failed", 4)]
        from .frame_builder import BELIEF_COLORS
        dl = imgui.get_window_draw_list()
        imgui.text_disabled("belief")
        for name, k in legend:
            imgui.same_line()
            p = imgui.get_cursor_screen_pos()
            dl.add_circle(V2(p.x + 5, p.y + 9), 4.5, col32(BELIEF_COLORS[k]), 12, 2.0)
            imgui.dummy(V2(10, 10))
            imgui.same_line()
            imgui.text_disabled(f"{int((st == k).sum())}")
            if imgui.is_item_hovered():
                imgui.set_tooltip(name)
        imgui.same_line(0, 18)
        imgui.text_disabled(f"cam: {self.app.camera.mode}")
        imgui.end()
        imgui.pop_style_var()


def _spec(color, weight=2.0, fill=None):
    sp = implot.Spec()
    sp.line_color = V4(*color)
    sp.line_weight = weight
    if fill is not None:
        sp.fill_color = V4(*color[:3], 1.0)
        sp.fill_alpha = fill
    return sp


def _short(v, n=60):
    s = v if isinstance(v, str) else (json.dumps(v, default=str) if isinstance(v, (dict, list)) else str(v))
    return s if len(s) <= n else s[: n - 1] + "…"
