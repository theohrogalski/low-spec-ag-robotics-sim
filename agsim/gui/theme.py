"""Dashboard look & feel: modern dark theme (deep slate, teal/amber accents),
rounded, spacious; Roboto + Font Awesome 6 icons bundled with imgui-bundle
(both under free licences: Apache-2.0 / SIL OFL 1.1 — loaded in place, not copied)."""
from __future__ import annotations

import os

from imgui_bundle import imgui, implot

ACCENT = (0.18, 0.80, 0.72, 1.0)       # teal
ACCENT2 = (1.00, 0.70, 0.25, 1.0)      # amber
DANGER = (1.00, 0.36, 0.36, 1.0)
OK = (0.40, 0.90, 0.50, 1.0)
MUTED = (0.58, 0.63, 0.70, 1.0)
TEXT = (0.90, 0.93, 0.96, 1.0)

FONTS: dict = {}


def _asset(*p):
    import imgui_bundle
    return os.path.join(os.path.dirname(imgui_bundle.__file__), "assets", "fonts", *p)


def load_fonts(base_size: float = 16.0) -> None:
    io = imgui.get_io()
    reg, bold, fa = _asset("Roboto", "Roboto-Regular.ttf"), _asset("Roboto", "Roboto-Bold.ttf"), \
        _asset("Font_Awesome_6_Free-Solid-900.otf")
    mono = _asset("Inconsolata-Medium.ttf")

    def add(path, size, merge_icons=True):
        if not os.path.exists(path):
            return io.fonts.add_font_default()
        f = io.fonts.add_font_from_file_ttf(path, size)
        if merge_icons and os.path.exists(fa):
            cfg = imgui.ImFontConfig()
            cfg.merge_mode = True
            cfg.glyph_min_advance_x = size
            io.fonts.add_font_from_file_ttf(fa, size * 0.85, cfg)
        return f
    FONTS["regular"] = add(reg, base_size)
    FONTS["bold"] = add(bold, base_size)
    FONTS["big"] = add(bold, base_size * 1.5)
    FONTS["mono"] = add(mono, base_size * 0.95, merge_icons=False)


def apply_style(scale: float = 1.0) -> None:
    st = imgui.get_style()
    st.window_rounding = 10
    st.child_rounding = 8
    st.frame_rounding = 6
    st.popup_rounding = 8
    st.grab_rounding = 6
    st.tab_rounding = 6
    st.scrollbar_rounding = 8
    st.window_border_size = 0
    st.frame_border_size = 0
    st.window_padding = imgui.ImVec2(14, 12)
    st.frame_padding = imgui.ImVec2(9, 5)
    st.item_spacing = imgui.ImVec2(9, 7)
    st.item_inner_spacing = imgui.ImVec2(7, 5)
    st.scrollbar_size = 11
    st.grab_min_size = 10
    st.window_title_align = imgui.ImVec2(0.02, 0.5)
    C = imgui.Col_
    bg = (0.075, 0.085, 0.105)
    pal = {
        C.text: TEXT, C.text_disabled: MUTED,
        C.window_bg: (*bg, 0.94), C.child_bg: (0.10, 0.115, 0.14, 0.75),
        C.popup_bg: (0.09, 0.10, 0.125, 0.98), C.border: (0.25, 0.28, 0.33, 0.5),
        C.frame_bg: (0.15, 0.17, 0.205, 1.0), C.frame_bg_hovered: (0.20, 0.23, 0.28, 1.0),
        C.frame_bg_active: (0.22, 0.27, 0.32, 1.0),
        C.title_bg: (*bg, 1.0), C.title_bg_active: (0.10, 0.12, 0.15, 1.0),
        C.title_bg_collapsed: (*bg, 0.8), C.menu_bar_bg: (0.09, 0.10, 0.125, 1.0),
        C.scrollbar_bg: (0, 0, 0, 0), C.scrollbar_grab: (0.28, 0.31, 0.36, 1),
        C.scrollbar_grab_hovered: (0.35, 0.39, 0.45, 1), C.scrollbar_grab_active: ACCENT,
        C.check_mark: ACCENT, C.slider_grab: ACCENT, C.slider_grab_active: (0.3, 0.95, 0.85, 1),
        C.button: (0.17, 0.20, 0.24, 1.0), C.button_hovered: (0.16, 0.45, 0.42, 1.0),
        C.button_active: (0.12, 0.60, 0.54, 1.0),
        C.header: (0.16, 0.19, 0.23, 1.0), C.header_hovered: (0.16, 0.40, 0.38, 0.8),
        C.header_active: (0.14, 0.52, 0.48, 1.0),
        C.separator: (0.22, 0.25, 0.30, 1.0), C.resize_grip: (0.2, 0.6, 0.55, 0.3),
        C.tab: (0.12, 0.14, 0.17, 1.0), C.tab_hovered: (0.16, 0.45, 0.42, 1.0),
        C.tab_selected: (0.15, 0.32, 0.31, 1.0),
        C.plot_lines: ACCENT, C.plot_histogram: ACCENT2,
        C.text_selected_bg: (0.18, 0.80, 0.72, 0.35),
    }
    for k, v in pal.items():
        st.set_color_(k, imgui.ImVec4(*v))
    if scale != 1.0:
        st.scale_all_sizes(scale)
    try:
        ps = implot.get_style()
        ps.plot_padding = imgui.ImVec2(6, 6)
        ps.line_weight = 2.0
        ps.set_color_(implot.Col_.plot_bg, imgui.ImVec4(0.06, 0.07, 0.09, 0.6))
        ps.set_color_(implot.Col_.frame_bg, imgui.ImVec4(0, 0, 0, 0))
        ps.set_color_(implot.Col_.plot_border, imgui.ImVec4(0.2, 0.22, 0.26, 1))
    except Exception:
        pass
