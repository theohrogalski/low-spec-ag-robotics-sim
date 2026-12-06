"""Dear ImGui (imgui-bundle) renderer on ModernGL + GLFW platform glue.

imgui-bundle's own pure-python backends require PyOpenGL; this one only
needs moderngl, works on any context (window or standalone/EGL for headless
screenshots) and honours ImGui 1.92 dynamic textures (RendererHasTextures).
Extra textures (sensor images) are registered with ``register_texture``.
"""
from __future__ import annotations

import ctypes

import moderngl
import numpy as np
from imgui_bundle import imgui

from . import shaderlib


class ImGuiModernGL:
    def __init__(self, ctx: moderngl.Context):
        self.ctx = ctx
        self.io = imgui.get_io()
        self.io.backend_flags |= imgui.BackendFlags_.renderer_has_textures
        pio = imgui.get_platform_io()
        pio.renderer_texture_max_width = 8192
        pio.renderer_texture_max_height = 8192
        self.prog = shaderlib.build(ctx, "imgui")
        self.vbo = ctx.buffer(reserve=1 << 18, dynamic=True)
        self.ibo = ctx.buffer(reserve=1 << 17, dynamic=True)
        self._make_vao()
        self.textures: dict[int, moderngl.Texture] = {}

    def _make_vao(self):
        self.vao = self.ctx.vertex_array(
            self.prog, [(self.vbo, "2f 2f 4f1", "in_pos", "in_uv", "in_col")],
            index_buffer=self.ibo, index_element_size=imgui.INDEX_SIZE)

    # ------------------------------------------------------------ textures
    def register_texture(self, tex: moderngl.Texture) -> imgui.ImTextureRef:
        self.textures[tex.glo] = tex
        return imgui.ImTextureRef(tex.glo)

    def _update_textures(self):
        for tex in imgui.get_platform_io().textures:
            st = tex.status
            if st == imgui.ImTextureStatus.ok:
                continue
            if st in (imgui.ImTextureStatus.want_create, imgui.ImTextureStatus.want_updates):
                pix = tex.get_pixels_array()
                # unknown id: texture created by a previous App/GL context in this process
                if st == imgui.ImTextureStatus.want_create or tex.tex_id == 0 \
                        or tex.tex_id not in self.textures:
                    t = self.ctx.texture((tex.width, tex.height), 4, pix.tobytes())
                    t.filter = (moderngl.LINEAR, moderngl.LINEAR)
                    t.repeat_x = t.repeat_y = False
                    self.textures[t.glo] = t
                    tex.set_tex_id(t.glo)
                else:
                    t = self.textures[tex.tex_id]
                    t.write(pix.tobytes())
                tex.status = imgui.ImTextureStatus.ok
            elif st == imgui.ImTextureStatus.want_destroy:
                t = self.textures.pop(tex.tex_id, None)
                if t is not None:
                    t.release()
                tex.set_tex_id(0)
                tex.status = imgui.ImTextureStatus.destroyed

    # ------------------------------------------------------------ draw
    def render(self, draw_data, fb_size=None, include=None):
        """Draw ``draw_data``. ``include(cmd_list) -> bool`` selects draw lists (default all)."""
        self._update_textures()
        io = self.io
        dw, dh = io.display_size.x, io.display_size.y
        sx, sy = io.display_framebuffer_scale.x, io.display_framebuffer_scale.y
        fbw, fbh = (int(dw * sx), int(dh * sy)) if fb_size is None else fb_size
        if fbw <= 0 or fbh <= 0:
            return
        ctx = self.ctx
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA,
                          moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        ctx.viewport = (0, 0, fbw, fbh)
        proj = np.array([[2.0 / dw, 0, 0, 0], [0, -2.0 / dh, 0, 0], [0, 0, -1, 0], [-1, 1, 0, 1]],
                        np.float32)
        self.prog["u_proj"].write(proj.tobytes())
        self.prog["u_tex"].value = 0
        for cl in draw_data.cmd_lists:
            if include is not None and not include(cl):
                continue
            vsz = cl.vtx_buffer.size() * imgui.VERTEX_SIZE
            isz = cl.idx_buffer.size() * imgui.INDEX_SIZE
            if vsz > self.vbo.size or isz > self.ibo.size:
                self.vao.release()
                if vsz > self.vbo.size:
                    self.vbo.orphan(max(vsz, self.vbo.size * 2))
                if isz > self.ibo.size:
                    self.ibo.orphan(max(isz, self.ibo.size * 2))
                self._make_vao()
            self.vbo.write(ctypes.string_at(cl.vtx_buffer.data_address(), vsz))
            self.ibo.write(ctypes.string_at(cl.idx_buffer.data_address(), isz))
            for cmd in cl.cmd_buffer:
                if cmd.user_callback is not None if hasattr(cmd, "user_callback") else False:
                    continue
                tid = cmd.tex_ref.get_tex_id()
                t = self.textures.get(tid)
                if t is not None:
                    t.use(0)
                x0, y0, x1, y1 = cmd.clip_rect.x, cmd.clip_rect.y, cmd.clip_rect.z, cmd.clip_rect.w
                x0, y0, x1, y1 = x0 * sx, y0 * sy, x1 * sx, y1 * sy
                if x1 <= x0 or y1 <= y0:
                    continue
                ctx.scissor = (int(x0), int(fbh - y1), int(x1 - x0), int(y1 - y0))
                self.vao.render(moderngl.TRIANGLES, vertices=cmd.elem_count, first=cmd.idx_offset)
        ctx.scissor = None
        ctx.disable(moderngl.BLEND)


class GlfwPlatform:
    """Minimal GLFW -> ImGui input forwarding. ``want_mouse``/``want_keyboard``
    tell the app whether ImGui consumed the event."""

    def __init__(self, window):
        import glfw
        self.glfw = glfw
        self.window = window
        self.io = imgui.get_io()
        self._t = None
        self.key_map = self._key_map()
        self.user_key = None
        self.user_scroll = None
        self.user_char = None
        self.n_events = 0                 # input events seen (UI cache invalidation)
        glfw.set_key_callback(window, self._on_key)
        glfw.set_char_callback(window, self._on_char)
        glfw.set_cursor_pos_callback(window, self._on_mouse)
        glfw.set_mouse_button_callback(window, self._on_button)
        glfw.set_scroll_callback(window, self._on_scroll)

    def _key_map(self):
        g, K = self.glfw, imgui.Key
        m = {g.KEY_TAB: K.tab, g.KEY_LEFT: K.left_arrow, g.KEY_RIGHT: K.right_arrow,
             g.KEY_UP: K.up_arrow, g.KEY_DOWN: K.down_arrow, g.KEY_PAGE_UP: K.page_up,
             g.KEY_PAGE_DOWN: K.page_down, g.KEY_HOME: K.home, g.KEY_END: K.end,
             g.KEY_INSERT: K.insert, g.KEY_DELETE: K.delete, g.KEY_BACKSPACE: K.backspace,
             g.KEY_SPACE: K.space, g.KEY_ENTER: K.enter, g.KEY_ESCAPE: K.escape,
             g.KEY_KP_ENTER: K.keypad_enter, g.KEY_LEFT_CONTROL: K.left_ctrl,
             g.KEY_RIGHT_CONTROL: K.right_ctrl, g.KEY_LEFT_SHIFT: K.left_shift,
             g.KEY_RIGHT_SHIFT: K.right_shift, g.KEY_LEFT_ALT: K.left_alt,
             g.KEY_RIGHT_ALT: K.right_alt, g.KEY_LEFT_SUPER: K.left_super,
             g.KEY_RIGHT_SUPER: K.right_super}
        for i in range(26):
            m[g.KEY_A + i] = getattr(K, chr(ord("a") + i))
        for i in range(10):
            m[g.KEY_0 + i] = getattr(K, f"_{i}")
        for i in range(12):
            m[g.KEY_F1 + i] = getattr(K, f"f{i + 1}")
        return m

    def _on_key(self, win, key, sc, action, mods):
        self.n_events += 1
        k = self.key_map.get(key)
        down = action != self.glfw.RELEASE
        if k is not None:
            self.io.add_key_event(k, down)
            K = imgui.Key
            if k in (K.left_ctrl, K.right_ctrl):
                self.io.add_key_event(K.mod_ctrl, down)
            if k in (K.left_shift, K.right_shift):
                self.io.add_key_event(K.mod_shift, down)
            if k in (K.left_alt, K.right_alt):
                self.io.add_key_event(K.mod_alt, down)
        if self.user_key and action == self.glfw.PRESS and not self.io.want_capture_keyboard:
            self.user_key(key, mods)

    def _on_char(self, win, ch):
        self.n_events += 1
        if 0 < ch < 0x10000:
            self.io.add_input_character(ch)

    def _on_mouse(self, win, x, y):
        self.io.add_mouse_pos_event(x, y)
        if self.io.want_capture_mouse:   # hover feedback only matters over the UI
            self.n_events += 1

    def _on_button(self, win, button, action, mods):
        self.n_events += 1
        if button < 5:
            self.io.add_mouse_button_event(button, action == self.glfw.PRESS)

    def _on_scroll(self, win, dx, dy):
        self.n_events += 1
        self.io.add_mouse_wheel_event(dx, dy)
        if self.user_scroll and not self.io.want_capture_mouse:
            self.user_scroll(dx, dy)

    def new_frame(self):
        g = self.glfw
        w, h = g.get_window_size(self.window)
        fw, fh = g.get_framebuffer_size(self.window)
        self.io.display_size = imgui.ImVec2(w, h)
        if w > 0 and h > 0:
            self.io.display_framebuffer_scale = imgui.ImVec2(fw / w, fh / h)
        t = g.get_time()
        self.io.delta_time = max(t - self._t, 1e-4) if self._t else 1 / 60
        self._t = t
