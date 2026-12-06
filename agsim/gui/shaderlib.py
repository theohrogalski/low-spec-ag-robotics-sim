"""GLSL program loader: single-file shaders with VERTEX_SHADER / FRAGMENT_SHADER
sections, a shared ``common.glsl`` chunk, and preprocessor defines per quality."""
from __future__ import annotations

import os

import moderngl

SHADER_DIR = os.path.join(os.path.dirname(__file__), "shaders")
PROGRAMS = ("sky", "ground", "foliage", "bark", "fruit", "robot", "blob", "lines",
            "points", "post", "imgui")
_NO_COMMON = {"post", "imgui"}


def _read(name: str) -> str:
    with open(os.path.join(SHADER_DIR, name), encoding="utf-8") as f:
        return f.read()


def source(name: str, stage: str, defines: dict | None = None) -> str:
    head = ["#version 330 core", f"#define {stage}"]
    for k, v in (defines or {}).items():
        if v is True:
            head.append(f"#define {k}")
        elif v is not False and v is not None:
            head.append(f"#define {k} {v}")
    body = _read(name + ".glsl")
    common = "" if name in _NO_COMMON else _read("common.glsl")
    return "\n".join(head) + "\n" + common + "\n#line 1\n" + body


def build(ctx: moderngl.Context, name: str, defines: dict | None = None) -> moderngl.Program:
    """Compile & link program ``name``. Raises moderngl.Error with the log."""
    return ctx.program(vertex_shader=source(name, "VERTEX_SHADER", defines),
                       fragment_shader=source(name, "FRAGMENT_SHADER", defines))


def set_uniforms(prog: moderngl.Program, values: dict) -> None:
    """Set the uniforms the program actually uses (unused ones are optimised out)."""
    for k, v in values.items():
        u = prog.get(k, None)
        if u is None:
            continue
        if isinstance(v, (bytes, bytearray)):
            u.write(v)
        else:
            u.value = v
