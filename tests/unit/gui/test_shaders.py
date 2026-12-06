"""Every shader program compiles and links for every quality preset and variant."""
import pytest

from agsim.gui import shaderlib
from agsim.gui.quality import PRESETS


@pytest.mark.parametrize("preset", list(PRESETS))
def test_all_programs_compile(gl, preset):
    from agsim.gui.renderer import Renderer
    r = Renderer(gl, preset)
    need = {"sky", "ground", "ground_bake", "foliage", "foliage_imp", "foliage_far", "bark", "fruit",
            "robot", "blob", "lines", "points", "post"}
    assert need <= set(r.programs), need - set(r.programs)
    if PRESETS[preset].shadow_map:
        assert {"foliage", "bark", "robot", "fruit", "foliage_imp"} <= set(r.depth_programs)
    r.release()


@pytest.mark.parametrize("defines", [{}, {"ALU_NOISE": True}, {"SHADOWS": True, "OCTAVES": 3},
                                     {"DEPTH_PASS": True}])
def test_variants(gl, defines):
    for name in ("foliage", "bark", "fruit", "robot"):
        shaderlib.build(gl, name, dict(defines)).release()
    shaderlib.build(gl, "foliage", dict(defines, IMPOSTOR=True, IMPOSTOR_FLAT=True)).release()
    shaderlib.build(gl, "imgui").release()


def test_compile_error_is_reported(gl, tmp_path, monkeypatch):
    import moderngl
    monkeypatch.setattr(shaderlib, "_read", lambda n: "void main() { this is not glsl; }")
    with pytest.raises(moderngl.Error):
        shaderlib.build(gl, "post")
