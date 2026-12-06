"""GUI tests (marker ``gui``): need an OpenGL 3.3 context (llvmpipe is fine). Skipped when no
standalone context can be created. llvmpipe is capped at 4 threads (shared machine)."""
import os

import pytest

os.environ.setdefault("LP_NUM_THREADS", "4")

_GL = None


def gl_ok() -> bool:
    global _GL
    if _GL is None:
        try:
            import moderngl
            ctx = moderngl.create_standalone_context(require=330)
            ctx.release()
            _GL = True
        except Exception:  # noqa: BLE001
            _GL = False
    return _GL


def pytest_collection_modifyitems(config, items):
    for it in items:
        if "tests/unit/gui" in str(it.fspath):
            it.add_marker(pytest.mark.gui)
            if not gl_ok():
                it.add_marker(pytest.mark.skip(reason="no OpenGL 3.3 context (moderngl standalone)"))


@pytest.fixture(scope="module")
def gl():
    import moderngl
    ctx = moderngl.create_standalone_context(require=330)
    yield ctx
    ctx.release()
