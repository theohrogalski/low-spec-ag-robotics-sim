"""Brain plug-ins. Importing this package registers every available brain.

Classical (control-classical): fsm, bt, mpc, hybrid.  Learning / agentic
team brains are optional: an ImportError (missing torch, module not written
yet) leaves the registry usable; the error is recorded in IMPORT_ERRORS.
"""
import importlib

from agsim.control.brains import bt, fsm, hybrid, mpc  # noqa: F401

IMPORT_ERRORS: dict = {}
for _m in ("rl", "diffusion", "vla", "llm"):
    try:
        importlib.import_module(f"agsim.control.brains.{_m}")
    except ImportError as _e:  # optional
        IMPORT_ERRORS[_m] = repr(_e)
