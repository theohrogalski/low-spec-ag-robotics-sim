"""Plugin registry: the mechanism behind every "architecture switch-out".

Every swappable component registers itself under a (category, name) key:

    @register("brain", "fsm")
    class FSMBrain(Brain): ...

and is built from config with ``build("brain", {"type": "fsm", ...})``.

Categories in use:
  environment, robot, sensor, brain, coordinator, allocator, detector,
  bus, recorder, raycaster, renderer_backend, llm_backend
"""
from __future__ import annotations

import importlib
from typing import Any, Callable

_REGISTRY: dict[str, dict[str, Any]] = {}

# Modules imported lazily the first time a category is looked up, so that
# heavy deps (torch, rclpy, moderngl) are only loaded if actually used.
_PROVIDERS: dict[str, list[str]] = {
    "environment": ["agsim.world.orchard"],
    "robot": ["agsim.robots"],
    "sensor": ["agsim.sensors"],
    "brain": ["agsim.control.brains"],
    "coordinator": ["agsim.coordination"],
    "allocator": ["agsim.coordination"],
    "detector": ["agsim.sensors"],
    "bus": ["agsim.core.bus", "agsim.ros.bus"],
    "recorder": ["agsim.data"],
    "raycaster": ["agsim.sensors.raycast", "agsim.sensors.raycast.numba_backend",
                  "agsim.sensors.raycast.native_backend"],  # torch: agsim/gpu (opt-in)
    "llm_backend": ["agsim.control.llm"],
}


def register(category: str, name: str) -> Callable:
    def deco(obj):
        _REGISTRY.setdefault(category, {})[name] = obj
        obj._registry_name = name
        return obj
    return deco


def _load_providers(category: str) -> None:
    for mod in _PROVIDERS.get(category, []):
        try:
            importlib.import_module(mod)
        except ImportError as e:  # optional deps missing: surface at lookup
            _REGISTRY.setdefault("_import_errors", {})[mod] = repr(e)


def lookup(category: str, name: str):
    if name not in _REGISTRY.get(category, {}):
        _load_providers(category)
    try:
        return _REGISTRY[category][name]
    except KeyError:
        avail = sorted(_REGISTRY.get(category, {}))
        errs = _REGISTRY.get("_import_errors", {})
        raise KeyError(
            f"No {category!r} named {name!r}. Available: {avail}. "
            f"Import errors: {errs}") from None


def available(category: str) -> list[str]:
    _load_providers(category)
    return sorted(_REGISTRY.get(category, {}))


def build(category: str, cfg: dict | str | None, **kwargs):
    """Instantiate a registered component. ``cfg`` is either a name or a
    dict with a ``type`` key; other keys go to the constructor as ``cfg``."""
    if cfg is None:
        raise ValueError(f"no config for {category}")
    if isinstance(cfg, str):
        cfg = {"type": cfg}
    cls = lookup(category, cfg["type"])
    return cls(cfg=dict(cfg), **kwargs)
