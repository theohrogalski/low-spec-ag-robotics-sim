"""YAML scenario configs with dotted command-line overrides.

    cfg = load_config("configs/scenarios/orchard_default.yaml",
                      overrides=["fleet.drones.count=4", "brains.ground.type=llm"])

Configs may ``extends: other.yaml`` (deep-merged, relative path).
"""
from __future__ import annotations

import copy
import os
from typing import Any

import yaml


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _parse_scalar(s: str) -> Any:
    return yaml.safe_load(s)


def set_dotted(cfg: dict, key: str, value: Any) -> None:
    parts = key.split(".")
    d = cfg
    for p in parts[:-1]:
        if isinstance(d, list):
            d = d[int(p)]
        else:
            d = d.setdefault(p, {})
    last = parts[-1]
    if isinstance(d, list):
        d[int(last)] = value
    else:
        d[last] = value


def get_dotted(cfg: dict, key: str, default=None):
    d = cfg
    for p in key.split("."):
        if isinstance(d, list):
            try:
                d = d[int(p)]
            except (ValueError, IndexError):
                return default
        elif isinstance(d, dict) and p in d:
            d = d[p]
        else:
            return default
    return d


def load_config(path: str | None = None, overrides: list[str] | None = None,
                data: dict | None = None) -> dict:
    cfg: dict = {}
    if path:
        with open(path) as f:
            cfg = yaml.safe_load(f) or {}
        if "extends" in cfg:
            parent = os.path.join(os.path.dirname(path), cfg.pop("extends"))
            cfg = deep_merge(load_config(parent), cfg)
    if data:
        cfg = deep_merge(cfg, data)
    for ov in overrides or []:
        k, _, v = ov.partition("=")
        set_dotted(cfg, k.strip(), _parse_scalar(v))
    return cfg
