"""Checkpoint helpers. Checkpoints are ``torch.save`` dicts:
``{'kind': str, 'config': dict, 'state_dict': dict, 'meta': dict}`` stored under
``<repo>/models/`` (``MODELS_DIR``). Relative paths in brain configs resolve
against ``MODELS_DIR`` first, then the CWD."""
from __future__ import annotations

import os
import warnings
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parents[3] / "models"


def resolve(path: str | os.PathLike | None) -> Path | None:
    if not path:
        return None
    p = Path(path)
    if p.is_absolute():
        return p
    for base in (MODELS_DIR, Path.cwd()):
        if (base / p).exists():
            return base / p
    return MODELS_DIR / p


def save(path, kind: str, config: dict, state_dict: dict, meta: dict | None = None) -> Path:
    import torch
    p = resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": kind, "config": config, "state_dict": state_dict, "meta": meta or {}}, p)
    return p


def load(path, kind: str | None = None) -> dict | None:
    """Load a checkpoint dict, or return None (with a warning) if missing/invalid."""
    import torch
    p = resolve(path)
    if p is None or not p.exists():
        warnings.warn(f"[agsim.learning] checkpoint {path!r} not found -> random init", stacklevel=2)
        return None
    try:
        ck = torch.load(p, map_location="cpu", weights_only=False)
    except Exception as e:  # corrupt file
        warnings.warn(f"[agsim.learning] failed to load {p}: {e!r} -> random init", stacklevel=2)
        return None
    if kind and ck.get("kind") != kind:
        warnings.warn(f"[agsim.learning] {p} is a {ck.get('kind')!r} checkpoint, expected {kind!r}", stacklevel=2)
        return None
    return ck


def n_params(module) -> int:
    return int(sum(p.numel() for p in module.parameters()))
