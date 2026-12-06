"""=====================  GPU-OPTIONAL CODE LIVES HERE  =====================

Everything in agsim runs on CPU by default (target: 4-core laptop, no GPU,
software OpenGL). Code that *can* use a GPU must:

  1. live in this package (agsim/gpu/) or be guarded by ``gpu_enabled()``,
  2. have a CPU fallback with identical semantics (verified by tests),
  3. be switched on only by config ``compute.gpu: true`` or env AGSIM_GPU=1.

Current GPU-capable sections:
  * agsim.gpu.raycast_torch  – batched visibility / LiDAR ray casting
  * torch model training/inference in agsim.control.brains.* (device() below)
"""
from __future__ import annotations

import os

_FORCE: bool | None = None


def set_gpu(enabled: bool | None) -> None:
    global _FORCE
    _FORCE = enabled


def gpu_enabled() -> bool:
    if _FORCE is not None:
        want = _FORCE
    else:
        want = os.environ.get("AGSIM_GPU", "0") == "1"
    if not want:
        return False
    try:
        import torch
        return bool(torch.cuda.is_available() or getattr(torch.backends, "mps", None)
                    and torch.backends.mps.is_available())
    except ImportError:
        return False


def device():
    """torch.device to use for ML. CPU unless GPU explicitly enabled & present."""
    import torch
    if gpu_enabled():
        return torch.device("cuda" if torch.cuda.is_available() else "mps")
    return torch.device("cpu")
