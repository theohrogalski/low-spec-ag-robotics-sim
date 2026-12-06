"""Process-wide torch tweaks for small CPU models (imported by every torch
module of agsim.control.learning).

On aarch64 (this project's target machine) torch's oneDNN/ACL ("mkldnn") path
makes *small* matmuls ~100x slower (nn.Linear 128x128 at batch 1: ~530 us vs
~5 us with mkldnn disabled; measured 2026-12-05, torch 2.15 cpu). We therefore
disable mkldnn on aarch64 unless AGSIM_TORCH_MKLDNN=1. On x86 nothing changes.
"""
from __future__ import annotations

import os
import platform

import torch

_DONE = False


def configure() -> None:
    global _DONE
    if _DONE:
        return
    _DONE = True
    if platform.machine().lower() in ("aarch64", "arm64") and os.environ.get("AGSIM_TORCH_MKLDNN", "0") != "1":
        torch.backends.mkldnn.enabled = False


configure()
