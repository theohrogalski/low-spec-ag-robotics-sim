"""Deterministic, independent random streams per subsystem.

A run is fully reproducible from one integer seed. Each consumer asks for a
named stream; streams are independent so adding a sensor does not change the
orchard that gets generated.
"""
from __future__ import annotations

import hashlib

import numpy as np


class RNGHub:
    def __init__(self, seed: int = 0):
        self.seed = int(seed)
        self._streams: dict[str, np.random.Generator] = {}

    def get(self, name: str) -> np.random.Generator:
        if name not in self._streams:
            h = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
            ss = np.random.SeedSequence([self.seed, h])
            self._streams[name] = np.random.default_rng(ss)
        return self._streams[name]
