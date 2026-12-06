"""Static uniform-grid hash (CSR layout) over fruit rest positions."""
from __future__ import annotations

import numpy as np


class GridHash:
    """Points hashed into cubic cells of size ``cell`` (m).

    Built once from *rest* positions; queries add a caller-supplied margin to
    cover the (bounded) displacement of points since the build, then filter
    exactly with current positions."""

    def __init__(self, pts: np.ndarray, cell: float = 0.5):
        self.cell = float(cell)
        pts = np.asarray(pts, np.float64).reshape(-1, 3)
        self.lo = pts.min(0) - 1e-6 if len(pts) else np.zeros(3)
        ijk = np.floor((pts - self.lo) / self.cell).astype(np.int64)
        self.dims = (ijk.max(0) + 1) if len(pts) else np.ones(3, np.int64)
        key = self._key(ijk)
        order = np.argsort(key, kind="stable")
        self.sorted_keys = key[order]
        self.items = order.astype(np.int64)

    def _key(self, ijk):
        d = self.dims
        return (ijk[..., 0] * d[1] + ijk[..., 1]) * d[2] + ijk[..., 2]

    def candidates(self, p: np.ndarray, radius: float) -> np.ndarray:
        if self.items.size == 0:
            return self.items
        lo = np.floor((np.asarray(p) - radius - self.lo) / self.cell).astype(np.int64)
        hi = np.floor((np.asarray(p) + radius - self.lo) / self.cell).astype(np.int64)
        lo = np.maximum(lo, 0); hi = np.minimum(hi, self.dims - 1)
        if np.any(hi < lo):
            return self.items[:0]
        ii, jj, kk = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1),
                                 np.arange(lo[2], hi[2] + 1), indexing="ij")
        keys = self._key(np.stack([ii.ravel(), jj.ravel(), kk.ravel()], 1))
        a = np.searchsorted(self.sorted_keys, keys, "left")
        b = np.searchsorted(self.sorted_keys, keys, "right")
        if keys.size == 1:
            return self.items[a[0]:b[0]]
        return np.concatenate([self.items[x:y] for x, y in zip(a, b)]) if np.any(b > a) else self.items[:0]
