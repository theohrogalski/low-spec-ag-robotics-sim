"""Demonstration datasets in the agreed *recorder format*.

Format (contract with the runtime team's recorder, see docs/teams/control_learning.md):
``runs/<run>/dataset/*.npz``, each file holding equal-length arrays (N rows =
control ticks) with keys

  obs_<name>   (N, ...) float  observation components (e.g. obs_state (N,27),
               obs_image (N,H,W,3) uint8, obs_proprio (N,P))
  action       (N, A) float32  action taken at that tick
  episode_id   (N,) int64      episode index (unique within the file)
  t            (N,) float64    sim time of the tick (s)
  instruction  (optional) (N,) str or (E,) str
  meta_json    (optional) 0-d str with JSON metadata

Rows of one episode are contiguous and ordered by ``t``. Loading several files
offsets episode ids so they stay unique.
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np


def save_npz(path, data: dict, meta: dict | None = None) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    out = dict(data)
    if meta is not None:
        out["meta_json"] = np.array(json.dumps(meta))
    np.savez_compressed(p, **out)
    return p


def load_dataset(path_or_glob, obs_keys: list[str] | None = None) -> dict:
    """Load one npz, a directory (``*.npz`` inside, or ``dataset/*.npz``), or a glob.
    Returns dict with the concatenated arrays (episode ids made unique)."""
    p = str(path_or_glob)
    if os.path.isdir(p):
        files = sorted(glob.glob(os.path.join(p, "*.npz"))) or sorted(glob.glob(os.path.join(p, "dataset", "*.npz")))
    else:
        files = sorted(glob.glob(p))
    if not files:
        raise FileNotFoundError(f"no npz files at {p}")
    parts, off = [], 0
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files if k != "meta_json"}
        for k in ("action", "episode_id", "t"):
            if k not in d:
                raise KeyError(f"{f}: missing required key {k!r}")
        keys = obs_keys or sorted(k for k in d if k.startswith("obs_"))
        if not keys:
            raise KeyError(f"{f}: no obs_* keys")
        ep = d["episode_id"].astype(np.int64)
        _, ep = np.unique(ep, return_inverse=True)
        d["episode_id"] = ep + off
        off = int(d["episode_id"].max()) + 1
        parts.append({k: d[k] for k in keys + ["action", "episode_id", "t"]
                      + (["instruction"] if "instruction" in d and len(d["instruction"]) == len(ep) else [])})
    return {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}


def flat_obs(d: dict, obs_keys: list[str] | None = None) -> np.ndarray:
    """Concatenate non-image obs_* arrays (sorted key order) into (N, D) float32."""
    keys = obs_keys or sorted(k for k in d if k.startswith("obs_") and d[k].ndim <= 2)
    return np.concatenate([d[k].reshape(len(d[k]), -1).astype(np.float32) for k in keys], 1)


def chunk_indices(episode_id: np.ndarray, horizon: int) -> np.ndarray:
    """For each row i, indices of the next ``horizon`` rows of the same episode,
    padded by repeating the episode's last row: (N, horizon) int64."""
    n = episode_id.size
    idx = np.arange(n)[:, None] + np.arange(horizon)[None, :]
    # last index of each row's episode (episodes are contiguous)
    change = np.r_[episode_id[1:] != episode_id[:-1], True]
    ends = np.nonzero(change)[0]
    ep_end = ends[np.searchsorted(ends, np.arange(n))]
    return np.minimum(idx, ep_end[:, None])


def split_episodes(d: dict, frac_val: float = 0.2, seed: int = 0) -> tuple[dict, dict]:
    eps = np.unique(d["episode_id"])
    rng = np.random.default_rng(seed)
    val = set(rng.choice(eps, max(1, int(len(eps) * frac_val)), replace=False).tolist())
    m = np.array([e in val for e in d["episode_id"]])
    return {k: v[~m] for k, v in d.items()}, {k: v[m] for k, v in d.items()}
