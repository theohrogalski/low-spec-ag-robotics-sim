"""Inter-robot communication model (range, latency, packet drop).  OWNER: runtime.

The model is deliberately simple and deterministic under seed:

* **range** (m): a link i<->j exists iff the 3-D distance between the two
  robots (or robot and base station) is <= ``range``. ``range <= 0`` or
  ``inf`` means unlimited.
* **latency** (s): every delivered message arrives ``latency`` seconds after
  it was sent (constant; jitter optional via ``latency_jitter`` uniform
  [0, jitter]).
* **drop_prob**: each message on each link is independently lost with this
  probability (Bernoulli).

Used by
  * the Simulation to fill ``Observation.peers`` (robots periodically
    broadcast their *estimated* pose / kind / status at ``broadcast_hz``),
  * the ``auction`` allocator (CBBA-lite consensus only exchanges bids along
    links of the communication graph),
  * the ``market`` coordinator (robots out of range of the base station keep
    their current queue and receive no new tasks).
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(order=True)
class _Pending:
    deliver_t: float
    seq: int
    dst: str = field(compare=False)
    src: str = field(compare=False)
    payload: Any = field(compare=False)


class CommModel:
    """Range / latency / drop model.

    Parameters (cfg dict): ``range`` (m, default inf), ``latency`` (s, default 0),
    ``latency_jitter`` (s, default 0), ``drop_prob`` (0..1, default 0),
    ``broadcast_hz`` (peer state broadcast rate, default 10).
    ``rng``: numpy Generator (use ``RNGHub.get("comm")`` for determinism).
    """

    def __init__(self, cfg: dict | None = None, rng: np.random.Generator | None = None):
        cfg = dict(cfg or {})
        r = cfg.get("range", float("inf"))
        self.range = float("inf") if (r is None or float(r) <= 0) else float(r)
        self.latency = float(cfg.get("latency", 0.0) or 0.0)
        self.latency_jitter = float(cfg.get("latency_jitter", 0.0) or 0.0)
        self.drop_prob = float(cfg.get("drop_prob", 0.0) or 0.0)
        self.broadcast_hz = float(cfg.get("broadcast_hz", 10.0))
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self._queue: list[_Pending] = []
        self._seq = 0
        self.sent = 0
        self.dropped = 0
        self.delivered = 0

    # ------------------------------------------------------------ topology
    def in_range(self, p_a, p_b) -> bool:
        if not np.isfinite(self.range):
            return True
        d = np.asarray(p_a, float)[:3] - np.asarray(p_b, float)[:3]
        return float(d @ d) <= self.range * self.range

    def adjacency(self, positions: np.ndarray, sample_drops: bool = False) -> np.ndarray:
        """(n,n) bool link matrix for robot positions (n,3) (diag False).
        With ``sample_drops`` each undirected link is additionally kept with
        probability 1-drop_prob (one consensus round)."""
        P = np.asarray(positions, float).reshape(-1, 3)
        n = P.shape[0]
        if np.isfinite(self.range):
            d2 = np.sum((P[:, None, :] - P[None, :, :]) ** 2, axis=-1)
            A = d2 <= self.range ** 2
        else:
            A = np.ones((n, n), bool)
        np.fill_diagonal(A, False)
        if sample_drops and self.drop_prob > 0 and n > 1:
            keep = self.rng.random((n, n)) >= self.drop_prob
            keep = np.triu(keep, 1)
            keep = keep | keep.T
            A &= keep
        return A

    @staticmethod
    def components(A: np.ndarray) -> list[list[int]]:
        """Connected components of an adjacency matrix (BFS)."""
        n = A.shape[0]
        seen = np.zeros(n, bool)
        comps = []
        for s in range(n):
            if seen[s]:
                continue
            stack, comp = [s], []
            seen[s] = True
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in np.nonzero(A[u] & ~seen)[0]:
                    seen[v] = True
                    stack.append(int(v))
            comps.append(sorted(comp))
        return comps

    # ------------------------------------------------------------ messaging
    def send(self, t: float, src: str, dst: str, p_src, p_dst, payload) -> bool:
        """Queue a message; returns False if it was dropped / out of range."""
        self.sent += 1
        if not self.in_range(p_src, p_dst):
            self.dropped += 1
            return False
        if self.drop_prob > 0 and self.rng.random() < self.drop_prob:
            self.dropped += 1
            return False
        lat = self.latency
        if self.latency_jitter > 0:
            lat += float(self.rng.random()) * self.latency_jitter
        self._seq += 1
        heapq.heappush(self._queue, _Pending(t + lat, self._seq, dst, src, payload))
        return True

    def deliver(self, t: float) -> list[tuple[str, str, Any]]:
        """Pop all messages with deliver time <= t: [(dst, src, payload)]."""
        out = []
        q = self._queue
        while q and q[0].deliver_t <= t + 1e-12:
            m = heapq.heappop(q)
            out.append((m.dst, m.src, m.payload))
        self.delivered += len(out)
        return out

    def reset(self) -> None:
        self._queue.clear()
        self._seq = 0
        self.sent = self.dropped = self.delivered = 0

    def stats(self) -> dict:
        return {"sent": self.sent, "dropped": self.dropped, "delivered": self.delivered,
                "in_flight": len(self._queue)}
