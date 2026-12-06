"""Fleet coordination contract. OWNER: coordination team.

Data flow (drones scout, ground robots harvest, transport robots haul):

  detections (all robots) --> FruitBelief (shared map, data association)
        |                                   |
  BrainEvents ----------------------> Coordinator.update()  --> tasks per robot
                                     (allocator plug-in:
                                      greedy | hungarian | auction (CBBA-lite)
                                      | llm (agentic fleet manager))

Communication can be constrained (range, latency, drop rate) by the
``CommModel`` so decentralised algorithms are meaningfully tested.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from agsim.core.types import Task


class BeliefStatus:
    CANDIDATE = 0     # seen < min_obs times
    CONFIRMED = 1
    ASSIGNED = 2
    PICKED = 3
    FAILED = 4        # attempted and failed (unreachable / blocked) -> may retry w/ other robot
    REJECTED = 5      # deemed false positive


@dataclass
class FruitBelief:
    """Fleet-shared estimate of fruit locations (SoA, grows dynamically).

    est_pos (M,3), cov (M,3,3), n_obs (M,), last_seen (M,), status (M,) int8,
    ripeness (M,), score (M,), tree_id (M,) (nearest tree), gt_id (M,) int32
    (ground-truth id of associated detection majority; METRICS ONLY),
    attempts (M,) int, best_visibility (M,)
    """
    est_pos: np.ndarray
    cov: np.ndarray
    n_obs: np.ndarray
    last_seen: np.ndarray
    status: np.ndarray
    ripeness: np.ndarray
    score: np.ndarray
    tree_id: np.ndarray
    gt_id: np.ndarray
    attempts: np.ndarray
    best_visibility: np.ndarray

    @property
    def m(self) -> int:
        return int(self.est_pos.shape[0])


class Coordinator(ABC):
    def __init__(self, cfg: dict):
        self.cfg = cfg

    @abstractmethod
    def reset(self, prior_map: dict, robots: list[dict]) -> None:
        """robots: [{'id','kind','capabilities','spec'}]"""

    @abstractmethod
    def update(self, t: float, belief: FruitBelief, robot_status: dict[str, dict],
               events: list) -> dict[str, list[Task]]:
        """Return the current task queue for every robot (may be unchanged).
        robot_status[id] = {'pose': Pose (est), 'battery', 'payload',
        'payload_capacity', 'kind', 'busy': bool, 'current_task': id|-1}"""


class Allocator(ABC):
    """Pure assignment algorithm used by coordinators: cost matrix -> assignment."""

    def __init__(self, cfg: dict):
        self.cfg = cfg

    @abstractmethod
    def assign(self, robots: list[dict], tasks: list[Task], cost_fn) -> dict[str, list[Task]]:
        ...
