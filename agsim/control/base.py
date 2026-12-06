"""Brain (per-robot controller) contract. OWNER: control team.

A *Brain* maps an ``Observation`` to a ``Command`` at ``control_hz``. Brains
are fully swappable per robot via config ``brain: {type: <name>, ...}``:

  fsm        classical finite-state machine over the skill library
  bt         behaviour tree over the skill library
  llm        agentic LLM: chooses skills through tool calls (Claude API,
             Ollama, or deterministic offline mock); runs asynchronously at
             low rate while skills execute at control rate
  vla        vision-language-action transformer (torch): camera image +
             language instruction + proprioception -> action chunk
  diffusion  diffusion policy (torch) for end-effector trajectories,
             trained by imitation from recorded demos
  rl         PPO (torch) policy (e.g. pick approach/detach strategy)
  mpc        sampling-based MPC (MPPI) for base / end-effector motion
  hybrid     LLM/VLA on top, classical skills underneath (recommended)

Information hygiene: Brains receive only ``Observation`` (sensor messages,
own state estimate, the shared fleet belief, static prior map). They must
NOT touch ``env`` or other robots' true state. Ground-truth fruit ids inside
Detection are for data association bookkeeping/metrics only.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from agsim.core.types import Pose, Task, Twist
from agsim.robots.base import Command, RobotSpec


@dataclass
class Observation:
    t: float
    robot_id: str
    spec: RobotSpec
    pose_est: Pose                       # from onboard estimator (EKF), not ground truth
    pose_cov: np.ndarray                 # (6,6)
    twist_est: Twist
    battery: float
    payload: int
    payload_capacity: int
    joint_pos: np.ndarray
    ee_pos: np.ndarray                   # from FK on measured joints (estimated frame)
    tool_state: str
    held_fruit: int
    sensors: dict[str, Any]              # sensor name -> latest msg
    new_msgs: dict[str, Any]             # only messages that arrived since last act()
    tasks: list[Task]                    # assigned by coordinator, ordered
    belief: Any                          # agsim.coordination.base.FruitBelief (read-only view)
    prior_map: dict                      # {'lanes','trees','bins','charging','bounds'}
    instruction: str = ""                # natural-language mission (VLA/LLM)
    peers: dict = field(default_factory=dict)  # robot_id -> {'pose': Pose(est), 'kind', 'status'} (comm-shared)


@dataclass
class BrainEvent:
    t: float
    robot_id: str
    kind: str          # task_done | task_failed | fruit_picked | fruit_lost | need_unload
                       # | low_battery | thought | tool_call | help
    task_id: int = -1
    data: dict = field(default_factory=dict)


class Brain(ABC):
    control_hz: float = 20.0

    def __init__(self, cfg: dict, robot_id: str = "", spec: RobotSpec | None = None):
        self.cfg = cfg
        self.robot_id = robot_id
        self.spec = spec
        self.control_hz = float(cfg.get("control_hz", self.control_hz))
        self.outbox: list[BrainEvent] = []     # drained by sim -> coordinator, recorder, GUI
        self.status_text = ""                   # one-line human readable (GUI)
        self.trace: list[dict] = []             # optional rich trace (LLM tool calls, VLA attn)

    def reset(self, obs: Observation) -> None:
        pass

    @abstractmethod
    def act(self, obs: Observation) -> Command:
        ...

    def emit(self, obs: Observation, kind: str, task_id: int = -1, **data) -> None:
        self.outbox.append(BrainEvent(obs.t, self.robot_id, kind, task_id, data))

    def close(self) -> None:
        pass


# ---------------------------------------------------------------- skills
class SkillStatus:
    RUNNING = "running"
    SUCCESS = "success"
    FAILURE = "failure"


class Skill(ABC):
    """Reusable closed-loop behaviour. Used by FSM/BT brains directly and by
    the LLM brain as *tools* (name, description, JSON schema below)."""

    name: str = "skill"
    description: str = ""
    params_schema: dict = {"type": "object", "properties": {}, "required": [],
                           "additionalProperties": False}
    kinds: tuple = ("drone", "tank", "small_4w", "large_4w")   # which robots can run it

    def __init__(self, **params):
        self.params = params
        self.status = SkillStatus.RUNNING
        self.result: dict = {}

    def start(self, obs: Observation) -> None:
        pass

    @abstractmethod
    def tick(self, obs: Observation) -> Command:
        """Return command; set self.status / self.result when finished."""
