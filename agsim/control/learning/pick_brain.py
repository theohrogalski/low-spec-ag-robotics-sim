"""Shared shell for learned pick brains (``rl`` and ``diffusion``).

``LearnedPickBrain`` is a classical :class:`agsim.control.executive.SkillBrain`
(FSM decider by default, or ``decider:`` like the hybrid brain): navigation,
scanning, unloading and task bookkeeping stay classical. While the running
skill is ``pick_fruit`` (also inside ``pick_visible``) and in one of
``rl_phases`` (default servo, grasp, detach), the ee target and tool part of
the skill's Command are replaced by the learned :class:`PickPolicyController`
(the skill's base twist and its detection-based success/failure monitoring are
kept). ``override: false`` disables the override (pure classical behaviour).

Brain cfg keys: checkpoint (path, relative to models/), override (True),
rl_phases ([servo, grasp, detach]), decider (fsm), plus SkillBrain keys.
"""
from __future__ import annotations

import warnings

import numpy as np

from agsim.control.executive import SkillBrain

DEFAULT_PHASES = ("servo", "grasp", "detach")


def _find_pick_skill(skill):
    """The PickFruitSkill instance currently running (possibly nested)."""
    seen = 0
    while skill is not None and seen < 4:
        if getattr(skill, "name", "") == "pick_fruit" and hasattr(skill, "tracker"):
            return skill
        skill = getattr(skill, "sub", None) or getattr(skill, "child", None) or getattr(skill, "current", None)
        seen += 1
    return None


class LearnedPickBrain(SkillBrain):
    policy_kind = "learned"

    def __init__(self, cfg: dict, robot_id: str = "", spec=None, **kw):
        super().__init__(cfg, robot_id, spec, **kw)
        self.override = bool(cfg.get("override", True))
        self.rl_phases = tuple(cfg.get("rl_phases", DEFAULT_PHASES))
        self.loaded = False
        try:
            self.controller = self.make_controller(cfg)
        except Exception as e:  # noqa: BLE001 - never crash the sim
            warnings.warn(f"[{self.policy_kind}] controller unavailable ({e!r}); classical pick only")
            self.controller, self.override = None, False
        self._active_skill = None
        self.n_override_ticks = 0

    def make_decider(self):
        from agsim.control.brains.hybrid import build_decider
        return build_decider(self.cfg.get("decider", "fsm"), self.cfg)

    def make_controller(self, cfg):          # pragma: no cover - subclasses
        raise NotImplementedError

    def act(self, obs):
        cmd = super().act(obs)
        if not self.override or self.controller is None:
            return cmd
        sk = _find_pick_skill(self.current)
        if sk is None or getattr(sk, "phase", "") not in self.rl_phases:
            self._active_skill = None
            return cmd
        if sk is not self._active_skill:
            self.controller.reset()
            self._active_skill = sk
        try:
            fruit = np.asarray(sk.tracker.predict(obs.t), float)
            fv = np.asarray(getattr(sk.tracker, "v", np.zeros(3)), float)
            nbs = None
            b = obs.belief
            if b is not None and getattr(b, "m", 0) > 0:
                d = np.linalg.norm(np.asarray(b.est_pos) - fruit, axis=1)
                m = (d > 0.03) & (d < 0.12)
                nbs = np.asarray(b.est_pos)[m] if m.any() else None
            grasped = obs.tool_state == "holding" or int(obs.held_fruit) >= 0
            cmd = self.controller.command(obs.t, np.asarray(obs.ee_pos, float), fruit, grasped=grasped,
                                          base=cmd, fruit_vel=fv, neighbours=nbs)
            if sk.phase == "servo" and not grasped and cmd.tool in ("close", "pull"):
                # keep the skill's phase machine in sync: the learned policy steers the ee in
                # servo, the gripper closes only once the skill has switched to 'grasp'
                # (otherwise grasp+detach happen unseen and the skill reports knocked_off).
                cmd.tool, cmd.pull_force = "open", 0.0
            self.n_override_ticks += 1
            self.status_text = f"{self.policy_kind}:{sk.phase} " + self.status_text
            self.trace.append({"t": obs.t, "policy": self.policy_kind, "phase": sk.phase, "tool": cmd.tool,
                               "pull_force": float(cmd.pull_force)})
            del self.trace[:-50]
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"[{self.policy_kind}] override failed ({e!r}); using classical command")
        return cmd
