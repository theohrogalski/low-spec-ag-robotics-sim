"""``rl`` brain: PPO pick policy (trained on PickEnv) inside the classical skill
executive. OWNER: control-learning.

    brain: {type: rl, checkpoint: ppo_pick.pt, override: true,
            rl_phases: [servo, grasp, detach], decider: fsm}

The PPO actor (MLP 27-64-64-5, tanh, deterministic mean action) replaces the
ee/tool command of ``pick_fruit`` during the final approach, grasp and
detachment (see agsim.control.learning.pick_brain). Missing checkpoint ->
random init + warning (the brain still runs). torch is imported lazily.
"""
from __future__ import annotations

import warnings

from agsim.control.learning.pick_brain import LearnedPickBrain
from agsim.core.registry import register


@register("brain", "rl")
class RLBrain(LearnedPickBrain):
    policy_kind = "rl"

    def make_controller(self, cfg):
        from agsim.control.learning.pick_controller import PickPolicyController, load_ppo_policy
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            fn, self.model, self.loaded = load_ppo_policy(cfg.get("checkpoint", "ppo_pick.pt"))
        for x in w:
            warnings.warn(f"[rl] {x.message}")
        return PickPolicyController(fn, control_hz=self.control_hz, close_dist=float(cfg.get("close_dist", 0.07)))
