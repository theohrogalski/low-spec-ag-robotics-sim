"""``diffusion`` brain: Diffusion Policy (DDPM-trained, DDIM-sampled action
chunks) imitating the scripted PickEnv expert, inside the classical skill
executive. OWNER: control-learning.

    brain: {type: diffusion, checkpoint: diffusion_pick.pt, infer_steps: 10,
            n_action_steps: 4, override: true, decider: fsm}

Executes ``n_action_steps`` of each 8-step chunk before re-sampling.
Missing checkpoint -> random init + warning. torch is imported lazily.
"""
from __future__ import annotations

import warnings

from agsim.control.learning.pick_brain import LearnedPickBrain
from agsim.core.registry import register


@register("brain", "diffusion")
class DiffusionBrain(LearnedPickBrain):
    policy_kind = "diffusion"

    def make_controller(self, cfg):
        from agsim.control.learning.pick_controller import PickPolicyController, load_diffusion_policy
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            fn, self.model, self.loaded = load_diffusion_policy(cfg.get("checkpoint", "diffusion_pick.pt"),
                                                                cfg.get("infer_steps"), cfg.get("n_action_steps"))
        for x in w:
            warnings.warn(f"[diffusion] {x.message}")
        return PickPolicyController(fn, control_hz=self.control_hz, close_dist=float(cfg.get("close_dist", 0.07)))
