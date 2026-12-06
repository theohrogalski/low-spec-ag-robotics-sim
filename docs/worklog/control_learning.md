# control-learning work log
## Current state            (rewrite in place)
- 2026-12-06: team retired; continued by Agent B (docs/worklog/agent_ml.md). DONE:
  - models/ppo_pick.pt (success 0.998 vs expert 0.96), diffusion_pick.pt (85% closed loop), vla_tiny.pt (skill/side acc 1.0, lang ablation) — numbers in docs/teams/control_learning.md.
  - tests/unit/control_learning/: test_pick_env, test_ppo, test_diffusion, test_vla, test_vla_adapters, test_learned_brains → 61 passed ~12 s.
  - Fixes: NoiseSchedule linear clamp; PickPolicyController close gated by distance; LearnedPickBrain tool open in servo; openpi ws handshake race (swallowed metadata frame -> hang).
  - docs/teams/control_learning.md; pyproject extra vla-local.
## Next steps               (ordered; rewrite in place)
1. (optional) fine-tune TinyVLA on recorded sim camera frames (domain shift from synthetic renderer).
## Decisions & rationale    (append)
- RL/diffusion brains = SkillBrain (classical nav/tasks) + learned override of ee/tool in pick_fruit phases servo/grasp/detach; controller works in an approach-aligned frame (yaw latched per target) so the -x-trained policy transfers.
- VLA external backends always run in 'ee' mode; skill mode is builtin-only.
- World orchard interact() not available at start → pick physics implemented from world/base.py docstring; PickEnv.set_fruit_population(FruitField) resamples fruit params from the world for consistency. World crops.py (apple detach_mean 21 N, bend 0.5) is consistent with PickEnv defaults (F_ax 26-12*ripeness, bend U(0.4,0.75)).
- Added rigid-branch axis direction to the obs (dims 24:27) — a branch detector gives a line; makes avoidance well-posed (expert 76%→96%).
- Bruise penalty 10*bruise (was 2) so PPO trades approach speed vs damage.
- LQR oracle uses lam=1.0 (less critic bias): gain error 2% vs 7.5% with lam=0.95.
- openpi: websockets/msgpack not installed → implement minimal RFC6455 client + msgpack subset (use msgpack lib if present).
## Contract requests / cross-team notes   (append)
- ALL torch teams (FYI to integrator): on this aarch64 box torch.backends.mkldnn makes small nn.Linear ~100x slower; set torch.backends.mkldnn.enabled=False (see agsim/control/learning/torch_setup.py).
- control-classical: please add ctx['ee_controller']=='rl' hook in PickFruitSkill calling a learned controller (agsim.control.brains.rl.PickPolicyController.command(...)).
- brains/__init__.py owner: import rl, diffusion, vla (they import torch lazily).
- runtime recorder: dataset format runs/<run>/dataset/*.npz with obs_*, action, episode_id, t (see datasets.py docstring).
## Journal                  (append, newest last, timestamped `date -Is`)
- 2026-12-05T20:55:07-05:00 — log created; pick_env, expert, PPO (+oracles), checkpoint, train_ppo (+trained ckpt), datasets, diffusion, vla_model written.
- 2026-12-05T22:09:39-05:00 — diffusion trained (85.7% closed loop); aarch64 mkldnn slowness found & fixed (torch_setup.py); VLA model/data/adapters, pick controller, rl/diffusion/vla brains written; PickEnv detach criterion aligned with world env.py; PPO retraining.
