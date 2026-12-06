# control-learning work log
## Current state            (rewrite in place)
- Done (all under agsim/control/learning/ unless noted):
  - pick_env.py (PickEnv, OBS_DIM=27, ACT_DIM=5; detach criterion == world detach_threshold_force, err 2e-13), expert.py (ScriptedExpert ~98%), ppo.py, sanity_envs.py, checkpoint.py, datasets.py (recorder npz format), diffusion.py, vla_model.py (TinyVLA 158k params, 1.07 ms), vla_data.py (synthetic renderer 96x72), vla_adapters.py (builtin/openvla_http/openpi/lerobot + ActionNormalizer/ActionMapping/TemporalEnsembler/ChunkExecutor, stdlib websocket+msgpack), pick_controller.py (PickPolicyController, loaders), pick_brain.py (LearnedPickBrain: SkillBrain + learned override in pick_fruit phases servo/grasp/detach), torch_setup.py (aarch64 mkldnn off: Linear 530us -> 5us).
  - agsim/control/brains/rl.py, diffusion.py, vla.py — registered; construct with missing ckpt (warning).
  - models/diffusion_pick.pt (175k params, val MSE 0.025 vs var 0.124, closed-loop 85.7% vs expert 98.7%, 1.7 ms/chunk).
  - scripts/train_ppo.py, train_diffusion.py, train_vla.py.
  - Sim smoke (small_test.yaml, harvester brain=rl, 120 s): runs, override active 207 ticks; 0 harvested — but fsm baseline also 0 in 120 s (integration-level).
- In progress (background): scripts/train_vla.py --seconds 300 -> models/vla_tiny.pt; scripts/train_ppo.py --seconds 170 (retrain on aligned physics) -> models/ppo_pick.pt.
- Last test run: none yet (pytest files not written).
## Next steps               (ordered; rewrite in place)
1. Collect VLA + PPO results; retrain VLA longer if target grounding weak.
2. tests/unit/control_learning/: test_pick_env.py, test_ppo.py, test_diffusion.py, test_vla.py, test_vla_adapters.py (fake HTTP/ws servers, fake LeRobot policy), test_brains.py.
3. docs/teams/control_learning.md; pyproject [vla-local] extra.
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
