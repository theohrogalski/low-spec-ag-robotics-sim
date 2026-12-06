# control-learning work log
## Current state            (rewrite in place)
- Done:
  - agsim/control/learning/pick_env.py — vectorised PickEnv (OBS_DIM=27, ACT_DIM=5), ~54k env-steps/s; make_obs(), evaluate().
  - agsim/control/learning/expert.py — ScriptedExpert (≈96-98% success, ~0 knock-offs), collect_demos() (recorder format, DART noise w/ clean labels).
  - agsim/control/learning/ppo.py — PPO (GAE, clip, entropy, value clip, obs norm, KL stop, final_obs bootstrap on timeouts).
  - agsim/control/learning/sanity_envs.py — BanditEnv, LQREnv (Riccati optimal gain). Verified: bandit → (0.398,-0.294) vs (0.4,-0.3); LQR gain 0.577 vs K*=0.588 (lam=1.0, 80 iters, ~11 s).
  - agsim/control/learning/checkpoint.py — save/load/resolve under models/ (missing → warning + None).
  - scripts/train_ppo.py → models/ppo_pick.pt + models/ppo_pick_curve.csv (170 s run): random 1.8% success, expert 97.6%, PPO 100% success / 81% clean.
  - agsim/control/learning/datasets.py — recorder-format npz load/save, chunk_indices, split_episodes.
  - agsim/control/learning/diffusion.py — NoiseSchedule(linear/cosine), Denoiser (FiLM res-MLP), DiffusionPolicy (DDPM train, DDIM/DDPM sample), ChunkPolicy, train_diffusion, action_mse.
  - agsim/control/learning/vla_model.py — TinyVLA, WordTokenizer, ActionTokenizer, preprocess_image (untested yet).
- In progress: scripts/train_diffusion.py — first trial was slow/timed out (machine load ~7); profiling training speed.
- Last test run: none yet (no pytest files written).
## Next steps               (ordered; rewrite in place)
1. Diffusion: profile, train (≤2 min), verify val MSE + closed-loop success; save models/diffusion_pick.pt.
2. vla_data.py (synthetic renderer + instructions), scripts/train_vla.py, models/vla_tiny.pt.
3. vla_adapters.py: VLAAdapter interface (predict(image, instruction, proprio)->chunk), ActionNormalizer, TemporalEnsembler, builtin / openvla_http / openpi (stdlib websocket + msgpack-numpy codec) / lerobot (lazy import) + fallback.
4. Brains: agsim/control/brains/{rl,diffusion,vla}.py (@register, torch imported lazily, random init + warning if checkpoint missing).
5. tests/unit/control_learning/*.py (<30 s each), docs/teams/control_learning.md, pyproject vla-local extra.
## Decisions & rationale    (append)
- World orchard interact() not available at start → pick physics implemented from world/base.py docstring; PickEnv.set_fruit_population(FruitField) resamples fruit params from the world for consistency. World crops.py (apple detach_mean 21 N, bend 0.5) is consistent with PickEnv defaults (F_ax 26-12*ripeness, bend U(0.4,0.75)).
- Added rigid-branch axis direction to the obs (dims 24:27) — a branch detector gives a line; makes avoidance well-posed (expert 76%→96%).
- Bruise penalty 10*bruise (was 2) so PPO trades approach speed vs damage.
- LQR oracle uses lam=1.0 (less critic bias): gain error 2% vs 7.5% with lam=0.95.
- openpi: websockets/msgpack not installed → implement minimal RFC6455 client + msgpack subset (use msgpack lib if present).
## Contract requests / cross-team notes   (append)
- control-classical: please add ctx['ee_controller']=='rl' hook in PickFruitSkill calling a learned controller (agsim.control.brains.rl.PickPolicyController.command(...)).
- brains/__init__.py owner: import rl, diffusion, vla (they import torch lazily).
- runtime recorder: dataset format runs/<run>/dataset/*.npz with obs_*, action, episode_id, t (see datasets.py docstring).
## Journal                  (append, newest last, timestamped `date -Is`)
- 2026-12-05T20:55:07-05:00 — log created; pick_env, expert, PPO (+oracles), checkpoint, train_ppo (+trained ckpt), datasets, diffusion, vla_model written.
