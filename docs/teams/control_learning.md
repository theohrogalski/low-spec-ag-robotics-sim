# Control: learning (PPO, Diffusion Policy, tiny VLA, open-source VLA adapters)

Code: `agsim/control/learning/` (models, environments, adapters) and `agsim/control/brains/{rl,diffusion,vla}.py`
(registered brains). Training scripts are in `scripts/train_{ppo,diffusion,vla}.py` and checkpoints in `models/`.
Everything is CPU-only (torch, `torch.set_num_threads(2)`). `torch_setup.py` turns off mkldnn on aarch64,
which makes a small `nn.Linear` about 100× faster (530 µs → 5 µs).

## 1. What is in it

| brain | what learns | what stays classical | checkpoint |
|---|---|---|---|
| `rl` | PPO actor (MLP 27-64-64-5, tanh). Default: the detachment pull (direction + force ramp) in pick_fruit's `detach` phase. `rl_phases: [servo, grasp, detach]` gives the whole pick | navigation, scanning, tasks, unload, plus by default approach and grasp (SkillBrain + `decider`, default fsm) | `models/ppo_pick.pt` (12,299 params, 56 kB) |
| `diffusion` | Diffusion Policy (DDPM-trained, 10-step DDIM, 8-step chunks, 4 executed) imitating the scripted expert, with the same phase options | same | `models/diffusion_pick.pt` (174,696 params, 714 kB) |
| `vla` | TinyVLA: 64×64 image patches + instruction words + proprio → transformer → skill/side/target point (skill mode) or ee7 action chunk (ee mode); or an **open-source VLA** through an adapter | skill mode: the chosen skill runs on the classical executive | `models/vla_tiny.pt` (166,284 params, 687 kB) |

All three are hot-swappable like any brain (`sim.set_brain(rid, "rl")`). Learned pick controllers also
take a `decider:`. For example, `{type: rl, decider: llm}` puts PPO on the grasp and an LLM on the plan
(see `docs/teams/control_agentic.md` §7). A `vla` decider for `hybrid` is registered too.

### PickEnv (`pick_env.py`): vectorised pick micro-environment
* One fruit on a pendulum stem, with wind, cluster neighbours, an optional rigid branch, bruising and slip.
* Numpy lock-step across `n_envs` gives roughly 10⁴–10⁵ steps/s on one core.
* OBS_DIM 27, ACT_DIM 5 (dxyz, grip, pull force).
* The detach criterion **is the world's**: `required_force(F, b, cosθ)` equals
  `agsim.world.orchard.env.detach_threshold_force` (rtol 1e-9, tested).
* `set_fruit_population(FruitField)` resamples fruit parameters from a real orchard.
* `ScriptedExpert` gives the demonstrations.

### Sim integration (`pick_controller.py`, `pick_brain.py`)
`PickPolicyController` latches an approach frame per target (PickEnv approaches along +x) and maps
actions to a `Command`. `LearnedPickBrain` overrides only the ee target and tool of the running
`pick_fruit` (also inside `pick_visible`). The skill's base twist and its detection-based
success/failure monitoring stay.

Integration findings (2026-12-06), from the closed-loop harness test and the real `Simulation`:
1. **Sim-to-sim gap in approach and grasp.** PickEnv gives the policy the exact fruit position. In the
   simulator the pick skill's tracked fruit position is off by several cm (sensing plus localisation);
   even the classical grasp closes on air at 3.7 cm tracker distance and relies on its slow along-axis
   servo. With the full learned pick (`rl_phases: [servo, grasp, detach]`) the policies stall about 8 cm
   out or hand over to grasp too early, and the skill retreats (`blocked` / `missed`). The **default is
   therefore `rl_phases: [detach]`**: the learned policy does the pull (its advantage in PickEnv: higher
   success and fewer knock-offs than a fixed pull), and approach and grasp stay classical. Both variants
   are in `docs/results/brains_comparison.md` (`rl` vs `rl_full`).
2. The policy's `close` is passed on only within `close_dist` (0.07 m: apple radius plus the robot's
   `grasp_margin`). A `close` during the skill's `servo` hands the skill over to its `grasp` phase, so its
   bookkeeping (holding → detach → stow, miss → retreat) sees the grasp. Without this, grasp and detach
   happened unseen and the skill reported `knocked_off`.
3. **Release veto:** a learned `open` while a fruit is held in grasp/detach is replaced by the classical
   command (`n_release_vetoes`). In the real sim, PPO once let go of an attached fruit
   (`released_on_tree`), which the skill had counted as a pick.

## 2. Training results (CPU, 2 threads)

| model | training | result |
|---|---|---|
| PPO (`scripts/train_ppo.py --seconds 170`) | 1.47 M env steps, 171 s, 64 envs | eval n=500: **success 0.998** (expert 0.96, random 0.012); clean (no knock-off) 0.73 (expert 0.75); mean episode length **8.6 steps vs expert 22.2**; knocked 0.26/ep (expert 0.24). Learning curve: `models/ppo_pick_curve.csv` |
| Diffusion (`scripts/train_diffusion.py`) | 400 expert episodes (+0.15 action noise), 7,291 rows, 230 epochs, 150 s | held-out action MSE **0.027** (action variance 0.126); closed loop **85%** success vs expert 97% (n=300); 2.98 ms per chunk (10 DDIM steps) |
| TinyVLA (`scripts/train_vla.py --seconds 300`) | 6,000 synthetic scenes (96×72 renderer `vla_data.py`, templated instructions), 29 epochs, 423 s | val: skill acc **1.00**, side acc **1.00**, target point error **4.1 px**, ee-direction cosine 0.91. **Language ablation:** empty instruction → skill acc 0.055; left/right swapped → side acc 0.00, target moves to the other tree in >90%; **1.1 ms** inference (1 thread) |

Inference latency (1 thread): PPO 0.03 ms per action, diffusion 3 ms per 8-step chunk (about 0.75 ms per
executed step), TinyVLA 1.1 ms.

## 3. Open-source VLAs (`vla_adapters.py`)
Each backend maps its native action to the canonical **ee7** `[dx,dy,dz, droll,dpitch,dyaw, grip∈[-1,1]]`
through `ActionNormalizer` (mean/std, min/max or OpenVLA/openpi q01/q99) and `ActionMapping` (index map,
scale, gripper convention, frame). Chunks run through `ChunkExecutor`: either receding horizon, or ACT
temporal ensembling with `w_i = exp(-m·i)`. If a backend is unreachable you get one warning, then
`fallback: builtin | hold`, and the brain retries after `retry_s`. The brain never raises.

| backend | how to run it for real | brain cfg |
|---|---|---|
| `openvla_http` | OpenVLA REST server: `python vla-scripts/deploy.py --openvla_path openvla/openvla-7b` (port 8000; needs a GPU with ~16 GB) | `{type: vla, vla_backend: openvla_http, backend_cfg: {url: http://HOST:8000/act, unnorm_key: bridge_orig}}` (or `AGSIM_OPENVLA_URL`) |
| `openpi` | Physical Intelligence openpi policy server: `uv run scripts/serve_policy.py policy:checkpoint --policy.config=pi0_fast_droid --policy.dir=gs://openpi-assets/checkpoints/pi0_fast_droid` (websocket :8000) | `{type: vla, vla_backend: openpi, backend_cfg: {url: ws://HOST:8000}}` (or `AGSIM_OPENPI_URL`); the stdlib websocket + msgpack client works without extra packages |
| `lerobot` | In process: `pip install -e .[vla-local]`, which installs lerobot, websockets and msgpack | `{type: vla, vla_backend: lerobot, backend_cfg: {repo_id: lerobot/smolvla_base, camera_key: observation.images.front}}` |
| `builtin` | TinyVLA, offline, default | `{type: vla, checkpoint: vla_tiny.pt, mode: skill \| ee}` |

External backends always run in `ee` mode. Give the robot camera pixels: cameras render only with
`sensors: {camera: {render_images: true}}` in the fleet entry (`configs/scenarios/mixed_brains.yaml` does
this for the VLA drone). Without an image, the VLA skill decider lets the classical FSM decide. The
instruction comes from the fleet entry `instruction:`, the brain's `instruction:` or the scenario's
`instruction:`.

## 4. Verification
Command: `pytest -q tests/unit/control_learning` gives **61 passed in about 12 s**. Every file is under 10 s.

| file | oracle / property |
|---|---|
| `test_pick_env.py` | API and auto-reset; determinism under seed; **detach criterion == world model** (`detach_threshold_force`, rtol 1e-9) plus analytic optimum `atan(1/b)`; pendulum period vs `2π√(L/g)` (2%, both raw and through `env.step`); expert ≫ random; excess constant force knocks off more neighbours; FruitField resampling; obs layout and demo format |
| `test_ppo.py` | bandit converges to the optimum (±0.05); **discounted LQR gain vs the Riccati solution** (closed form 0.5884, within 10%); GAE vs a slow explicit reference (and λ=1 equals Monte Carlo); running normalisation vs numpy; shipped checkpoint success > 0.8 and > random + 0.6 |
| `test_diffusion.py` | noise schedule properties (strictly decreasing ᾱ, ᾱ_T < 0.05, betas in (0,1), ᾱ = Πα) for linear and cosine with T ∈ {10, 50, 1000}. This found and fixed linear betas > 1 at small T. Forward noising mean and variance vs theory (n=200k). Two-mode overfit and DDIM determinism. Chunk indices and recorder npz format. Shipped checkpoint: held-out MSE < 0.06 and < ½ variance; closed loop > 75% and within 20 points of the expert |
| `test_vla.py` | word tokenizer (vocab, OOV hash determinism); **action tokenization round trip within half a bin**; renderer labels; tiny-dataset overfit (skill and side acc 1.0); **language conditioning** (ablation and left/right swap, target point moves); latency < 5 ms |
| `test_vla_adapters.py` | normalizer round trips (all conventions, q99); mapping round trip and gripper semantics; temporal ensembler vs a hand oracle; receding and ensemble executor; json_numpy and msgpack codecs; **fake OpenVLA HTTP server** (payload and action mapping, reply variants, failure); **fake openpi websocket server** (RFC 6455 handshake, metadata, msgpack frames); unreachable raises `AdapterUnavailable`; **fake LeRobot policy** (obs dict, mapping); lerobot missing is handled gracefully |
| `test_learned_brains.py` | registry; rl/diffusion/vla **construct without a checkpoint** (warning, `loaded=False`, act runs); **rl and diffusion harvest closed loop** (pull-only and full-pick modes) on the classical test harness with the shipped checkpoints (learned override active, fruit reach the payload); `override: false` is pure classical; VLA ee mode with an unreachable OpenVLA falls back to builtin, and `fallback: hold` holds; VLA skill mode without an instruction runs the tasks; hybrid decider hot swap |

## 5. Known limitations
* PickEnv is a reduced model. Sim-to-sim transfer to the full orchard is verified on the classical harness
  and in smoke runs, but harvest-rate comparisons need the shared pick path to work end to end. As of
  2026-12-06, `fsm` also harvests 0 on `small_test`; see `docs/results/brains_comparison.md`.
* TinyVLA is trained on a synthetic 96×72 renderer, not on the simulator's ray-cast RGB camera. On real
  sim frames it is domain-shifted; it does produce valid skill calls (e.g. `pick_fruit` on a belief id) in
  `mixed_brains.yaml`. Fine-tuning on recorded sim images (`recording.record_images`) is the next step.
* No external VLA was run here (no GPU or servers). The protocols are verified against fake servers and policies.
