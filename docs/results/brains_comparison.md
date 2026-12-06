# Brain comparison — small_test.yaml

Generated 2026-12-06T08:30 by `scripts/compare_brains.py` (agsim-sweep machinery). 300 s simulated per run, seeds [1, 2, 3, 4, 5], `brains.harvester` varied (the picker drone and the ground arm); the scout drone keeps fsm. Sweep dir: `runs/sweep_20261206-083004_brains`.

![brains comparison](brains_comparison.png)

Mean ± std over seeds (`–` = undefined, e.g. no picks attempted).

| brain | harvested | harvest_rate_per_hour | picks_reported | pick_failures | pick_success_rate | energy_per_fruit_j | idle_frac | brain_ms_per_act | rt_factor | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| `fsm` | 6.6 ± 3.4 | 79.2 ± 40.6 | 7.2 ± 4.3 | 9.4 ± 2.7 | 0.41 ± 0.15 | 74297 ± 51907 | 0.000 ± 0.000 | 0.10 ± 0.01 | 6.33 ± 0.14 | 0 |
| `llm_mock` | 6.6 ± 4.2 | 79.2 ± 50.1 | 6.8 ± 3.9 | 8.6 ± 2.6 | 0.43 ± 0.19 | 46580 ± 16310 | 0.000 ± 0.000 | 0.10 ± 0.01 | 5.52 ± 0.45 | 0 |
| `rl` | 7.2 ± 4.1 | 86.4 ± 48.8 | 7.4 ± 4.3 | 9.2 ± 3.5 | 0.43 ± 0.22 | 72617 ± 54058 | 0.000 ± 0.000 | 0.11 ± 0.01 | 5.41 ± 0.15 | 0 |
| `diffusion` | 5.2 ± 3.1 | 62.4 ± 37.5 | 5.6 ± 3.2 | 9.4 ± 3.4 | 0.38 ± 0.21 | 89651 ± 50050 | 0.000 ± 0.000 | 0.12 ± 0.01 | 5.00 ± 0.26 | 0 |
| `rl_full` | 1.6 ± 1.9 | 19.2 ± 22.3 | 1.6 ± 1.9 | 7.0 ± 1.8 | 0.17 ± 0.17 | 201297 ± 119542 | 0.000 ± 0.000 | 0.14 ± 0.02 | 4.76 ± 0.15 | 0 |
| `diffusion_full` | 0.4 ± 0.5 | 4.8 ± 5.9 | 0.4 ± 0.5 | 8.6 ± 1.9 | 0.05 ± 0.07 | 353732 ± 8696 | 0.000 ± 0.000 | 0.28 ± 0.05 | 4.52 ± 0.18 | 0 |
| `vla` | 1.2 ± 1.2 | 14.4 ± 14.0 | 1.6 ± 1.4 | 22.2 ± 25.0 | 0.09 ± 0.08 | 217098 ± 110022 | 0.000 ± 0.000 | 0.15 ± 0.02 | 4.01 ± 0.19 | 0 |
| `hybrid_llm` | 5.0 ± 2.8 | 60.0 ± 33.9 | 5.6 ± 2.7 | 10.4 ± 4.6 | 0.35 ± 0.17 | 126291 ± 120615 | 0.000 ± 0.000 | 0.12 ± 0.01 | 4.28 ± 0.27 | 0 |
| `hybrid_vla` | 1.2 ± 1.2 | 14.4 ± 14.0 | 1.6 ± 1.4 | 22.2 ± 25.0 | 0.09 ± 0.08 | 217098 ± 110022 | 0.000 ± 0.000 | 0.14 ± 0.01 | 4.29 ± 0.16 | 0 |

Brains:

* `fsm`: classical FSM decider + classical skills
* `llm_mock`: agentic LLM brain, mock backend (deterministic offline policy)
* `rl`: FSM + PPO detachment pull (learned pull direction/force; classical approach+grasp)
* `diffusion`: FSM + Diffusion Policy detachment pull (classical approach+grasp)
* `rl_full`: FSM + PPO controlling the whole pick (servo, grasp, detach)
* `diffusion_full`: FSM + Diffusion Policy controlling the whole pick (servo, grasp, detach)
* `vla`: TinyVLA skill mode, instruction-driven, rendered camera
* `hybrid_llm`: hybrid: LLM decider (mock) + classical executive
* `hybrid_vla`: hybrid: TinyVLA decider + classical executive

## LLM metrics (`agsim.control.llm.bench.collect_llm_metrics`)

| brain | seed | backend | decisions | tool calls | malformed rate | validator rejections | fallbacks | mean latency (s) |
|---|---|---|---|---|---|---|---|---|
| `hybrid_llm` | 1 | mock:mock-policy-v1 | 17 | 17 | 0.000 | 0 | 0 | 0.0002 |
| `hybrid_llm` | 2 | mock:mock-policy-v1 | 9 | 9 | 0.000 | 0 | 0 | 0.0002 |
| `hybrid_llm` | 3 | mock:mock-policy-v1 | 12 | 12 | 0.000 | 0 | 0 | 0.0002 |
| `hybrid_llm` | 4 | mock:mock-policy-v1 | 10 | 10 | 0.000 | 0 | 0 | 0.0003 |
| `hybrid_llm` | 5 | mock:mock-policy-v1 | 19 | 19 | 0.000 | 0 | 0 | 0.0002 |
| `llm_mock` | 1 | mock:mock-policy-v1 | 300 | 13 | 0.000 | 0 | 0 | 0.0001 |
| `llm_mock` | 2 | mock:mock-policy-v1 | 300 | 17 | 0.000 | 0 | 0 | 0.0001 |
| `llm_mock` | 3 | mock:mock-policy-v1 | 300 | 18 | 0.000 | 0 | 0 | 0.0002 |
| `llm_mock` | 4 | mock:mock-policy-v1 | 300 | 10 | 0.000 | 0 | 0 | 0.0001 |
| `llm_mock` | 5 | mock:mock-policy-v1 | 300 | 13 | 0.000 | 0 | 0 | 0.0002 |

## Per-robot picks (sum over seeds)

| brain | robot | picked | pick_failed | lost |
|---|---|---|---|---|
| `fsm` | scout_0 | 0 | 0 | 0 |
| `fsm` | picker_drone_0 | 2 | 0 | 40 |
| `fsm` | harvester_0 | 34 | 0 | 7 |
| `llm_mock` | scout_0 | 0 | 0 | 0 |
| `llm_mock` | picker_drone_0 | 1 | 0 | 37 |
| `llm_mock` | harvester_0 | 33 | 0 | 6 |
| `rl` | scout_0 | 0 | 0 | 0 |
| `rl` | picker_drone_0 | 1 | 0 | 39 |
| `rl` | harvester_0 | 36 | 0 | 7 |
| `diffusion` | scout_0 | 0 | 0 | 0 |
| `diffusion` | picker_drone_0 | 1 | 0 | 43 |
| `diffusion` | harvester_0 | 27 | 0 | 4 |
| `rl_full` | scout_0 | 0 | 0 | 0 |
| `rl_full` | picker_drone_0 | 0 | 0 | 32 |
| `rl_full` | harvester_0 | 8 | 0 | 3 |
| `diffusion_full` | scout_0 | 0 | 0 | 0 |
| `diffusion_full` | picker_drone_0 | 0 | 0 | 39 |
| `diffusion_full` | harvester_0 | 2 | 0 | 4 |
| `vla` | scout_0 | 0 | 0 | 0 |
| `vla` | picker_drone_0 | 2 | 0 | 44 |
| `vla` | harvester_0 | 6 | 0 | 67 |
| `hybrid_llm` | scout_0 | 0 | 0 | 0 |
| `hybrid_llm` | picker_drone_0 | 1 | 0 | 46 |
| `hybrid_llm` | harvester_0 | 27 | 0 | 6 |
| `hybrid_vla` | scout_0 | 0 | 0 | 0 |
| `hybrid_vla` | picker_drone_0 | 2 | 0 | 44 |
| `hybrid_vla` | harvester_0 | 6 | 0 | 67 |

Reproduce: `python scripts/compare_brains.py --cfg configs/scenarios/small_test.yaml --duration 300 --seeds 5`


## Findings (agent B, 2026-12-06, sweep `runs/sweep_20261206-033553_brains`)

**Read these as a smoke-level comparison, not a ranking.** There are 2 seeds × 180 s on a 2×4-tree
orchard, with 0–8 fruit per run, so seed-to-seed spread is as large as most between-brain
differences. The shared pick path was still being fixed while the sweeps ran. The picker drone
almost never harvests, so nearly all picks come from the ground arm (`harvester_0`). Between sweep #1
(`runs/sweep_20261206-032927_brains`) and this one, agent A changed skills and navigation: fsm went
from 5.0 to 2.5 harvested. Compare brains within one sweep only. Re-run with
`python scripts/compare_brains.py --duration 300 --seeds 5` once harvesting is final.

* **LLM decision layer (mock backend).** `llm_mock` (5.5) and `hybrid_llm` (4.0) harvested at least as
  much as `fsm` (2.5). The mock policy follows the same task plan as fsm. When idle, it also picks
  nearby *confirmed* belief fruit by id. The validator rejected nothing, the malformed rate was 0 and
  there were no fallbacks. Real Claude or open-model latency (seconds per decision) is not in these
  numbers; decisions run asynchronously while skills execute.
* **Learned pull (`rl`, `diffusion`; default `rl_phases: [detach]`).** The PPO pull had the highest pick
  success, 0.69 vs fsm 0.56, and 3.5 vs 2.5 harvested (within noise). The diffusion pull is on par with
  fsm.
* **Full learned pick (`rl_full`, `diffusion_full`: servo + grasp + detach) is clearly worse** (0.5–1.0
  harvested). This is the sim-to-sim gap analysed in `docs/teams/control_learning.md` §1: PickEnv
  observes the true fruit position, while the simulator's tracked fruit is off by several cm. The
  policies stop short or hand over to grasp too early; the classical servo creeps along the approach
  axis instead. Next step: train PickEnv with fruit-position noise or a tracker model, or fine-tune on
  recorded sim episodes.
* **VLA (`vla`, `hybrid_vla`: TinyVLA skill head on rendered 96×72 frames, instruction "pick the
  ripest apple on the left tree").** It produced valid skill calls (pick by belief id) and harvested 1
  per run, including the only picker-drone picks of this sweep. It ignores coordinator tasks by design:
  an instruction-driven VLA picks open-endedly. TinyVLA is trained on a synthetic renderer, not on sim
  frames. `hybrid_vla` equals `vla` because it is the same decider inside the same executive.
* **Compute.** Every brain costs 0.09–0.23 ms per `act` on average. Diffusion is the most expensive
  (sampling every 4 steps) and still small next to physics and sensing. The small_test run speed is
  4.3–6× real time.
