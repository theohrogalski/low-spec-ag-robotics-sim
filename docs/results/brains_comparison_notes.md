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
