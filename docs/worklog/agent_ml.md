# agent_ml (Agent B: ML & agents) work log
## Current state            (rewrite in place)
- ALL 5 TASKS DONE (B). Inherits control_learning.md + control_agentic.md (their Current state updated).
- Models: ppo_pick.pt (12.3k params, success 0.998 vs expert 0.96), diffusion_pick.pt (175k, 85% closed loop, 3 ms/chunk), vla_tiny.pt (166k, skill/side acc 1.0, empty-instr ablation 0.055, 1.1 ms).
- Tests: tests/unit/control_learning (6 files, 61) + tests/unit/control_agentic (9 files, 304) -> 365 passed in 23.8 s; control_classical 98 passed (executive hook). Every file < 7 s.
- Docs: docs/teams/control_learning.md (new), docs/teams/control_agentic.md §7 (new), docs/results/brains_comparison.md/.png (+ _notes.md findings kept across re-runs), configs/scenarios/mixed_brains.yaml, scripts/compare_brains.py, pyproject extra vla-local.
- Comparison (runs/sweep_20261206-033553_brains, small_test, 180 s, seeds 1-2, harvested mean): fsm 2.5, llm_mock 5.5, rl 3.5, diffusion 3.0, rl_full 0.5, diffusion_full 1.0, vla 1.0, hybrid_llm 4.0, hybrid_vla 1.0. Smoke-level (A still fixing pick path; picker drone ~0).
- Last test run: `timeout 600 python -m pytest -q tests/unit/control_learning tests/unit/control_agentic -p no:cacheprovider` -> 365 passed @ 2026-12-06T03:44:01-05:00
## Next steps               (ordered; rewrite in place)
1. When A finalises harvesting: `python scripts/compare_brains.py --duration 300 --seeds 5` (overwrites table/png; notes kept), refresh notes.
2. PickEnv with fruit-position noise / tracker model to close the full-learned-pick sim-to-sim gap; TinyVLA fine-tune on recorded sim frames.
3. Real-model runs (Claude/Ollama/vLLM; OpenVLA/openpi/LeRobot) when credentials/servers/GPU exist.
## Decisions & rationale    (append)
## Decisions (cont.)
- Learned pick brains default rl_phases [detach] (learned pull; classical approach+grasp): in the real sim the tracked fruit is off by several cm (classical grasp closes on air at 3.7 cm tracker distance) and PickEnv-trained policies (perfect fruit pos) stall/miss in servo/grasp. Full learned pick kept as rl_phases [servo, grasp, detach] (rl_full/diffusion_full in comparison). close_dist default 0.07 (apple r + robot grasp_margin); a policy 'close' in servo hands the skill to its grasp phase; learned 'open' while holding in grasp/detach is vetoed (was: released_on_tree counted as pick).
- LLMBrain drains skill.fruit_results per pick (A's B7 contract) -> fruit_picked immediately with belief_id.
## Contract requests / cross-team notes   (append)
- (A) small_test: many pick_fruit end in 'unreachable' during navigate (e.g. 5 of 6 attempts in 100 s for harvester_0 seed 1) — same for fsm; nav/standoff issue.
- (A, FYI) tiny edit in agsim/control/executive.py: SkillBrain.act drains `decider.pending_events` into outbox; SkillBrain.close() calls decider.close(). Needed for LLM/VLA planners in hybrid; classical tests 98 pass.
- (A/C, FYI) no robot gets camera images unless the scenario sets sensors.camera.render_images: true (VLA needs them). In some pytest runs (ROS plugins?) logger propagation is off -> caplog misses agsim logs.
- (A, belief/sensors) small_test 90 s: belief_tracks 1290 (fsm) / 5041 (llm run) with ~450 duplicates and ~460 false positives; scan_tree reports new_fruit 4800 for ONE tree side (scout drone). Belief gating/duplicates look off.
- (A, harvest) fsm small_test 90 s: 0 harvested; picker_drone scan_tree side -1 tree 4 -> timeout after 51 s.
## Journal                  (append, newest last, timestamped)
- 2026-12-06T03:05 — started; read README, STATUS, control_learning.md, control_agentic.md; found ppo/vla training finished.
- 2026-12-06T03:15 — control_learning tests green; learned-pick fixes; agentic integration fixes (events/belief ids, make_skill, task attribution, mock scouting).
- 2026-12-06T03:24 — hybrid llm/vla deciders, backend probes + offline fallback, VLA no-image fallback, mixed_brains.yaml verified offline, test_sim_integration.py.
- 2026-12-06T03:29:42-05:00 — openpi ws handshake race fixed (root cause of intermittent pytest hang); docs/teams/control_learning.md + agentic §7; scripts/compare_brains.py (dry run OK); full comparison launched.
- 2026-12-06T03:35:53-05:00 — comparison run #1 done; learned-pick sim-to-sim analysis (tracker offset), phases default -> detach, release veto, servo->grasp handover; LLM per-pick drain; tests 12+11 green; run #2 launched.
- 2026-12-06T03:44:01-05:00 — comparison run #2 done (9 brains x 2 seeds), findings in docs/results/brains_comparison_notes.md; final regression 365 passed; final report sent.
