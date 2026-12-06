# agent_ml (Agent B: ML & agents) work log
## Current state            (rewrite in place)
- Inherits docs/worklog/control_learning.md + control_agentic.md.
- Training runs from the previous session FINISHED (logs in session scratchpad):
  - models/ppo_pick.pt: PPO 1.43M steps / 166 s; eval n=500 success 0.998 (expert 0.96, random 0.012), clean 0.73, mean length 8.6 steps (expert 22.2).
  - models/vla_tiny.pt: TinyVLA 166,284 params, 29 epochs / 423 s; val skill_acc 1.00, side_acc 1.00, target px err 4.1, target_hit 0.63, ee_dir_cos 0.91; ablation empty instruction skill_acc 0.055 / side swapped side_acc 0.0 (language matters); latency 1.11 ms (1 thread).
  - models/diffusion_pick.pt: 174,696 params; val MSE 0.027 (action var 0.126); closed loop 85% vs expert 97% (n=300); 2.98 ms/chunk.
- tests/unit/control_learning/: 6 files incl. new test_brains.py (registry, no-ckpt construction, rl/diffusion closed-loop harvest on classical Harness, VLA fallback, hot swap). Fixed: linear NoiseSchedule betas>1 for small T (clamp), stale expert knock threshold, float32 tol.
- Learned-pick integration fixes: PickPolicyController gates 'close' by ee-fruit distance (close_dist 0.045, PickEnv semantics); LearnedPickBrain keeps tool open during skill 'servo' so the skill sees grasp/detach (was: knocked_off).
- pyproject extra vla-local added.
- control_agentic fixes (brains/llm.py): skills built via make_skill(spec, ctx incl. skill_ctx/recharge_soc); fruit_picked/fruit_lost now carry belief_id per fruit (pick_fruit + pick_visible details) like the executive -> belief marks PICKED; task attribution task_for_call() (was always tasks[0]). mock.py: scout_tree side 0 scans both sides.
- NEW agsim/control/llm/decider.py: hybrid deciders 'llm' (LLMBrain engine, executive owns tasks) and 'vla' (TinyVLA skill head); registered from brains/llm.py. Works as brain {type: hybrid|rl|diffusion, decider: llm}. executive.py (A's area, tiny): SkillBrain drains decider.pending_events + close() closes decider.
- LLM backends: probe() (anthropic creds / ollama host+model / openai_compat GET /models / hf deps); LLMBrain if_unavailable: mock (default; one log.warning line, swaps to mock) | keep | error. bench.collect_llm_metrics covers hybrid deciders.
- VLA: real sim has NO ImageMsg unless sensors.camera.render_images: true; VLADecider now falls back to classical FSM while no image (was: idle forever).
- configs/scenarios/mixed_brains.yaml: Claude + Ollama/Qwen (+ qwen_vllm alt) + VLA drone + fsm; verified offline 40 s (both LLMs -> mock w/ log line, VLA drone picks by belief id).
- tests: tests/unit/control_agentic/test_sim_integration.py (10 tests, real Simulation fixture ~1.2 s); control_learning/test_learned_brains.py (renamed from test_brains.py: basename clash with control_classical).
- Last test run: control_agentic+control_learning+control_classical 459 passed in 29.5 s @ 03:55. NOTE: an earlier combined run hung ~5 min with ~0 CPU (intermittent; investigating with faulthandler loop).
## Next steps               (ordered; rewrite in place)
1. docs/teams/control_learning.md; update docs/teams/control_agentic.md (decider, probe, mixed_brains).
2. Find intermittent pytest hang.
3. scripts/compare_brains.py (sweep wrapper + plots) ready before harvest works.
4. Brains comparison sweep once agent A has harvest working (watch agent_core.md).
6. Regression.
## Decisions & rationale    (append)
## Contract requests / cross-team notes   (append)
- (A, FYI) tiny edit in agsim/control/executive.py: SkillBrain.act drains `decider.pending_events` into outbox; SkillBrain.close() calls decider.close(). Needed for LLM/VLA planners in hybrid; classical tests 98 pass.
- (A/C, FYI) no robot gets camera images unless the scenario sets sensors.camera.render_images: true (VLA needs them). In some pytest runs (ROS plugins?) logger propagation is off -> caplog misses agsim logs.
- (A, belief/sensors) small_test 90 s: belief_tracks 1290 (fsm) / 5041 (llm run) with ~450 duplicates and ~460 false positives; scan_tree reports new_fruit 4800 for ONE tree side (scout drone). Belief gating/duplicates look off.
- (A, harvest) fsm small_test 90 s: 0 harvested; picker_drone scan_tree side -1 tree 4 -> timeout after 51 s.
## Journal                  (append, newest last, timestamped)
- 2026-12-06T03:05 — started; read README, STATUS, control_learning.md, control_agentic.md; found ppo/vla training finished.
- 2026-12-06T03:35 — control_learning tests green; learned-pick fixes; agentic integration fixes (events/belief ids, make_skill, task attribution, mock scouting).
- 2026-12-06T03:55 — hybrid llm/vla deciders, backend probes + offline fallback, VLA no-image fallback, mixed_brains.yaml verified offline, test_sim_integration.py.
