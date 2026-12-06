# control_agentic work log
## Current state            (rewrite in place)
- 2026-12-06: team retired; continued by Agent B (docs/worklog/agent_ml.md). Integration with real Simulation done:
  belief-id fruit events, task_for_call attribution, make_skill, mock scouts both sides / prefers confirmed,
  backend probe + if_unavailable (mock|keep|error), hybrid deciders llm/vla (agsim/control/llm/decider.py),
  collect_llm_metrics covers deciders, configs/scenarios/mixed_brains.yaml. See docs/teams/control_agentic.md §7.
- Last test run: tests/unit/control_agentic → 304 passed.
## Next steps               (ordered; rewrite in place)
1. Real-model measurements once credentials/servers exist (python -m agsim.control.llm.bench ...).
## Decisions & rationale    (append)
- Manual tool loop (not SDK tool runner) — tools execute against the sim, validated + traced.
- Neutral history = Anthropic block shape; Anthropic assistant turns appended verbatim (thinking kept).
- Skill tool_result returned immediately ("accepted"), held as *owed* and sent with the next decision's state
  — saves one model call per decision; outcome reported as last_skill in state.
- Keep-tail trimming strips thinking blocks from retained turns (preserved-thinking binding check).
- Never send thinking/temperature/tool_choice to Opus 5.5; effort "low"; fallbacks "default" + beta.
- Mock backend reads `<state>{json}</state>` from the user turn; mock fleet policy == runtime greedy rule.
- Brain fallback = mock policy on backend error/refusal/max_tokens; cooldown after N consecutive failures.
- openai_compat refuses claude models/anthropic URLs (Claude only via SDK).
## Contract requests / cross-team notes   (append)
- control-classical: `agsim/control/brains/__init__.py` must `from agsim.control.brains import llm` so
  build("brain", {"type": "llm"}) works (registry provider is agsim.control.brains).
- runtime: coordination/__init__ already imports llm_allocator (thanks).
## Journal                  (append, newest last, timestamped `date -Is`)
- 2026-12-05T20:55 — read contracts; implemented llm package, backends, brain, allocator; 4 test files green.
- 2026-12-05T21:30 — added open backends tests, allocator tests (25 oracle instances), docs; 291 passed; full-sim smoke OK at 30 s.
- 2026-12-05T21:45 — 150 s full-sim smoke ran clean but harvested 0; logged as open issue; final report sent.
