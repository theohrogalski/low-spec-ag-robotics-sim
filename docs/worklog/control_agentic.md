# control_agentic work log
## Current state            (rewrite in place)
- Done (code): `agsim/control/llm/` — types.py, schema.py, normalize.py, wire.py, tools.py, validator.py,
  world.py (bounds = Environment order (xmin,xmax,ymin,ymax)), prompts.py, agent.py, bench.py,
  backends/{base,mock(+scripted),anthropic_backend,ollama,openai_compat,hf_local,http_util}.py;
  `agsim/control/brains/llm.py` (LLMBrain); `agsim/coordination/llm_allocator.py` (LLMAllocator);
  pyproject optional-deps `llm-local = ["transformers", "torch"]`.
- Done (tests): tests/unit/control_agentic/{test_schema_normalize,test_history_invariants,test_anthropic_backend,
  test_validator,test_brain_e2e,test_open_backends,test_llm_allocator}.py.
- Done (docs): docs/teams/control_agentic.md (design, backends, credentials, mixed fleet, Ollama/WSL, cost table,
  verification, limitations, contract requests).
- Full-sim smoke (2x4-tree orchard, all 8 robots brain=llm/mock, overrides in scratchpad simrun.py): runs without
  errors; 150 s sim in 240 s wall; 75 decisions/robot, 0 validator rejections, 0 fallbacks; tasks: 2 scout done,
  7 scout + 3 harvest failed, 0 fruit harvested in 150 s — NOT yet compared with fsm baseline (skill-level failures?).
- Last test run: `pytest -q tests/unit/control_agentic` → 291 passed in ~10 s @ 2026-12-05T21:30
## Next steps               (ordered; rewrite in place)
1. Compare full-sim harvest with brain=fsm on same overrides; inspect task_failed reasons (skill results in
   brain.trace prompts' last_skill) to see if mock policy or skills are at fault.
2. (later) Measure real models with `python -m agsim.control.llm.bench --backend ollama ...` once a server exists.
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
