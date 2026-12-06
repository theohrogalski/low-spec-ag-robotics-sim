# control_agentic work log
## Current state            (rewrite in place)
- Done (code): `agsim/control/llm/` — types.py (AssistantTurn, BackendError, check_history), schema.py
  (validate/strictify/coerce), normalize.py (tool-call normaliser for open models, envelope schema),
  wire.py (neutral history -> OpenAI/Ollama/text formats), tools.py (skill tools from SKILLS + query tools),
  validator.py (ActionValidator), world.py (WorldView snapshot, prior-map parsing; bounds = env order
  (xmin,xmax,ymin,ymax)), prompts.py (robot + fleet prompts/tools), agent.py (AgentSession manual tool loop,
  rollback, retry-with-feedback, trimming), bench.py (sweep overrides, collect_llm_metrics, offline bench CLI),
  backends/{base,mock(+scripted),anthropic_backend,ollama,openai_compat,hf_local,http_util}.py;
  `agsim/control/brains/llm.py` (LLMBrain, @register brain llm); `agsim/coordination/llm_allocator.py`
  (LLMAllocator, @register allocator llm).
- Done (tests, tests/unit/control_agentic/): test_schema_normalize.py, test_history_invariants.py (150-seed
  property test), test_anthropic_backend.py (fake client), test_validator.py (table) — all passing.
- In progress: test_brain_e2e.py written, first run in progress.
- Last test run: `pytest -q tests/unit/control_agentic` (4 files) → 236 passed @ 2026-12-05
## Next steps               (ordered; rewrite in place)
1. Fix/finish test_brain_e2e.py.
2. tests: test_open_backends.py (fake http.server for ollama + openai_compat incl. malformed; hf_local fake
   generate_fn; host autodetect error), test_llm_allocator.py (vs greedy/hungarian, bad ids, fallback, slots).
3. pyproject optional-deps `llm-local = ["transformers"]`.
4. docs/teams/control_agentic.md (design, switching backends, credentials, mixed-fleet config, cost/latency,
   verification evidence, limitations, contract requests).
5. Full-sim smoke when world env 'orchard' registers (scratchpad simrun.py approach; needs brains/__init__ to import llm).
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
