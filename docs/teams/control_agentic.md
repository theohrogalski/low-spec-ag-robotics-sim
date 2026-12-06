# Control: agentic (LLM) brains and fleet manager

Owner: control-agentic team. Scope: `agsim/control/llm/`, `agsim/control/brains/llm.py`,
`agsim/coordination/llm_allocator.py`, `tests/unit/control_agentic/`.

Any robot's decision-maker can be an LLM agent that picks skills through tool calls
(brain `llm`), and the fleet's task allocator can be an LLM fleet manager (allocator `llm`).
The model behind them is a plug-in (registry category `llm_backend`):

| backend | what | needs |
|---|---|---|
| `anthropic` | Claude via the official `anthropic` SDK (Messages API, our own tool loop). Default model `claude-opus-5-5` | credentials (below) |
| `ollama` | open-weight models served by Ollama (`/api/chat` with native tools, or a grammar-constrained JSON mode) | Ollama running and the model pulled |
| `openai_compat` | open-weight models on vLLM, llama.cpp `llama-server`, LM Studio, TGI, SGLang (`/v1/chat/completions` + tools, or constrained JSON) | a local server. Open-weight models only: Claude always uses `anthropic` |
| `hf_local` | in-process Hugging Face `transformers`, small model (default `Qwen/Qwen2.5-1.5B-Instruct`) | `pip install -e .[llm-local]` (transformers is not installed by default) |
| `mock` | deterministic, rule-based, offline. Emits the same tool-call structures | nothing. Used in tests and CI, and as the automatic fallback |
| `scripted` | replays fixed turns | tests only |

## 1. Architecture

```
            Observation (20 Hz)                              worker thread (1 per robot)
 sim ──► LLMBrain.act ──► running Skill.tick ──► Command      ┌──────────────────────────────┐
              │                                               │ AgentSession.run_decision    │
              │ every decision_period (sim s):                │  user: [owed tool_results,   │
              │   WorldView snapshot + <state>{json}</state> ─►│         <state>JSON</state>] │
              │                                               │  loop: backend.chat(...)     │
              │ ◄── _Decision (skill to start, events, trace) ─│   → ActionValidator → exec   │
              │     applied on a later tick (async)           │   (queries run immediately)  │
                                                              └──────────────────────────────┘
```

* **Two rates.** The chosen skill (`agsim.control.skills`, by the classical team) runs closed-loop at
  `control_hz`. A decision (one LLM tool-use exchange) runs at most every `decision_period`
  sim-seconds. It runs when the robot is idle, and also while a skill runs if `replan_while_running`
  is set (the model can then preempt the skill; it is `halt()`ed).
* **Async.** Decisions run in a worker thread on an immutable `WorldView` snapshot (own estimate,
  open belief entries, prior map, peers). No live object is read concurrently. The sim keeps stepping
  and the current skill keeps executing. With `sync: true` (the default for `mock`/`scripted`),
  `act()` waits for the decision, so runs are deterministic and repeatable for benchmarks.
* **Tools** = the skills valid for this robot (`robot.kind in Skill.kinds` and `Skill.requires ⊆
  spec.capabilities`), mirrored from `SKILLS` with their `params_schema`, plus the query/report tools
  `get_status`, `get_tasks`, `query_belief(tree_id?, radius?, max_results?)`, `get_peers`,
  `report_to_fleet(message, level)`, and `done_with_task(task_id, outcome, note?)`. The tool list is
  sorted and byte-stable, so prompt caching hits.
* **One action skill per turn.** A skill call is answered at once with `{"accepted": true}`. That
  tool_result is *owed*: it is sent at the start of the next decision's user message, together with
  the new state. This saves one model call per decision. The skill's outcome appears in the state as
  `last_skill` (name, params, status success|failure|preempted, result). A second skill call in the
  same turn is an `is_error` result.
* **Safety layer** (`validator.py`, `ActionValidator`). Every call is checked before anything runs:
  tool exists for this robot, skill allowed for its kind and capabilities, arguments valid against the
  *original* schema (types, required fields, no extra keys, numeric ranges), then semantic rules.
  The semantic rules are: goto target inside the map bounds with a 1 m margin; drone altitude in
  [0.3, 8] m; ground robots get no z; speed ≤ `spec.max_speed`; no picking with a full payload or
  without harvest capability; `pick_fruit` id must be an open belief entry; tree, bin and station ids
  must exist; no unload when the payload is 0; no recharge when the battery is full;
  `hover_or_wait` ≤ 30 s; `done_with_task` only for the robot's own tasks; battery ≤ 0.08 allows
  only recharge, return_home and hover. A rejection comes back to the model as an `is_error`
  tool_result that gives the reason.
* **Fallback.** Several failures fall back the same way: `BackendError` (network, HTTP error, rate
  limit after SDK retries, server not running, missing dependency), `refusal` and `max_tokens`. In
  each case the mock policy makes that decision, also through the validator, and the trace marks it
  `fallback=<kind>`. After `max_consecutive_failures` (3) the LLM is skipped for
  `failure_cooldown_s` (20 s). The next state includes a note:
  "LLM unavailable (...); autopilot decided instead".
* **Observability.**
  * `brain.trace`: one entry per decision with the state prompt, tool calls (input, ok, result),
    text, latency, tokens (including cache reads and writes), stop reasons, malformed count, format
    retries, validator rejections, fallback, error and whether history was trimmed. The GUI reads
    `snapshot['brain_traces']`.
  * `brain.system_prompt` holds the system prompt.
  * `brain.llm_metrics()` gives aggregates.
  * Events: `tool_call`, `thought` (one per decision), `task_done` and `task_failed`
    (`done_with_task`), `help` (`report_to_fleet` with level=help), `fruit_picked` and `fruit_lost`
    (from skill results), `low_battery`, `need_unload`. They all reach the recorder through
    `brain.outbox`.

### Message-history protocol (`agent.py`)
One conversation per robot in Anthropic Messages shape. Claude's `response.content` is appended
verbatim, including thinking and fallback blocks. All tool_results answering one assistant turn go in
a single user message, before any text. Failed or rejected tools return `is_error: true`. Malformed
calls are never executed. Invariants (`types.check_history`, property-tested):

* Roles alternate, starting with `user`.
* Every `tool_use` has exactly one `tool_result` in the next user message.
* No orphan results.

On a `BackendError` the trailing user message is rolled back and its results are owed again.

**Context management.** When the history exceeds `max_history_messages` (40), it is trimmed at a
user-message boundary to the last `keep_recent` (16) messages:

* Results whose tool_use was dropped become text.
* A summary of the dropped part (tool-call counts) is prepended.
* Thinking blocks are stripped from the retained assistant turns. Keep-tail trimming would otherwise
  fail Claude's preserved-thinking history check for those blocks.

Trimming happens in chunks, so between trims the history is append-only and the cache stays warm.
The system prompt and tool list never change during a session.

### Open-model tool-call normalisation (`normalize.py`, `wire.py`)
Small open models are unreliable at tool calling. All non-Anthropic backends feed their output
through one normaliser that returns the same `AssistantTurn` as Claude. It handles:

* native `tool_calls` with arguments as a JSON string (OpenAI, vLLM, llama.cpp) or as a dict (Ollama, HF)
* Hermes/Qwen `<tool_call>{...}</tool_call>`
* fenced ```` ```json ```` blocks and bare JSON objects or arrays in prose
* the constrained envelope `{"thought": str, "tool_calls": [{"name", "arguments"}]}`
* key aliases (`arguments|input|parameters|args`, `name|tool|function`)

JSON is located with a string-aware brace scanner and decoded with `json.loads`; values are never
string-matched. Each call is checked against the tool's schema after gentle coercion: integral
floats and numeric strings become numbers, and missing fields are never invented. The problems it
flags are unparseable arguments, an unknown tool, a schema violation, and text that looks like a
call but does not decode. These are counted in `AssistantTurn.malformed` and handled by the agent:

* a malformed call gets an `is_error` tool_result with the reason ("Malformed call (...). Fix the
  arguments and call again.");
* if there was no call at all but tool-like text, the model gets a `FORMAT ERROR` user message and
  retries;
* both cases are bounded by `max_format_retries` (1).

Malformed-call rate appears in the trace and in `llm_metrics()['malformed_rate']`.

**Grammar / JSON-schema constrained decoding.** Where the server supports it, the model runs in
"text mode": tools are described in the system prompt, history is rendered as envelope JSON plus
`TOOL RESULT <name>: ...` lines, and the server constrains the output to the envelope schema (an
`anyOf` over the tools' argument schemas):

| server | config |
|---|---|
| Ollama | `mode: constrained` → `format: <schema>` |
| OpenAI-compatible servers (llama.cpp, LM Studio, vLLM ≥ 0.6, SGLang) | `mode: response_format` → `response_format: {type: json_schema, json_schema: {schema, strict}}` |
| vLLM | `mode: guided_json` |
| llama.cpp (top-level schema) | `mode: json_schema` |
| llama.cpp (GBNF) | `mode: grammar` plus `grammar: <GBNF>` |

### Fleet manager (`coordination/llm_allocator.py`, allocator `llm`)
`LLMAllocator.assign(robots, tasks, cost_fn)` follows the runtime Allocator contract:

* `slots` per robot (default 1);
* infeasible = inf/NaN;
* each task at most once;
* every robot id appears in the result.

Each round is one fresh agent conversation. The state holds robots, tasks and the cost matrix (null
= infeasible), truncated to `max_tasks_in_prompt` cheapest-per-robot columns. The tools are
`assign_task`, `unassign_task`, `get_cost`, `query_fleet` and `query_tasks`. Validation rejects, with
an `is_error` result, any of these:

* an unknown robot or task id;
* a task that is already assigned;
* a robot with no free slot;
* an infeasible pair.

Tasks the model leaves unassigned are completed greedily (`complete_with_greedy`). On backend
failure the whole round is solved by `greedy`. Identical consecutive instances reuse the last answer
(`reuse_if_unchanged`), so the coordinator's 2 s replanning does not re-query the model needlessly.
`last_stats` gives cost, `llm_assigned`, `greedy_completed`, rejections, fallback, latency and tokens.
The mock fleet manager applies the same rule as `greedy`: cheapest feasible pair first.

## 2. How to use it

### Switching backends (per named brain config)
```yaml
brains:
  harvester:
    type: llm
    backend: anthropic          # anthropic | ollama | openai_compat | hf_local | mock
    model: claude-opus-5-5      # default; e.g. claude-haiku-5-5 for many robots at low cost
    effort: low                 # output_config.effort (low recommended for real-time control)
    decision_period: 2.0
```
CLI override: `agsim-run --cfg configs/scenarios/orchard_default.yaml brains.harvester.type=llm brains.harvester.backend=ollama brains.harvester.model=qwen2.5:7b-instruct`.
Allocator: `coordination.allocator=llm` (mock by default) or
`coordination.allocator: {type: llm, backend: anthropic, model: claude-opus-5-5}`.

### Mixed fleet example (Claude + local open model + mock)
```yaml
fleet:
  - {name: scout,     robot: drone_scout,       count: 2, brain: scout_mock}
  - {name: harvester, robot: small_4w_arm,      count: 2, brain: harvester_claude}
  - {name: tank,      robot: tank_arm,          count: 1, brain: harvester_qwen}
  - {name: platform,  robot: large_4w_platform, count: 1, brain: harvester_llamacpp}
brains:
  scout_mock:        {type: llm, backend: mock, decision_period: 2.0}
  harvester_claude:  {type: llm, backend: anthropic, model: claude-opus-5-5, effort: low,
                      decision_period: 5.0}            # async: skills keep running while Claude thinks
  harvester_qwen:    {type: llm, backend: ollama, model: "qwen2.5:7b-instruct", host: auto,
                      mode: native, timeout_s: 120, decision_period: 10.0}
  harvester_llamacpp: {type: llm, backend: openai_compat, base_url: "http://localhost:8080/v1",
                       model: qwen2.5-3b-instruct, mode: response_format, decision_period: 8.0}
coordination: {type: market, allocator: {type: llm, backend: mock}}
```

### Claude credentials
```bash
ant auth login   # or set ANTHROPIC_API_KEY
```
`anthropic.Anthropic()` picks either one up. AgSim never reads, stores or logs keys; never put keys
in config files. If Claude Code warns that its own `/login` is expiring or has ended, run `/login`
first. Otherwise Claude Code can switch to this sign-in without asking, which sends the conversation
so far to the Console organization and bills it. Without credentials the backend raises
`BackendError` and the brain runs on the mock autopilot, with `fallback` visible in the trace and
status text.

The request is built exactly as `AnthropicBackend.build_request` documents:

* `client.beta.messages.create(model, max_tokens=16000, system=[{text, cache_control: ephemeral}], tools=[... strict: true], messages, output_config={effort}, cache_control={ephemeral}, betas=["server-side-fallback-2026-07-01"], fallbacks="default")`.
* Server-side refusal fallback is on by default; turn it off with `refusal_fallback: false`.
* Never sent: `thinking` (adaptive by default on Opus 5.5), `temperature`, `top_p`/`top_k`, or a
  forced `tool_choice` (a 400 error on this model). The model is steered by the system prompt, and
  `strict: true` guarantees schema-valid arguments.
* Numeric and length constraints that strict mode does not support are moved into descriptions.
  They are still enforced locally by the validator.
* Errors are caught most specific first: `RateLimitError`, then `APIStatusError`, then
  `APIConnectionError`. Each is mapped to `BackendError`, which triggers the mock fallback.

### Ollama (Windows host + WSL2)
* `host: auto` (default) probes `$OLLAMA_HOST`, `localhost:11434`, `127.0.0.1:11434`, then the
  Windows host as seen from WSL2: the default gateway from `/proc/net/route` and the `nameserver` in
  `/etc/resolv.conf`.
* With WSL "mirrored" networking, `localhost` works directly.
* In NAT mode, set the Windows user env var `OLLAMA_HOST=0.0.0.0` and restart Ollama. Allow port
  11434 in the Windows firewall if needed. Then `host: auto` finds it, or set
  `host: http://<windows-ip>:11434`.
* A server that is not running gives a clear `BackendError` listing the hosts tried and how to fix
  it. A model that is not pulled gives "Run `ollama pull <model>`".
* Recommended models:
  * `qwen2.5:7b-instruct` (best tool calling in that size range);
  * `llama3.1:8b`, `mistral-nemo`;
  * `qwen2.5:3b-instruct` or `qwen2.5:1.5b-instruct` on CPU-only machines.
* If a model mangles native tool calls, use `mode: constrained`.

### OpenAI-compatible local servers
* vLLM: `vllm serve Qwen/Qwen2.5-7B-Instruct --enable-auto-tool-choice --tool-call-parser hermes`,
  then `base_url: http://localhost:8000/v1`.
* llama.cpp: `llama-server -m qwen2.5-3b-instruct-q4_k_m.gguf --jinja --port 8080`, then
  `base_url: http://localhost:8080/v1`. Use `mode: response_format` for schema-constrained output.
* LM Studio: `base_url: http://localhost:1234/v1`.
* `api_key` defaults to `"none"`.
* `extra: {...}` is merged into the request body, for server-specific knobs.

### hf_local
`pip install -e .[llm-local]`. Models download on first use from the HF hub; tests never download.
CPU by default with `torch_threads: 2`. A GPU is used only when `gpu: true` *and* `AGSIM_GPU=1`, via
`agsim.gpu.device()` (demarcated section in `backends/hf_local.py`). If the tokenizer's chat template
accepts `tools=` (Qwen2.5, Llama-3.1, Mistral), tools are rendered natively. Otherwise the strict JSON
envelope protocol is used. Decoding is greedy.

### Benchmark hook (backend comparison)
* `agsim.control.llm.bench.backend_sweep_overrides(["mock", "ollama:qwen2.5:7b-instruct", "anthropic:claude-haiku-5-5"], brain="harvester")`
  gives `(label, overrides)` pairs for the runtime sweep.
* `collect_llm_metrics(sim)` aggregates, per backend and model: decision latency, malformed-call rate,
  validator rejections, fallbacks and tokens, plus `sim.metrics()` harvest KPIs.
* Offline, with no simulator needed:
  `python -m agsim.control.llm.bench --backend ollama --model qwen2.5:7b-instruct --n 20`. It reports
  latency, malformed and rejection rates, and agreement with the reference (mock) policy on canned
  states.

## 3. Cost, latency and token budget
Measured prompt sizes:

* system prompt about 1.9 k chars and tools about 8.0 k chars, together roughly 2.5–3 k tokens,
  cached;
* state turn about 0.55–0.75 k chars, roughly 200 tokens;
* each decision adds roughly 300–500 tokens of history.

With the 40-message window, a call reads at most about 3 k (prefix) + 8 k (history) tokens, almost
all of it cache reads, because the system block is a cache breakpoint and the history is auto-cached.

Estimate per robot-hour. Assumptions:

* `decision_period` 2 s with replanning, about 1 800 decisions and about 2 200 calls;
* about 10 k cached input, about 0.5 k fresh (cache-write) input and about 250 output tokens per call;
* list prices from the claude-api skill (Opus 5.5: $4 / $20 per MTok, $0.20 cache read, $5 5-minute
  cache write).

| backend/model | per robot-hour @2 s | @10 s period | typical decision latency |
|---|---|---|---|
| `claude-opus-5-5`, effort low | ≈ $20 (4.4 read + 5.5 write + 11 output) | ≈ $4 | a few s per call |
| `claude-sonnet-5-5` ($2/$10) | ≈ $10 | ≈ $2 | faster |
| `claude-haiku-5-5` ($0.10/$0.50) | ≈ $0.5 | ≈ $0.1 | ~1 s |
| ollama / openai_compat / hf_local | $0 (local) | $0 | CPU-only ARM machine: tens of s for 7B (prompt eval of ~3 k tokens dominates); 1.5–3B models or a Windows-side GPU recommended |
| mock | $0 | $0 | < 1 ms |

Guidance:

* Set `decision_period` ≥ typical latency. Async mode tolerates slow backends because skills keep
  running.
* For many robots, use `claude-haiku-5-5` or a local model, or keep Opus for a few "lead" robots.
* The allocator `reuse_if_unchanged` flag avoids paying for identical rounds.
* Real numbers per run are in `brain.llm_metrics()['tokens']`: `input_tokens`, `output_tokens`,
  `cache_read_input_tokens`, `cache_creation_input_tokens`. These are estimates, not measurements:
  no real API calls were made in development.

## 4. Verification
Command: `pytest -q tests/unit/control_agentic`. Last result: **291 passed in ~10 s**. The slowest
test is 2.7 s, and every file runs in under 30 s.

| file | what it checks (oracle / property) |
|---|---|
| `test_history_invariants.py` | **Property test over 150 random scripted traces.** Traces mix tool calls, unknown tools, malformed calls, refusals, max_tokens, backend exceptions and garbled text, across random step and trim budgets. After every decision: `check_history` is clean; owed results match exactly the last turn's tool_uses; every request the backend saw was valid and ended with a user turn answering the previous turn's calls. Also: one user message per turn's results; `is_error` flags; rollback and re-owe on error; FORMAT ERROR retry; no execution on refusal; trimming strips thinking and converts orphaned results. |
| `test_anthropic_backend.py` | Fake client, no network. Exact kwargs key set; `model`, `max_tokens`, cached system block, `effort` low, beta plus `fallbacks="default"`; every tool `strict` with `additionalProperties: false`; unsupported constraints stripped. Asserts the *absence* of thinking, temperature, top_p, top_k, tool_choice and budget_tokens. Config overrides and fallback toggle. Response parsing keeps the full content (thinking included) and dict inputs; `refusal` is checked before content. Error chain: 429, 500 and 400 status codes, connection errors and timeouts map to the right `BackendError.kind`. |
| `test_validator.py` | Table-driven, with the real skill catalogue: 36 accept/reject cases, kind and capability filtering, drone altitude, map bounds formats (`Environment.bounds()` order). |
| `test_schema_normalize.py` | Schema validator table; strictify; brace scanner; 5 tool-call dialects; undecodable detection; `make_call` table (bad JSON, non-object, unknown tool, coercion, extra keys, ranges); envelope schema. |
| `test_brain_e2e.py` | Fake world plus fake skills with the mock backend. All 3 tasks finish in order, with unload when full, the fruit-count conservation oracle (picked = unloaded + carried = 9), and the final pose. Decision spacing ≥ `decision_period`. All calls valid; expected events emitted; history valid; metrics consistent. Identical traces across two runs (determinism). Low battery leads to recharge. Async worker: `act` returns while a decision is in flight, and decisions apply later in sim time. Backend failure leads to mock fallback and then cooldown, with the robot still completing tasks. Validator rejection is fed back to the model and corrected. One action skill per turn; preemption. Tool list built from the real `SKILLS`, with scout drones getting no pick tools; system prompt is stable. |
| `test_open_backends.py` | Fake local `http.server` emulating Ollama and an OpenAI-compatible server. Exact payloads (roles, tool_calls arguments as a string vs a dict, `tool_name` / `tool_call_id`, options, auth header). Native, text-tag and string-argument parsing. Constrained modes (`format`, `response_format`, `guided_json`, `json_schema`). Unreachable server and missing model give clear errors; host candidates; HTTP 500, bad JSON and connection refused. End-to-end malformed → feedback → recovery. hf_local text-mode and native-template rendering with a fake `generate_fn`, and the missing-transformers message. Brain with Ollama down falls back. |
| `test_llm_allocator.py` | 25 random instances against the **greedy and Hungarian oracles**: contract holds (unique tasks, slots, no infeasible pairs); same number of assignments as greedy; cost equals greedy and is ≥ the Hungarian optimum. Slots. Scripted bad decisions (unknown robot or task, double assignment, no slot, extra argument, infeasible pair) are rejected with reasons, and the remainder is completed greedily. Backend failure gives exactly greedy. Reuse cache. Registry. |

The offline bench (`python -m agsim.control.llm.bench --backend mock --n 20`) gave latency about
0.1 ms per decision, malformed rate 0.

## 5. Known limitations / open issues
* **Harvest in the full `Simulation`** depends on the shared pick path (skills, robots, world).
  As of 2026-12-06 `fsm` also harvests 0 on `small_test`; agent A is fixing it. The LLM brains run
  cleanly there (see section 7) and make the same skill choices as `fsm`.
* **No real model was exercised.** There was no API key, no Ollama server and no transformers.
  Request shapes are verified against fakes; prompt quality with real models (especially small open
  models) is unmeasured. Use the bench tool.
* Cost and latency figures are estimates from token counts and list prices.
* The async decision is applied against the state at request time. The validator re-checks against
  the snapshot, not the state at apply time, so a stale decision may start a skill whose
  precondition changed. Skills fail safely in that case.
* The allocator runs synchronously inside `coordinator.update`; a slow backend stalls the sim for
  that round. Use `reuse_if_unchanged`, a fast model, or mock.
* The hybrid `llm` decider emits no `thought`/`tool_call` events unless the brain is a
  `SkillBrain`; it is always one in practice (hybrid, rl, diffusion).
* `hf_local` native-template detection is heuristic (`"tools"` in the template).
* GBNF grammar generation from the schema is not implemented: `mode: grammar` takes a user-supplied
  grammar. Prefer `response_format` or `json_schema` on llama.cpp.

## 6. Contract requests
* control-classical: `agsim/control/brains/__init__.py` must import `agsim.control.brains.llm`.
  Registry lookups for category `brain` import only that package.
* runtime: `coordination/__init__.py` already imports `llm_allocator`. For backend comparisons,
  `collect_llm_metrics(sim)` can be called at the end of sweep runs.
* GUI: `brain.trace[-20:]` entries contain `prompt`, `calls`, `text`, `latency_s`, `usage`,
  `fallback`, `malformed` and `rejections`. `brain.status_text` shows `llm/<backend>: <skill>`,
  plus `(thinking)` while a decision is in flight and `[autopilot]` when the mock policy decided.

## 7. Integration with the real simulator (2026-12-06, agent B)
Reviewed against `agsim/core/sim.py` and `agsim/control/skills.py`/`executive.py`. Fixed:

| gap | fix |
|---|---|
| `fruit_picked`/`fruit_lost` had no `belief_id`, so the `BeliefManager` never marked fruit PICKED and the coordinator re-assigned them | per-fruit events with `belief_id`/`fruit_id` (pick_fruit, and every `pick_visible` detail), the same contract as the classical executive |
| every skill call was attributed to `tasks[0]`, including unload/recharge | `task_for_call()`: pick_fruit → the task listing that belief id; scan_tree/pick_visible → the task on that tree and side; others → the first task of a matching kind; else -1 |
| skills were built with `cls(ctx={home})` | `make_skill(name, params, spec, ctx)` with `skill_ctx` + `recharge_soc` (capability check included) |
| mock: `scout_tree` with `side: 0` scanned one side only | scans +1, then -1, then `done_with_task` |
| mock: opportunistic picks took the nearest track of any status | `confirmed` first, then `candidate`, then `failed` |
| unavailable backends (no key, no server) failed at every decision | `backend.probe()` at construction (no model call): anthropic = SDK plus a resolved credential; ollama = host plus pulled model; openai_compat = `GET /models`; hf_local = deps. `if_unavailable: mock` (default) swaps to mock with **one log line**; `keep` keeps the old per-decision fallback; `error` raises |

**Hybrid LLM decider.** `agsim/control/llm/decider.py` adds `brain: {type: hybrid, decider: {type: llm, backend: ...}}`.
The LLM picks the next skill, and the classical `SkillBrain` runs it with the same monitors,
held-fruit pre-emption guard, drone idle hover, fruit events and task bookkeeping as fsm/bt. This
makes "LLM vs FSM as the decision layer" an apples-to-apples comparison. It also works with
learned controllers: `{type: rl, decider: llm}` uses PPO for the grasp and the LLM for the plan.
Hot-swap with `brain.set_decider(...)`. `collect_llm_metrics(sim)` includes these deciders.
A `vla` decider (the TinyVLA skill head) is registered as well.

**Mixed fleet.** `configs/scenarios/mixed_brains.yaml` puts Claude on one harvester, Ollama Qwen on
another (with a vLLM/llama.cpp alternative), the VLA on a picker drone and fsm on the rest. It runs
offline; verified for 40 s, where both LLM robots switched to mock with a log line:
```
[agsim.llm] robot harvester_claude_0: LLM backend 'anthropic:claude-opus-5-5' unavailable -> using offline MOCK policy instead. Reason: no Claude credentials (run `ant auth login` or set ANTHROPIC_API_KEY)
```
The header comments of that file give the exact commands for each real backend.

**Tests.** `tests/unit/control_agentic/test_sim_integration.py` checks:
* task attribution;
* belief-id events and task closure with the real skills on the classical harness;
* hybrid and rl + `llm` decider closed loops (2 picks, exactly one `task_done`, planner events);
* hot swap fsm → llm;
* a real `Simulation(small_test)` with all robots on llm/mock (≥2 decisions, 0 rejections, 0 backend errors);
* mock choices on **real observations**: scout task → `scan_tree(tree, +1)`; harvest_fruit → `pick_fruit(nearest listed belief id)`; payload full → `unload`; battery 0.1 → `recharge`; harvest_tree_side → `pick_visible`.

`test_open_backends.py` adds the probe and up-front-fallback tests. Last run: `pytest -q tests/unit/control_agentic` → 304 passed.

