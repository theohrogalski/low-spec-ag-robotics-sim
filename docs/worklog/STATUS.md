# AgSim — overall project status (integrator)

## Phase
Phase 2 — integration done (agents A/B/C complete), .pptx built. Next: independent black-box verification auditors; open issues below.

## Teams (log file → scope)
| Team | Log | Scope |
|---|---|---|
| world | world.md | orchard gen, fruit/branch dynamics, pick physics, visibility |
| robots | robots.md | URDFs (6 robots), parser, dynamics, arms/IK |
| sensors | sensors.md | IMU, GNSS, odom, LiDAR, RGB-D, detector, EKF |
| perf | perf.md | numba / C++ / torch raycasters, profiler |
| control_classical | control_classical.md | skills, fsm, bt, mpc, hybrid |
| control_learning | control_learning.md | PPO, diffusion, VLA (+ open-source VLA adapters) |
| control_agentic | control_agentic.md | LLM brain + allocator; Claude, Ollama, OpenAI-compat, HF local, mock |
| runtime | runtime.md | sim loop, belief, coordinators, recorder, CLI/sweeps |
| ros | ros.md | ROS 2 pkgs, RosBus, launch, C++ safety node |
| gui | gui.md | ModernGL + imgui renderer/dashboard |

## Journal
- 2026-12-05 — Contracts written (ARCHITECTURE.md, base classes, reference raycaster verified vs Beer–Lambert theory). 10 teams launched.
- 2026-12-05 — User added: agentic brains must support open-source models (sent to agentic team); open-source VLAs (sent to learning team).
- 2026-12-05 — All teams interrupted by API rate limit mid-work; resumed after reset. ~25k lines on disk at that point.
- 2026-12-05 — User approved git commits: first commit caa681f on `dev` (231 files); auto-snapshot loop started.
- 2026-12-05 ~21:30 — Second usage-limit interruption; all 10 worklogs present; state captured by auto-snapshot 3a7329d. Teams resumed from their worklogs after reset.
- 2026-12-05 — User asked for continuity logging → this protocol (docs/worklog/README.md) sent to all teams.

## Git
Branch `dev` (master is empty/unborn). Integrator-only commits: milestone commits + WIP auto-snapshot every 30 min via `scripts/git_autosnapshot.sh 1800 20` (bounded ~10 h; restart it in a new session if needed).

## Team completion
- perf — DONE (reviewed). numba/native/torch raycasters exact vs oracle (0 non-grazing mismatches); numba 1.5–3.7M rays/s, native 1.8–6.7M rays/s (≈1200–5400× reference). Integrator re-ran: 20 passed. Kept its agsim/__init__.py Oryon numba workaround.
- control_classical — DONE (reviewed). 8 skills (strict schemas), fsm/bt/mpc/hybrid on shared executor; 98 tests pass (integrator re-ran). Tested on fakes only. Contract requests forwarded to robots (tool outcome in obs.sensors['tool'], release semantics, charging, spec.params min_turn_radius/arm_mounts/bin_offset), sensors (DetectionsMsg.camera_pose map frame), runtime (task fruit_ids = belief ids; side 0 = both).
- control_agentic — DONE (reviewed). Backends anthropic/ollama/openai_compat/hf_local/mock, normalisation+retry, validator, llm brain, llm allocator, bench hook; 291 tests pass (integrator re-ran). No real model calls made (no credentials/servers). INTEGRATION ISSUE: full-sim 150 s run, all 8 robots llm/mock → 0 fruit harvested (2 tasks done, 10 failed) and 150 s sim took 240 s wall. Not yet compared with fsm baseline — investigate at integration.
- sensors — DONE (reviewed). IMU/GNSS/odom/lidar2d/3d/rgbd/detector/battery/ft/baro + 15-state ES-EKF + factory; statistically verified vs datasheets (Allan, KS, NEES, recall curve); 65 tests pass (integrator re-ran). Perf hotspot: drone detector ~68 ms/frame, 80% in world.fruit_visibility using numpy raycaster → world must use get_raycaster(compute.raycaster). Requests forwarded to runtime (depth via extra_msgs, set_pose_provider(est), build_estimator_for, step robots before first sensor update), ros (AltitudeMsg, twist_cov), world (fast raycaster), robots (confirm twist linear is body frame for drones).
- runtime — DONE (reviewed). Simulation, belief fusion, market/decentralized coordinators, greedy/hungarian/auction allocators, recorder+loader+imitation dataset, agsim-run/sweep/report, 6 scenario configs; 167 tests pass. BLOCKERS for integration: (1) small_test 180 s → 0 fruit harvested (picks never succeed; scan side ~40 s) — owners robots/control_classical/world; (2) default scenario 0.8× real time (sensors 11.7 ms/step, physics 1.5 ms) — target ≥10×; small_test 6.6×. ROS bridge reads est.pose (should be pose_est) — forwarded.

- world — DONE (reviewed later in integration). OrchardEnv, 4 architectures, 4 crops, pendulum/branch dynamics, pick physics, visibility (standard 36% fully hidden; ordering standard<v_trellis<wall); 42 tests.

## 2026-12-06 consolidation (user request: ~3 sub-agents)
After 3rd usage-limit stop, the 10 team agents are retired. Three consolidated agents continue, each reading the team worklogs it inherits:
- **A core-integration**: world, robots, sensors, runtime, control_classical, perf. Finish robots docs; outstanding contract wiring; HARVEST DEBUG (small_test harvests 0); PERF to ≥10× RT on orchard_default. Log: docs/worklog/agent_core.md
- **B ml-agents**: control_learning (finish tests/docs/checkpoints) + control_agentic; integrate rl/diffusion/vla/llm/hybrid brains into real sim once A gets harvesting. Log: docs/worklog/agent_ml.md
- **C interfaces**: ros (live tests, real sim, pose_est fix, docs) + gui (dashboard/app/real sim/bench/screenshots/docs). Log: docs/worklog/agent_interfaces.md
- 2026-12-06 — 4th usage-limit stop (A, C); checkpoint committed; autosnapshot loop restarted; A and C resumed from logs.
- Agent C (interfaces) — DONE 2026-12-06 (reviewed). ROS on real sim (41 topics, 3 services, C++ safety monitor, distributed brains; ROS bus +7% overhead idle, +60% all subscribed), GUI low 51.5 / medium 30.9 / high 9.5 FPS on llvmpipe @1280x720 (sim in separate process), 8 screenshots in docs/screenshots/. Integrator fixes: registry bus provider adds agsim.ros.bus; flaky test_remote_brain_drives_robot (2/5 fail → 0/10) — DDS discovery race on lazily-created brain_events publisher (BrainNode now creates it in _setup; test waits for publisher). 96 ROS+GUI tests pass. Note for pptx: fruit small/hard to see in wide shots.
- Agent B (ml-agents) — DONE 2026-12-06 (reviewed). PPO/diffusion/TinyVLA checkpoints (56/714/687 kB); 365 tests; LLM+VLA deciders for hybrid; backend availability probe with mock fallback; mixed_brains.yaml; brains comparison (smoke-level, pre-A-fix) in docs/results/brains_comparison.md. Fixed openpi handshake hang (cause of intermittent pytest hangs). Requests forwarded to A: belief duplicates (4,800 new fruit on one tree side), many pick_fruit 'unreachable' mid-navigation, picker drone rarely harvests, cameras render_images off by default. Re-run comparison after A: `python scripts/compare_brains.py --duration 300 --seeds 5`.
- Agent A (core integration) — DONE 2026-12-06 (reviewed). 23 bug fixes (B1–B21 + B's findings; see docs/worklog/agent_core.md). small_test harvest 0 → 6.6±3.4 fruit/300 s (fsm, 5 seeds); belief precision 0.20 → 0.71–0.82. orchard_default 1.22× RT (target 10× NOT met; sensors 6.1 ms/step). Picker drones still harvest 0; mpc brain 0; orchard_default recall 0.42. Integrator: full suite `python -m pytest -q tests` → 971 passed in 127 s.
- Deck — presentation/AgSim.pptx (20 slides) from presentation/build_deck.py + deck_data.json (every number cites its source). Rebuild: `python presentation/build_deck.py`. Validated with the pptx skill validator + geometric text-fit check; NOT visually rendered (LibreOffice not installed, no sudo) — open it once in PowerPoint to eyeball.

- Black-box auditor — DONE 2026-12-06 (reviewed). 204 tests in tests/verification/test_bb_*.py from docs only; 3 strict xfails = AUDIT-1..3 (docs/worklog/auditor.md). Full suite 1172 passed + 3 xfailed.

- 2026-12-14 — README.md added. Fixes: intermittent hang in numba fruit-grid builder (half-marked invalid rows in an np.empty buffer → y/z loops over uninitialised bounds); numpy grid builder admitted ±inf fruit (finite check after clip); one-time warning when a requested raycaster is unavailable; AUDIT-2. Full suite 1174 passed, 2 xfailed.

## Open issues (after Phase 2)
1. Picker drones harvest 0 (wrist-cam tracking, trellis contact, ~0.3 m float-RTK error under canopy).
2. orchard_default 1.22× RT vs 10× target — needs skill-dependent sensor rates, numba visibility/detector, idle-robot physics decimation.
3. mpc brain harvests 0 (base never settles at stand-off pose).
4. orchard_default belief recall 0.42, 1,449 duplicate tracks.
5. No real LLM/VLA model exercised (no credentials/servers/GPU).
6. AUDIT-3: in-sim EKF pose_cov overconfident (NEES 4.8 scout / 8.5 picker drone / 14.8 harvester vs ~3) — likely contributes to 1 and 4.
7. AUDIT-1: sim.reset(seed) after a run does not reproduce a fresh run (state survives reset; diverges at t=4.26 s).
8. ~~AUDIT-2~~ FIXED 2026-12-14: raycasters registered in the plugin registry (lookup/available).
9. Realism note: drop to an empty bin's floor (0.57 m) damages fruit; review bin release.

## Phase 2 (integration) plan
1. Wait for world + robots to finish (they change the pick path).
2. Harvest debug: trace one pick end-to-end on small_test with fsm; fix until fruit reach bins.
3. Perf pass on default scenario to ≥10× (fast raycaster in visibility, sensor rates/decimation, detector culling).
4. Then black-box auditors, GUI on real sim, pptx.

## Resume instructions (if the integrator session is lost)
0. `git log --oneline` on `dev` to see the last checkpoint.
1. Read ARCHITECTURE.md, this file, and every docs/worklog/<team>.md.
2. For unfinished teams, start a fresh agent with its original scope (ARCHITECTURE.md ownership table) and tell it to read its log first.
3. Then continue the phase list above.
