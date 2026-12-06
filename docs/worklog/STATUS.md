# AgSim — overall project status (integrator)

## Phase
Phase 1 — parallel team build (10 teams). Next: integration → independent black-box verification → perf benchmarks → .pptx.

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
- 2026-12-05 — User asked for continuity logging → this protocol (docs/worklog/README.md) sent to all teams.

## Resume instructions (if the integrator session is lost)
1. Read ARCHITECTURE.md, this file, and every docs/worklog/<team>.md.
2. For unfinished teams, start a fresh agent with its original scope (ARCHITECTURE.md ownership table) and tell it to read its log first.
3. Then continue the phase list above.
