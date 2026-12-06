# control_classical work log
## Current state            (rewrite in place)
- 2026-12-06 (agent_core): harvest fixes in skills/nav/executive (camera_yaw_offset, side-camera scans, per-pick fruit events, confirmed-only pick targets, drone PI servo / body hold + arm reach / stall->egress->blocked, aisle-centre egress, ground goto near-goal stall watchdog, missing needs 2 s unseen, nav failures report goto reason). Open: mpc brain harvests 0 (MPPI base tracker can not reach stand-off). tests 102 passed.
- DONE (scope complete): nav.py, planning.py, skills.py, executive.py, brains/{__init__,fsm,bt,mpc,hybrid}.py,
  tests/unit/control_classical/{conftest,fakes,test_nav_goto,test_drone,test_pick,test_brains,test_mpc,test_skills_api}.py,
  docs/teams/control_classical.md (design, verification numbers, limitations, contract requests).
- In progress: nothing.
- Last test run: `pytest -q tests/unit/control_classical/` → 98 passed (≈9 s) @ 2026-12-05T21:50
## Next steps               (ordered; rewrite in place)
1. Integration with real robots/world/sensors (integrator): check contract requests in docs/teams/control_classical.md §5.
2. Possible improvements: Reeds-Shepp/bulb-turn planner for Ackermann; faster MPPI (numba); force-on-stem aware detach with real tool feedback.
## Decisions & rationale    (append)
- Shared executive (decider returns desired SkillCall every tick; executor pre-empts unless holding a fruit) — so fsm/bt/mpc/hybrid/LLM deciders share bookkeeping & event emission.
- Side convention: side=+1 is the tree face toward left normal of canonical row direction (u_x>0) — documented in nav.py.
- Ackermann: route starting behind the robot first drives forward to lane end + headland offset (R+1) then re-plans (no on-the-spot turns).
- Detach detection without feedback: ee displacement > 6 cm while holding, or F/T force drop; optional tool feedback msg under sensors 'tool'/'pick_outcome'.
- Ackermann lane entry: insert lead-in point R+0.5 m outside lane end on lane axis — PP otherwise cuts the corner tree.
- MPPIPathTracker: PP rollout injected as extra sample; Ackermann reversal → pure pursuit (contouring cost local minimum).
## Contract requests / cross-team notes   (append)
- robots: expose pick outcome (PickOutcome-like with .status) in obs.sensors['tool']; tool='release' with base stopped near a bin and nothing held => dump payload; tool='release' while holding detached fruit => stow onboard (payload+1); charging when stopped within ~0.6 m of station.
- robots: spec.params keys used: min_turn_radius | wheelbase+max_steer, arm_mount(s), bin_offset, steering.
- sensors: DetectionsMsg.camera_pose forward axis x (or z optical) used for "should see" check.
## Journal                  (append, newest last, timestamped `date -Is`)
- 2026-12-05T13:40 — read contracts; wrote nav.py, planning.py, skills.py.
- 2026-12-05T14:00 — after rate-limit interruption: verified files on disk; wrote executive.py, brains fsm/bt/mpc/hybrid/__init__; fakes.py; goto smoke tests pass; fixed Ackermann looping (turnaround via headland).
- 2026-12-05T21:20 — 2nd rate-limit resume. Fixed: Ackermann lane lead-ins (corner-tree clip), corner slow-down in PathTracker, Stanley at virtual front axle, false F/T detach detection on pull-mode switch. nav/drone/pick suites: 36 passed.
- 2026-12-05T21:50 — brains tests (incl. 40-seed BT≡FSM differential), MPPI tests (MPPIPathTracker rewritten: contouring cost, PP-seeded, PP fallback for Ackermann reversals), skill API tests; docs/teams/control_classical.md written. 98 passed.
