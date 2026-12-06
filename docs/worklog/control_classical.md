# control_classical work log
## Current state            (rewrite in place)
- Done (on disk, importable):
  - `agsim/control/nav.py` — MapView (prior-map cache), lane graph + headland Dijkstra planner, PathTracker (pure pursuit / Stanley, Ackermann curvature clamp), drone route planner (egress/climb/cruise/descend/approach), lidar_obstacle_ahead.
  - `agsim/control/planning.py` — approach_candidates, ground_standoff, FruitTracker (alpha-beta, gate assoc), stem_axis_estimate, PULL_SEQUENCE / pull_direction.
  - `agsim/control/skills.py` — SKILLS (goto, scan_tree, pick_fruit, pick_visible, unload, recharge, hover_or_wait, return_home), validate_params, make_skill, tool_specs, DEFAULT_CTX. Compatible with LLM team (`SKILLS[name](**params)`, kinds/requires).
  - `agsim/control/executive.py` — SkillCall, BrainMemory, plan_for_task, SkillBrain shell (decider + executor + events), LatchedDecider.
  - `agsim/control/brains/{__init__,fsm,bt,mpc,hybrid}.py` — registry shows bt, fsm, hybrid, llm, mpc.
  - `tests/unit/control_classical/fakes.py` — FakeOrchard, FakeRobot (unicycle/bicycle/drone lag/ideal arm/tool), FakeFruits, make_belief, Harness.
- In progress: smoke-testing pick_fruit with fakes (scratch script /tmp/claude-1000/s/702463532413/scratchpad/pick.py); goto smoke OK for small_4w/tank/large_4w/drone.
- Last test run: no pytest files yet.
## Next steps               (ordered; rewrite in place)
1. Make pick_fruit pass smoke scenarios (perfect, swing, blocked, unreachable, slipped, missing, drone).
2. Write pytest files: test_nav.py, test_drone.py, test_pick.py, test_brains.py (FSM≡BT differential), test_mpc.py, test_skills_api.py.
3. docs/teams/control_classical.md with numbers.
4. Final report to coordinator.
## Decisions & rationale    (append)
- Shared executive (decider returns desired SkillCall every tick; executor pre-empts unless holding a fruit) — so fsm/bt/mpc/hybrid/LLM deciders share bookkeeping & event emission.
- Side convention: side=+1 is the tree face toward left normal of canonical row direction (u_x>0) — documented in nav.py.
- Ackermann: route starting behind the robot first drives forward to lane end + headland offset (R+1) then re-plans (no on-the-spot turns).
- Detach detection without feedback: ee displacement > 6 cm while holding, or F/T force drop; optional tool feedback msg under sensors 'tool'/'pick_outcome'.
## Contract requests / cross-team notes   (append)
- robots: expose pick outcome (PickOutcome-like with .status) in obs.sensors['tool']; tool='release' with base stopped near a bin and nothing held => dump payload; tool='release' while holding detached fruit => stow onboard (payload+1); charging when stopped within ~0.6 m of station.
- robots: spec.params keys used: min_turn_radius | wheelbase+max_steer, arm_mount(s), bin_offset, steering.
- sensors: DetectionsMsg.camera_pose forward axis x (or z optical) used for "should see" check.
## Journal                  (append, newest last, timestamped `date -Is`)
- 2026-12-05T13:40 — read contracts; wrote nav.py, planning.py, skills.py.
- 2026-12-05T14:00 — after rate-limit interruption: verified files on disk; wrote executive.py, brains fsm/bt/mpc/hybrid/__init__; fakes.py; goto smoke tests pass; fixed Ackermann looping (turnaround via headland).
