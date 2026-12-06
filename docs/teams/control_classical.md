# Control-classical: skill library + classical brains

Owner files: `agsim/control/skills.py`, `agsim/control/nav.py`, `agsim/control/planning.py`,
`agsim/control/executive.py`, `agsim/control/brains/{__init__,fsm,bt,mpc,hybrid}.py`,
`tests/unit/control_classical/`.

Everything uses only `Observation` (pose_est, ee_pos, tool_state, sensors/new_msgs, belief,
prior_map, peers). No `env`, no ground-truth ids for decisions (a unit test greps the sources).

## 1. Skill library (`agsim.control.skills`)

```python
from agsim.control.skills import SKILLS, make_skill, tool_specs, validate_params
sk = make_skill("pick_fruit", {"belief_id": 7}, spec=obs.spec, ctx={"home": home_pose})
cmd = sk.tick(obs)        # each control step (start() is lazy); sk.status in running|success|failure
sk.result                 # dict, always has 'reason' ('ok' on success)
sk.halt(obs)              # pre-emption: stops children, returns a hold command
tool_specs(spec)          # [{'name','description','input_schema'}] filtered by kind + capabilities
```
`SKILLS[name](**params)` also works (the LLM brain does this); params are validated against
the strict schema in the constructor (`SkillParamError`). Availability:
`cls.supports(spec)` = kind in `cls.kinds` and all `cls.requires` in `spec.capabilities`
(scan_tree also needs a camera; unload needs payload capacity, transport or flight).

| skill | params (required **bold**) | kinds / requires | result keys | failure reasons |
|---|---|---|---|---|
| goto | **x**, **y**, z, yaw, speed | all | reached, dist, phase | blocked, timeout |
| scan_tree | **tree_id**, **side** (+1/-1) | all with camera | n_detections, new_fruit, viewpoints, skipped | invalid, goto reasons |
| pick_fruit | **belief_id** | requires `harvest` | picked, belief_id, fruit_id, attempts, approach, pull_mode | missing, unreachable, blocked, missed, slipped, knocked_off, detach_failed, payload_full, timeout |
| pick_visible | **tree_id**, **side**, **max_fruits** | requires `harvest` | picked, failed, details [[belief_id, reason]] | invalid, goto reasons |
| unload | bin_id | carriers & drones | unloaded, bin_id | no_bin, timeout, goto reasons |
| recharge | station_id | all | soc, station_id | no_station, not_charging, timeout |
| hover_or_wait | **seconds** | all | waited | – |
| return_home | – | all | reached, home | no_home, goto reasons |

`ctx` (not in the LLM schema) holds tuning and brain facts — `DEFAULT_CTX` in skills.py:
`home`, `tracker` (pure_pursuit | stanley | mppi), `ee_controller` (servo | mppi), tolerances,
drone safe margin (1.0 m above highest canopy), scan standoff/levels, pull force ramp
(5 N + 15 N/s up to 40 N), `max_attempts` (3), etc.

### Side convention (`side` = ±1)
Row direction u = direction of the nearest lane, made canonical (u_x > 0, or u_y > 0 for N-S rows);
n = left normal (-u_y, u_x). `side=+1` is the tree face toward +n (north face for E-W rows).

### goto
* Ground: `nav.plan_ground_path` — straight line if it clears all trunk/canopy circles
  (radius max(0.3, 0.6·canopy_r) + half width), otherwise Dijkstra on the lane graph
  (lane centrelines + headland nodes at lane ends ± `headland_offset`, linked across rows).
  Tracking: pure pursuit (lookahead 0.6 + 1.0·v m, corner slow-down, turn-on-the-spot above
  1 rad heading error for skid-steer) or Stanley (virtual front axle). Ackermann (`large_4w`, or
  `spec.params['steering']=='ackermann'`): R_min = `params.min_turn_radius` or
  wheelbase / tan(max_steer); curvature is clamped to 1/R_min, v ≥ 0, w = 0 when v = 0; a route
  that starts behind the robot first drives forward out of the lane into the headland
  (lane end + R+1 m), and every lane entry gets an aligned lead-in point R+0.5 m outside the lane.
  LiDAR stop (LaserScan or PointCloud, mounts from `spec.sensor_frames`): stop if a return lies
  in the forward corridor |y| < half width + 0.1 m, 0.35 m + 1 s·v ahead; peers are treated as
  obstacles too; > `blocked_timeout` (8 s) obstructed → `blocked`.
* Drones: `nav.plan_drone_route` — direct if the horizontal segment avoids every canopy circle
  inflated by 0.6 m + drone radius (same aisle / open ground); otherwise
  egress (horizontal, only if starting inside the zone) → climb → cruise at
  `safe_alt` = max canopy top + 1 m → descend at a point outside the zone → horizontal approach.
  World-frame velocity P-control (saturated), yaw rate P-control.

### scan_tree
Viewpoints on the requested side: drones 3 heights (35/65/95 % of tree height) × 3 along-row
offsets (±0.45 m), serpentine, facing the canopy (camera yaw offset from `sensor_frames`);
ground robots 3 stops in the side lane. 0.8 s dwell each. `new_fruit` = growth of `belief.m`.

### pick_fruit (state machine)
`navigate → settle → pregrasp → servo → grasp → detach → stow` with `retreat` for retries.
* Base stand-off (`planning.ground_standoff`): in the nearest lane at the fruit's along-row
  coordinate, optionally shifted toward the tree up to the lane edge, yaw along the lane
  (both directions tried), arm chosen from `params['arm_mounts']`; reach check
  |fruit − shoulder| ≤ 0.92·arm_reach → else `unreachable` **before driving**.
* Approach direction (`planning.approach_candidates`): outward horizontal, from below 25°/45°,
  yawed ±30° along row; cost = (1−outwardness) + 0.4·above + clutter (Gaussian corridor
  6 cm around neighbouring belief fruits) + 400·lateral covariance trace − below bonus.
  Pre-grasp distance 0.12 m + 3σ_max(cov) (≤ 0.25 m).
* Visual servoing: `FruitTracker` alpha-beta filter on fresh detections associated by position
  gate (≥ 6 cm, widening while unseen), predicted 80 ms ahead (swing + latency); ee advances
  along the approach axis at 0.10 m/s only while it keeps up with the moving target.
* Failure detection: `missing` – ≥ 6 camera frames whose `camera_pose` points at the estimate
  (±30°, < 3 m) without a match and never seen; `knocked_off` – previously seen fruit now
  > 15 cm lower / falling fast or vanished; `blocked` – F/T > 15 N, tool feedback 'blocked', or
  no ee progress for 1.5 s → next approach, `blocked` when all exhausted; `unreachable` – ee
  can't reach pre-grasp (IK) for all approaches; `missed` – gripper closes empty 3×.
* Detach: pull along −(stem axis) (stem axis from a pendulum sphere fit of the tracked swing,
  else +z), force ramp, sequence axial → axial+twist (0.6 N·m) → bend (0.8 perpendicular);
  detached when ee moves > 6 cm while holding, or wrist force collapses below 30 % of
  min(peak, commanded), or tool feedback 'detached'. Lost grip → `slipped` (retry, 3 attempts).
* Stow: ground → ee to `params['bin_offset']` (body, default (−0.25, 0, 0.5)) + `release`;
  drones without storage carry the fruit to the nearest bin (+0.8 m) and release.
* Drones servo with the body (velocity commands drive the measured ee); hover-stabilise
  (|v| < 0.08 m/s for 0.6 s) before the approach.

## 2. Brains

All classical brains share `agsim.control.executive.SkillBrain`: a **decider** returns the
`SkillCall` that should run *now* (called every tick); the executor starts / ticks / pre-empts
skills (never while a fruit is held), converts results to `BrainEvent`s and keeps `BrainMemory`.
Coordinator tasks expand via `plan_for_task`: scout_tree → scan_tree (side or both sides),
harvest_fruit → pick_fruit per belief id, harvest_tree_side → pick_visible, goto, recharge,
unload, transport → goto + unload. Events: `task_done` (results list), `task_failed` (reason),
`fruit_picked` (belief_id, fruit_id), `fruit_lost` (slipped/knocked_off/missing),
`need_unload`, `low_battery` (latched, released at `recharge_soc`).

| brain | what |
|---|---|
| `fsm` | explicit states IDLE/TASK/UNLOAD/RECHARGE/SCOUT/HOME with guarded transitions (priority recharge > unload > task > auto-scout > idle). Pure scouts (`scout` w/o `harvest`) auto-scan trees after `auto_scout_delay` s without tasks. `idle_home_after` (off by default). |
| `bt` | small reactive BT library (Sequence, Fallback, Inverter, Condition, Action), tree from dict/YAML (`cfg.tree`), `register_condition/register_action` for custom leaves. Default tree = FSM behaviour. |
| `mpc` | FSM decisions + MPPI motion: `MPPIPathTracker` (contouring cost, PP-seeded, obstacle circles) for ground goto and `mppi_ee_step` for the pick servo. Generic `MPPI` solver (numpy-vectorised, warm-started). |
| `hybrid` | `decider:` fsm (default) / bt / registered name / `"module:Class"`; `set_decider()` hot-swap. |

### Plugging a planner into `hybrid` (LLM / VLA teams)
```python
from agsim.control.executive import LatchedDecider, SkillCall, next_task_call
from agsim.control.brains.hybrid import register_decider

@register_decider("my_llm")
class MyDecider(LatchedDecider):           # choose() only when nothing is running
    def choose(self, obs, mem):              # return None while still thinking (robot holds)
        return SkillCall.make("pick_fruit", {"belief_id": 7}, task_id=obs.tasks[0].id)
    # or: return next_task_call(obs, mem)    # classical default for the current task
```
`brain: {type: hybrid, decider: my_llm}`. A call with `task_id >= 0` (tag 'task') counts as a
step of that task; invalid calls are reported in `mem.last` (reason 'invalid'), not raised.

## 3. Verification (`pytest -q tests/unit/control_classical/` → 98 passed, 8.8 s)

Closed loop against independent fakes (`fakes.py`: kinematic unicycle / bicycle with steering
clamp, first-order-lag drone (τ = 0.3 s), ideal 0.6 m/s arm in a reach sphere, toy tool/fruit
physics with stem tether, perfect detector, ray-cast 2-D LiDAR, toy belief association).

| property | result |
|---|---|
| Lane-graph routes collision-free (4 lane pairs) | all segments clear of inflated trunks |
| goto convergence, 3 ground kinds × 3 goals | all reached; final error < 0.2 m (skid), < 0.5 m (Ackermann); min trunk clearance respected |
| cross-lane goto (lane 1 → lane 2 via headland) | small_4w/tank 19.5 s sim, 0.19 m; large_4w 59 s, 0.46 m; 0.2 ms/step |
| Tracking error, L-path, 0.4 m / 0.3 rad initial error | pure pursuit: max on straights 0.120 m, max incl. 90° corner 0.317 m, RMS 0.100 m; Stanley: 0.046 / 0.243 / 0.054 m |
| Ackermann min turning radius (6 random missions) | every command v ≥ 0, \|w\| ≤ v/R_min (R_min = 3.73 m), 0 violations |
| LiDAR obstacle stop | stops 1.14 m before obstacle at 0.8 m/s, `blocked` after timeout; resumes when cleared |
| Drone transit safety (30 random missions, property) | 1567 samples inside canopy zone (r+0.25 m) during transit, min altitude = canopy top + 1.00 m (bound: +0.5 m); 30/30 reached |
| scan_tree (drone, 9 fruit) | new_fruit = 9, viewpoints 9 |
| pick_fruit, perfect sensing | success for small_4w, tank, large_4w (~16 s sim), drone (~29 s, carries to bin) |
| swinging fruit (±3 cm, 1.2 s period) | success (visual servo) |
| blocked / unreachable / missing / knocked-off / slippery / 80 N stem | correct reason each: blocked (after trying alternative approaches), unreachable (decided at t < 1 s), missing, knocked_off, slipped (3 attempts, pull mode escalated), detach_failed |
| pick_visible | picks the 3 fruit on the requested side only |
| FSM/BT/MPC/hybrid closed loop harvest task | 2 × fruit_picked + task_done; payload 2 |
| scout drone FSM (scout_tree side 0) | both sides scanned, task_done, belief 0 → 3 |
| low battery + full payload (BT) | one low_battery, one need_unload, recharge then unload; SoC ≥ 0.95, payload 0 |
| **BT ≡ FSM differential** (40 random scripted scenarios, 400 ticks, stub skills with hashed outcomes) | identical started-skill logs and event streams; scenarios cover task/recharge/unload/scout/scan/pick/pick_visible/goto |
| MPPI vs zero control (unicycle, obstacle) | closed-loop cost 77.7 vs 408 (ratio 0.19); optimised open-loop sequence cheaper than zero sequence |
| MPPI Ackermann projection | 50 solves, all feasible |
| MPPI goto (skid cross-lane, Ackermann lane) | reached; ~5 ms/step (96 samples × 16 steps) |
| Schemas | Draft-7 valid, strict, names/params exactly per catalog; `validate_params` agrees with jsonschema on 13 cases |
| Info hygiene | skills/nav/planning sources contain no `env.`, `agsim.world`, `gt_id` |

## 4. Known limitations / open issues
* Ackermann same-lane reversal needs a bulb turn in the headland (pure-pursuit loop with
  R_min); no Reeds-Shepp reversing. `MPPIPathTracker` falls back to pure pursuit during
  Ackermann reversal manoeuvres (the contouring cost has a creeping local minimum there).
* Ground obstacle model of trees is conservative circles; real canopy overhang above the
  robot is not modelled (use LiDAR stop).
* Detach detection without tool feedback relies on ee displacement / F/T drop; a compliant
  branch that lets the ee move > 6 cm while attached would be misread as detached
  (stow then times out → reported `slipped`). Robots: please publish tool feedback.
* `missing` needs `DetectionsMsg.camera_pose` (forward = x or optical z) to know the fruit
  should be in view; without it the skill proceeds and ends with `missed`.
* pick_visible includes belief status ASSIGNED (may contend with another robot's assignment).
* MPPI is ~25× slower than pure pursuit (5 ms vs 0.2 ms per step); use `mpc` brain sparingly.
* Low battery with no charging station: the robot continues its tasks (no forced return home).

## 5. Contract requests (to robots / sensors / world)
* robots: publish last `PickOutcome` (object or dict with `status`) in `obs.sensors['tool']`
  (or 'pick_outcome'); `tool='release'` while holding a detached fruit → onboard storage
  (payload+1) or bin if over one; `tool='release'` with nothing held, stopped within ~2.5 m of
  a bin → dump payload; charging when stopped within ~0.6 m of a station (`Command.stop=True`).
* robots: `spec.params` keys read: `min_turn_radius` or `wheelbase`+`max_steer`, `steering`,
  `arm_mount` / `arm_mounts` (body-frame shoulder xyz per arm), `bin_offset`;
  `spec.sensor_frames` entries `(xyz, rpy)` for camera/lidar mounts.
* robots: `Command.target_fruit` is filled from the data-association fruit id of the tracked
  detection (-1 if never seen) — robots may also pick the fruit nearest to the gripper.
* sensors: `DetectionsMsg.camera_pose` = (x, y, z, roll, pitch, yaw) of the camera in `map`.
* coordination: `Task.side` 0 → scan both sides; `harvest_fruit.fruit_ids` are **belief ids**;
  `meta.max_fruits`, `meta.bin_id`, `meta.station_id` optional.
* world: prior_map `trees[*].pos` = (x, y, z_base), `height` above base, `canopy_radius`;
  `lanes[*]` p0/p1 at row ends (centre line), `width` drivable width.


## Updates 2026-12-06 (agent_core harvest debug)
New ctx keys: `grasp_max_speed` 0.12, `drone_arm_ext` 0.25, `missing_time` 2.0, `stall_timeout` 8.0, `stall_accept_dist` 0.4.
Drone pick = body position hold (PI) at a stand-off + arm reach; goto stall -> egress to aisle centre -> 'blocked'; scans
skip blocked viewpoints. Ground goto near-goal stall watchdog (succeeds reached=False within 0.4 m). pick_visible targets
CONFIRMED/ASSIGNED tracks only and emits a fruit event per pick. scan_tree `new_fruit` = new confirmed tracks on that tree.
Known open: `mpc` brain (MPPI base tracker) harvests 0 on small_test; drone picker harvests 0 (see agent_core log).
