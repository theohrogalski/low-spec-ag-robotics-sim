# Runtime team: simulation loop, coordination, data, experiments

Owned files: `agsim/core/sim.py`, `agsim/coordination/{comm,belief,allocators,coordinator,__init__}.py`,
`agsim/data/{recorder,loader,dataset}.py`, `agsim/experiments/{cli,sweep,report}.py`,
`configs/scenarios/*.yaml` (the variants listed below), `tests/unit/runtime/`.

## 1. Simulation (`agsim.core.sim.Simulation`)
The API follows ARCHITECTURE.md exactly: `Simulation(cfg | path, overrides=None, seed=None, record=None)`,
`reset(seed)`, `step()`, `run(duration, callback)`, `set_brain`, `set_allocator`, `snapshot()`,
`metrics()`, `perf()`, `close()` (which returns the run dir). It also provides `observation(rid)` and `robot_status()`.
Attributes: `t, step_count, dt, seed, env, robots, robot_by_id, brains, estimators, belief,
coordinator, bus, recorder, comm, task_queues (rid -> [Task]), prior_map, spawn_poses, info`.

* **Build** (everything goes through the registry): bus → env → robots (`<fleet.name>_<k>`, dense index;
  cfg = `{type: entry.robot}` ⊕ `robot_types[type]` ⊕ `entry.robot_cfg`) → sensors
  (`agsim.sensors.build_sensors_for(robot, entry.sensors, rng_hub)`; a robot keeps sensors it
  attached itself when the entry has no `sensors` key) → brains (`brains[entry.brain]`, a type
  name, or a dict) → BeliefManager → coordinator (`coordination` + seed) → CommModel → recorder.
  `plugins: [module, ...]` in the config imports extra plugin modules first (this also works in sweep workers).
* **Estimators**: `agsim.sensors.build_estimator_for(robot, sensors, cfg)` (ES-EKF; cfg
  `estimation` ⊕ `entry.estimator`). The sim falls back to ground truth when `estimation.type: truth`,
  when the module is missing, or when the robot has no IMU, odometry or GNSS. The fallback is
  recorded in `sim.info['estimator_fallback']` with a warning. Messages are fed through `on_msg(name, msg)`.
  The call signature is resolved once by name (`msg, t, name, robot`).
* **Determinism**: `reset()` rebuilds every stochastic component from `RNGHub(seed)`. The same
  (config, seed) gives identical metrics, poses, fruit states and belief, and `reset()` reproduces the run.
* **Step order** (ARCHITECTURE.md): env.step → robot.step ×N → `t = step·dt` → due sensors → bus
  `/<rid>/<topic_suffix>` → estimator → `DetectionsMsg` into the belief → comm broadcast (peer table) →
  due brains `act(obs)` (with an e-stop override if `bus.estopped(rid)`) → apply_command → drain
  brain outboxes and `env.events` (belief lifecycle, coordinator queue, event log) → collision bookkeeping
  (20 Hz) → due coordinator (`coordination.update_hz`, default 2 Hz) → `belief.maintain` (1 Hz) →
  recorder → `bus.spin_once()`.
* **Multi-rate**: `RateTimer(hz)` follows the same rule as `Sensor.due`: it fires at the first step with t ≥ next
  and over T seconds fires ⌊T·f⌋±1 times. When dt > period it resyncs instead of bursting.
* **Observation**: `pose_est`/`pose_cov`/`twist_est` come from the estimator; `ee_pos` is mapped into the
  estimated frame; `battery` comes from BatteryMsg when present; `sensors` (latest) and `new_msgs` (since
  the last act) are filled; `tasks` is the robot's queue; `belief` is a **read-only** `FruitBeliefView`;
  `prior_map` holds `{lanes, trees, bins, charging, bounds}`; `instruction` comes from the entry, the brain
  cfg or the top-level config; `peers` comes from the comm model (estimated pose, kind, status, stamp;
  delayed by latency, dropped, range-limited).
* **Spawn**: ground robots are placed first, largest first, at the min-s headland in front of the
  lane centres facing into the rows, then the opposite headland, then further back. Drones go on the same
  grid. Every pose keeps `sim.spawn_clearance` (0.3 m) from canopies and from other footprints, inside
  `env.bounds()`. `fleet[i].spawn: [[x,y,yaw],...]` overrides this.
* **Snapshot**: follows the schema exactly; the fruit and belief arrays are views. **Metrics** (cached per step):
  `harvested` (IN_BIN + DAMAGED), `harvested_good`, `dropped`, `damaged`, `on_tree`, `held`,
  `harvest_rate_per_hour`, `picks_reported`, `pick_failures`, `pick_success_rate`
  (fruit_picked / (fruit_picked + pick_failed + fruit_lost)), `cycle_time_s` (harvester robot-seconds /
  harvested; per robot: picking span / (picks−1)), `detection_precision`, `detection_recall`,
  `belief_tracks/confirmed/duplicates/false_positive`, `belief_coverage` (trees with ≥ 1 confirmed
  track), `energy_j`, `energy_per_fruit_j`, `distance_m`, `idle_frac` (empty task queue),
  `collisions` (rising edges of `state.collided`), `robot_robot_collisions` (footprint overlap),
  `tasks` (created/done/failed per kind), `world_events`, `brain_events`, `per_robot{...}`, `perf`
  (wall time, RT factor and the per-phase `agsim.perf.Profiler` ms when `sim.profile: true`). Everything
  except `perf` is deterministic.

## 2. Fruit belief (`agsim.coordination.belief.BeliefManager`)
This is multi-robot detection fusion into static-target tracks. It duck-types `FruitBelief`, and brains get `view()`.
* **Gating**: |z−x| ≤ `gate_dist` **or** Mahalanobis² ≤ `gate_chi2` (11.34 = χ²₃ at 99%), always
  ≤ `gate_max` (3·gate_dist). Tracks are looked up through a spatial hash (cell = gate_max) and gating
  is batched per message.
* **Association**: one-to-one per frame, Hungarian (default) or greedy NN. This keeps neighbouring
  fruit in a cluster from merging.
* **Update**: a Kalman static target, P←P+q·I, K=P(P+R)⁻¹. With q=0 this is the sample mean.
* **Detection covariance calibration**: R ← `cov_scale`·R, with the smallest eigenvalue floored at
  `min_sigma`². Defaults are 1 and 0; `orchard_default.yaml` sets 2.0 and 0.02 (see the evidence below).
* **Lifecycle**: CANDIDATE → CONFIRMED when n_obs ≥ `min_obs` and evidence > 0. Evidence is +1 per hit
  and −`miss_evidence` per in-view miss (camera +x axis, `view_fov_deg`, `view_range`; new tracks are
  exempt in their own frame). Tracks become REJECTED when they are stale candidates (`candidate_timeout`)
  or when evidence < `reject_evidence`. BrainEvents: `fruit_picked` → PICKED; `fruit_lost` → PICKED +
  `lost`; `pick_failed`/`task_failed` with `belief_id` → FAILED, attempts+1 (once per failure
  episode). Coordinators use `mark()` for ASSIGNED and for re-opening.
* `gt_id` is the majority ground-truth id, used **for metrics only**: `detection_metrics(n_true)`
  and `position_errors(true_pos)`.

## 3. Coordination
**Comm model** (`CommModel`): range (m, inf/0 = unlimited), constant latency (+ jitter) and Bernoulli
drop. It provides `adjacency`, `components`, and the `send`/`deliver` queue.

**Allocators** implement `assign(robots, tasks, cost_fn)`. Robots may carry `slots` and `pos`; inf
cost means infeasible.
* `greedy`: globally cheapest pair first.
* `hungarian`: exact. It maximises the number of feasible pairs first, then minimises total cost (scipy JV).
  Slots are handled by replicating robot rows.
* `auction`: CBBA-lite / CBAA (Choi, Brunet & How, IEEE T-RO 2009) with fixed bids −cost. Each round
  is bundle building, then max-bid consensus over the comm graph with per-round link drops. It converges
  when nothing has changed for N rounds. `last_stats` holds rounds, messages, conflicts and
  consensus_time = rounds·(latency+round_period). With `resolve_conflicts: false`, disconnected
  components can claim the same task.
* `llm` is the agentic team's allocator (`llm_allocator.py`), imported if present.

**Coordinators** are `market` (central) and `decentralized`. Task kinds and their fields are listed
in the `coordinator.py` docstring. In summary:
* `scout_tree` is one task per tree side. Its target is a lane point at 0.6·height.
* `harvest_tree_side` groups confirmed fruit by (tree, side, height band), with
  `fruit_ids` = **belief ids**, `meta.band` and `meta.approach`. `harvest_fruit` is used with `harvest_granularity: fruit`.
* `unload` and `recharge` are robot-specific and pre-empt the queue.
* `transport` sends carts to harvesters whose payload is ≥ 60%.

The cost function works as follows:
* Travel time is lane-aware for ground robots (around the row ends) and straight 3-D for drones.
* Height preference: drones pay for fruit below `height_split` (2 m); ground arms pay for fruit above it
  and cannot take fruit above `max_pick_z`.
* Harvesters that scout pay a penalty. Previously failed robots are excluded.
* Low battery makes a robot infeasible for everything except recharge.

Replanning: free queue slots are filled on every update, and every `replan_period` the non-head tasks
are reshuffled. Head tasks time out after `task_timeout`, and failed fruit are retried by another robot
up to `max_attempts`. `market` only tasks robots within comm range of the base station (`comm.base_pos`, default the bin
centroid). `decentralized` uses the auction over the robot graph; duplicate claims are counted and
resolved when the robots reconnect.

## 4. Data
A run directory is `runs/<YYYYmmdd-HHMMSS>_<name>_s<seed>/` and contains:
* `config.yaml` (resolved)
* `meta.json` (version, seed, host, robots, warnings, wall/sim time)
* `events.jsonl` (src brain|world|coord|sim, streamed)
* `timeseries.npz` (`robots` (T,R,17), `fleet` (T,9) + field names), plus `timeseries_robots.csv` and `timeseries_fleet.csv`
* `metrics.json`
* `dataset/<rid>.npz` (optional)
* `llm_traces.jsonl` (new `brain.trace` entries)

Load runs with `agsim.data.load_run(path)` → `RunData` (`.robot_series`, `.fleet_series`, `.events_of`)
and `list_runs(root)`.

**Imitation dataset format** (`agsim/data/dataset.py`; control-learning had no spec, so this is it):
`obs` (T, 63) float32 and `act` (T, 22) float32, with column names in `OBS_FIELDS` and `ACT_FIELDS`.
* Observation columns: pose_est, twist_est, battery and payload, ee_pos, held, tool one-hot, 6 joints,
  head-task one-hot + target offset, and the 8 nearest confirmed belief fruit relative to the end effector, with a mask.
* Action columns: twist, ee_target + valid, tool one-hot, pull_dir, pull_force, twist_torque, target_valid, stop.
* Also stored: `t`, `task_kind`, optional `images` (T,64,64,3) uint8, `instruction`, `robot_kind`, `brain`.
* Codec: `obs_features(obs)`, `command_to_action(cmd)` and `action_to_command(a)` (a round-trip test exists).
* Rates: the recorder samples at `dataset_hz` (0 = every brain tick) and records images with `record_images`.

## 5. Experiments
* `agsim-run --cfg X --duration 300 [--seed --name --out --run-dir --no-record --dataset --profile
  --progress 10 --quiet --json m.json] key=value ...` prints live progress and a final metrics plus per-robot table.
* `agsim-sweep --cfg X --grid k=v1,v2 [--grid ...] --seeds 3 --workers 4 --duration 300 [--dataset]` runs
  each job with spawn multiprocessing. Without `--grid` it uses the config's `sweep:` section. The output
  directory `runs/sweep_<stamp>_<name>/` contains `c<k>_s<seed>/` runs, `summary.json` and `summary.csv`,
  and the report.
* `python -m agsim.experiments.report <dir>` writes `report.md` (mean ± std (n) table), `report.csv` and
  `plots/<metric>.png` plus `plots/overview.png`.
* Scenarios:
  * `small_test`: 2 rows × 4 trees, scout + picker drone + small_4w arm.
  * `drones_only`
  * `ground_only`: harvesters self-scout, plus a transport cart.
  * `llm_fleet`: llm brains with the mock backend and the llm allocator.
  * `vla_demo`: vla brain, with dataset and images recorded.
  * `fruiting_wall_vs_vtrellis`: sweep over `environment.architecture` × 3 seeds.

## 6. Verification evidence
`pytest -q tests/unit/runtime/` gives **167 passed in ~16–25 s**; every file takes under 10 s.
* **Hungarian vs brute force**: 40 random instances (1–4 robots × 1–5 tasks, with or without infeasible
  pairs) plus 10 multi-slot instances. Cardinality and cost match the enumerated lexicographic optimum
  within 1e-9.
* **Greedy**: cost ≥ optimum, and utility ≥ ½ the optimal utility (the classical bound), on 40 instances. Over 200
  instances (4×6), greedy/opt has mean 1.131 and max 2.59.
* **Auction**: converged, 0 conflicts and full assignment on 15 random instances with full comm. It also
  converges conflict-free on a 5-robot multi-hop chain with 30% link drops. In a disconnected 2-robot case it
  shows the expected duplicate claim, which is resolved when `resolve_conflicts` is on. Over 200
  instances auction/opt has mean 1.131 and max 2.59, and every case is ≥ 1.
* **Belief RMSE**: with 400 fruit, σ = 1 cm and 10 observations each, RMSE is **5.51 mm against a theoretical
  σ√(3/n) = 5.48 mm**, inside the 99% χ² interval. The reported trace(P) equals 3σ²/n.
* **Belief association**: 300 fruit 25 cm apart, at p_det 0.7, give 0 duplicates, 0 false positives and recall > 0.97. Two
  fruit 6 cm apart in the same frame stay two tracks, under both Hungarian and NN association. With 3 clutter FPs per frame,
  precision is 1.0, recall 1.0 and all clutter tracks are rejected. The miss model rejects a phantom
  that stays in view but leaves out-of-view tracks alone.
* **Comm**: the drop rate passes a binomial test (p > 1e-3, n = 5000), and latency, range and components are exact.
* **Scheduler**: 5 rate/dt combinations give ⌊T·f⌋±1 fires, and the gaps lie within [1/f−dt, 1/f+dt].
* **Determinism**: same seed gives identical metrics, poses, fruit states and belief; another seed gives
  different results; `reset()` reproduces the run. This holds both on fakes and on the **real** small_test stack.
* **Fruit conservation**: every step for 120 s, every fruit is in a valid state, the total stays N, and the
  absorbing final states are monotone. Harvested + dropped + on_tree + held = N.
* **Recorder round trip**: metrics.json equals `sim.metrics()`, the npz timeseries is bit-identical to the
  recorded rows, the CSV matches the npz, the count of fruit_picked events equals the metric, and the dataset
  shapes, rates and images are correct.
* **Sweep**: 2 allocators × 2 seeds on 2 workers. Re-running a sweep run from its saved config reproduces it exactly.
* **Integration (real modules)**: `small_test.yaml` runs 15 s with conservation, belief and task checks and
  the EKF in use, and is deterministic over 6 s. The test skips with a reason when a team's plugin is missing.

**Real-detector calibration**: on small_test the fruit_detector errors have std (3.0, 2.5, 1.0) cm, while
the reported σ is about (2.9, 1.1, 0.8) cm. Mahalanobis² has mean 10.6 against an expected 3, and 25% of
detections fall outside the 99% gate. The nearest-fruit spacing is 8.4 cm. Replaying the recorded detections
offline over 45 s, the old defaults (min_obs 2) gave P 0.58 / R 0.68 with 90 duplicates.
`cov_scale 2, min_sigma 0.02, min_obs 3` gives **P 0.82 / R 0.63 with 20 duplicates** and a track RMSE of 2.9 cm.
On the default scenario (10 s) the same settings give P 0.97.

**Performance**:
* Belief ingest takes about 1.1 ms per DetectionsMsg (≈16 detections), down from 3.7 ms after batching.
* Loop overhead, brains and coordination add up to about 0.5 ms/step on orchard_default.
* The default scenario currently runs at about **0.8× real time**, with 11.7 ms/step in sensors
  (detector visibility and LiDAR ray casting) and 1.5 ms/step in physics. That is the sensors and perf
  budget, not the loop.
* small_test runs at 6.6× real time.

## 6b. Performance (agent_core, 2026-12-06)

Headless, ARM64 WSL2, 1 thread, `sim.dt` 0.01. Measured with
`agsim.perf.Profiler` (`sim.profile=true`) and cProfile over 10-60 s of sim time.

| scenario | before | after | notes |
|---|---|---|---|
| orchard_default (8 robots) | 1.03x RT (0.8x reported earlier) | 1.22x RT | side pick detectors + drone wrist detector added for harvest (+11 detectors) |
| small_test (3 robots) | 6.2-6.6x RT | 6.3x RT | |

Per-section cost on orchard_default after changes (ms per 10 ms step): sensors 6.1, physics 1.55, brains 0.24,
coordination 0.13. Sensor breakdown per 30 s sim: fruit detectors 8.8 s (2.9 ms/call, ~100 calls/s, about
2/3 visibility raycasts), belief ingest 3.6 s (1.2 ms/msg), Lidar2D 2.9 s (2.4 ms/scan), Lidar3D 1.2 s, IMU 0.8 s.

Levers applied (physics semantics unchanged, oracle tests green):
- collision gate: no narrow phase when the base did not move; bounding-circle broad phase vs other robots (physics 2.6 -> 1.4 s / 10 s).
- belief: batched (vectorised) KF updates for associated pairs; duplicate merge moved to a 1 Hz KD-tree pass in maintain().
- detector: detections built in one vectorised batch (`_make_batch`); visibility raycasts cached while the camera is still
  (1 cm / 0.5 deg, <= 3 frames: scan dwell / pick hold).
- `compute.raycaster` now reaches the sensors (`build_sensors_for(..., raycaster=)`). Only the numba backend exists in practice
  (`native` is not built and falls back; `numpy` is slower).

10x RT on orchard_default is NOT reached. What remains is per-step Python overhead spread across ~20 detectors,
4 lidars, 8 robot steps at 100 Hz. Next levers (structural): detector/lidar rates tied to the active skill
(e.g. side pick cameras 1 Hz in transit), numba kernels for `visibility.compute` + detector batch, belief neighbour search
via a per-message KD-tree, sub-stepping idle robots at lower physics rates.

## 7. Known limitations and open issues
* The belief does not model comm limits: one shared map, as if detections were broadcast instantly.
  Peers and allocation do respect comm.
* Auction assignments are applied instantly; only the *reported* consensus time accounts for latency.
* Fruit sway is not in the filter (q_pos = 0), so duplicates slowly grow as wind moves the fruit.
  Raising `q_pos` is a candidate fix.
* Robot–robot collisions are a footprint-sphere overlap check (bookkeeping only; no physics).
* `cycle_time_s` at fleet level uses all harvest-capable robots × t.

## 8. Contract requests / cross-team notes
* **sensors**: `fruit_detector.position_cov` is about 3× optimistic, mostly in the lateral axis (numbers above).
  Please calibrate it. The belief compensates through `cov_scale`/`min_sigma` in the meantime.
* **sensors/perf**: on orchard_default, sensors cost 11.7 ms/step (detector `fruit_visibility` plus LiDAR
  raycasts), so the run is at 0.8× real time against a target of 10×.
* **control-classical**: on small_test, 180 s gives 0 fruit harvested. `scan_tree` dwells about 40 s
  per tree side, and `pick_visible` never succeeds. The coordinator side works: tasks are
  assigned, completed, failed and retried.
* **ros**: `robot_dicts` reads `est.pose`, but the sensors Estimator exposes `pose_est`, so the bridge
  currently publishes the true pose as the estimate. The sim honours `bus.estopped(rid)` and exposes `sim.task_queues`.
* **robots**: expose the last `PickOutcome` as `robot.state.last_pick`; the sim already forwards it to `obs.sensors['tool']`.
* **control-learning**: the dataset format above is now defined. Please reuse
  `agsim.data.dataset` rather than a parallel format.
