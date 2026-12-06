# AgSim architecture & team contracts

AgSim is a multi-robot orchard harvesting simulator: drones and ground robots
(tracked, small 4-wheel, large 4-wheel platform), all defined by URDF, coordinate
to find and pick fruit under realistic canopy difficulties (occlusion, clusters,
branch obstruction, compliant fruit, detachment physics, bruising). ROS 2 Jazzy
is the communication architecture; the core is pure Python (numpy/numba) so it
runs headless and fast on low-spec CPUs. Everything is a plugin.

**Read this file and the base classes before writing code.** Base classes are the
contract; do not change their signatures without the integrator's approval
(add optional args / new methods freely).

## Environment facts
* Machine: ARM64 (aarch64) WSL2 Ubuntu 24.04, 8 cores, 7.5 GB RAM, **no GPU**,
  OpenGL 4.5 via **llvmpipe (software)**. ROS 2 Jazzy at /opt/ros/jazzy.
* Python venv: `source /home/rogal/ag_sim/.venv/bin/activate` (system site
  packages visible so `rclpy` works). Has numpy 1.26, scipy, numba 0.68, torch
  2.x CPU, moderngl, glfw, pygame, imgui-bundle, python-pptx, anthropic, pytest.
  `pip install` into the venv if you truly need something small; record it in
  pyproject.toml optional deps.
* **numba on this CPU (Qualcomm Oryon):** LLVM aborts on some njit/prange code unless
  `NUMBA_CPU_NAME=generic`. `import agsim` sets it automatically (agsim/perf.py
  `numba_cpu_workaround`); standalone scripts that import numba BEFORE agsim must
  `export NUMBA_CPU_NAME=generic`. Run numba-heavy tests under `timeout`.
* Be a good neighbour: ~9 teams share this machine. Keep each test file < 30 s,
  torch training in tests tiny (< 20 s), use `torch.set_num_threads(2)`, never
  leave background processes running.

## Package layout & ownership

| Path | Owner team | What |
|---|---|---|
| `agsim/core/` (types, registry, config, rng, bus) | integrator | contracts — don't edit |
| `agsim/core/sim.py` | runtime | the Simulation loop |
| `agsim/world/` | world | orchard generation, fruit & branch dynamics, pick physics, visibility |
| `agsim/robots/` + `agsim/robots/urdf/` | robots | URDFs, URDF parser, base dynamics, arms + IK, factory |
| `agsim/sensors/` (except `raycast/`) | sensors | camera RGB/depth, detector model, LiDAR, IMU, GNSS, odom, battery, F/T, EKF estimator |
| `agsim/sensors/raycast/` (except `__init__.py` reference), `agsim/native/`, `agsim/gpu/raycast_torch.py` | perf | numba / C++ / torch raycasters, spatial acceleration, benchmarks |
| `agsim/control/skills.py`, `brains/{fsm,bt,mpc,hybrid}.py` | control-classical | skill library + classical brains |
| `agsim/control/brains/{rl,diffusion,vla}.py`, `agsim/control/learning/` | control-learning | torch policies, datasets, training scripts |
| `agsim/control/llm/`, `brains/llm.py`, `agsim/coordination/llm_allocator.py` | control-agentic | LLM agent brain + fleet manager, backends |
| `agsim/coordination/` (rest), `agsim/data/`, `agsim/experiments/` | runtime | belief map, coordinators, allocators, recorder, CLI, sweeps |
| `ros2_ws/`, `agsim/ros/` | ros | ROS 2 packages, msgs, RosBus, converters, launch, C++ safety node, rosbag |
| `agsim/gui/` | gui | ModernGL + imgui renderer & dashboard |
| `tests/unit/<team>/` | each team | white-box unit tests |
| `tests/verification/` | verification auditors | black-box / oracle / statistical verification |

## Plugin registry
`agsim.core.registry.register(category, name)` + `build(category, cfg)`. Categories:
environment, robot, sensor, brain, coordinator, allocator, detector, bus, recorder,
raycaster, llm_backend. Each team's package `__init__.py` must import its modules so
registration happens (registry lazily imports `agsim.world.orchard`,
`agsim.robots`, `agsim.sensors`, `agsim.control.brains`, `agsim.coordination`,
`agsim.data`, `agsim.control.llm`).

Constructor conventions:
* environment: `Env(cfg, rng_hub)`
* robot: `RobotCls(cfg, robot_id, index)`; robot type names (registry "robot"):
  `drone_scout`, `drone_picker`, `small_4w_arm`, `tank_arm`, `large_4w_platform`,
  `transport_cart` (small_4w without arm, big bin capacity — hauls bins).
* sensor: `SensorCls(cfg, name, mount_xyz, mount_rpy, rng)`
* brain: `BrainCls(cfg, robot_id=..., spec=...)`
* coordinator: `Coord(cfg)`; allocator: `Alloc(cfg)`

## Conventions
SI units, REP-103 frames (x east/forward, z up), world frame `map`, yaw about +z.
Time = sim seconds. Hot data = numpy SoA. Seeds: `RNGHub(seed).get("<name>")`.
Fruit ids are indices into `env.fruits`. Robot `index` is dense 0..n-1.

## Simulation loop (runtime team) — `agsim.core.sim.Simulation`
```python
sim = Simulation(cfg)              # builds env, robots (with sensors from robot cfg/URDF),
                                   # estimators, brains, belief, coordinator, bus, recorder
sim.reset(seed=None)
sim.step()                         # one physics step of cfg.sim.dt
sim.run(duration, callback=None)   # headless loop
sim.t, sim.env, sim.robots (list), sim.robot_by_id[id], sim.brains[id], sim.estimators[id],
sim.belief, sim.coordinator, sim.bus, sim.recorder
sim.set_brain(robot_id, brain_cfg) # hot-swap a brain at runtime (GUI uses this)
sim.set_allocator(name)            # hot-swap allocation algorithm
sim.snapshot() -> dict             # render state, schema below (cheap; no copies of big arrays)
sim.metrics() -> dict              # harvest KPIs
sim.close()
```
Per step order: `env.step(dt)` → each `robot.step(dt, env)` → `t += dt` → due sensors
`update()` → publish on bus `/<rid>/<sensor.topic_suffix>` → estimator update → detections into
belief → due brains `act(obs)` → `robot.apply_command` → drain `brain.outbox` + `env.events`
→ due coordinator `update` → recorder.

### Snapshot schema (GUI & ROS bridge consume this)
```python
{ 't': float, 'step': int, 'wall_fps': float,
  'robots': [ {'id','kind','index','pose': np.array(6) x,y,z,r,p,y (TRUE),
               'pose_est': np.array(6), 'link_tf': {link: (4,4)}, 'joint_pos': arr,
               'ee_pos': (3,), 'tool_state', 'held_fruit', 'battery', 'payload',
               'payload_capacity','status' (brain.status_text),'brain' (type name),
               'task' (str), 'collided': bool } ],
  'fruit': {'pos': (N,3), 'state': (N,), 'ripeness': (N,), 'radius': (N,), 'bruise': (N,)},  # views
  'geometry_version': int,          # GUI re-uploads env.geometry when this changes
  'belief': {'est_pos': (M,3), 'status': (M,)},
  'tasks': [ {'id','kind','assigned_to','status','target'} ],
  'events': [last ~50 events dicts],
  'metrics': sim.metrics(),
  'brain_traces': {rid: brain.trace[-20:]} }
```
Static data the GUI reads once: `sim.env.geometry`, `sim.env.trees()`, `lanes()`, `bins()`,
`robot.visuals()`.

## Skill catalog (control-classical implements; LLM tools mirror it exactly)
| name | params | robots | result |
|---|---|---|---|
| `goto` | x, y, z?, yaw?, speed? | all | reached / blocked |
| `scan_tree` | tree_id, side (+1/-1) | all with camera | n_detections, new_fruit |
| `pick_fruit` | belief_id | harvest-capable | picked / reason (blocked, unreachable, slipped, missed, knocked_off) |
| `pick_visible` | tree_id, side, max_fruits | harvest-capable | picked, failed |
| `unload` | bin_id? (nearest if omitted) | carriers & drones | unloaded n |
| `recharge` | station_id? | all | soc |
| `hover_or_wait` | seconds | all | — |
| `return_home` | — | all | — |
Skills live in `agsim.control.skills` with `SKILLS: dict[name, SkillClass]`; each has
`name, description, params_schema (strict JSON schema), kinds`.

## Verification standard (applies to every team)
"Tested" is not enough; every module needs **verification**:
1. **Unit tests** (white-box, `tests/unit/<team>/`).
2. **Oracle / Turing-style verification**: compare against an independent reference
   (closed-form physics solution, slow reference implementation, published numbers),
   or a property the output must satisfy that the implementation never "sees"
   (energy conservation, symmetry, invariance, determinism under seed, conservation of
   fruit count). For stochastic models use statistical tests (KS / chi-square /
   confidence intervals) with fixed seeds.
3. **Black-box tests** are written later by *independent* auditors from this document
   and the docstrings only — so make docstrings precise about units, frames, ranges,
   failure modes.
Each team writes `docs/teams/<team>.md`: design, models + literature sources,
parameters, verification evidence (commands + results), known limitations.

## Performance budgets (on this machine, headless)
* Default scenario (6×16 trees, ~10k fruit, 8 robots): ≥ 10× real time headless.
* GUI on llvmpipe: ≥ 30 FPS at 1280×720 "medium" preset; "low" preset ≥ 50 FPS.
* Per-step allocations: avoid; preallocate arrays; numba-jit hot loops (cache=True).
