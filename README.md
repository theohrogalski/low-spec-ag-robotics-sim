<div align="center">

# 🍎 AgSim

**A fast, verifiable simulator for multi-robot fruit harvesting — drones and ground robots coordinating in an orchard, on ROS 2.**

![version](https://img.shields.io/badge/version-0.1.0-2e7d32)
![status](https://img.shields.io/badge/status-alpha-orange)
![python](https://img.shields.io/badge/python-3.10%2B-3776ab)
![ROS 2](https://img.shields.io/badge/ROS%202-Jazzy-22314e)
![tests](https://img.shields.io/badge/tests-1174%20passing-brightgreen)
![GPU](https://img.shields.io/badge/GPU-optional-lightgrey)

![AgSim orchard](docs/screenshots/hero_orchard.png)

</div>

AgSim simulates the general robotic harvesting problem: fruit hidden by leaves and branches,
fruit in clusters, fruit swinging on springy branches, stems that only snap when pulled the
right way, and bruising. It is built to run on a **low-spec, CPU-only PC**; GPU code is
optional and fenced off in `agsim/gpu/`.

- **6 robots from URDF** — scout drone, picker drone with arm, tracked tank with arm,
  small and large four-wheelers with arms, transport cart.
- **Swappable brains per robot** — state machine, behaviour tree, MPPI, PPO (RL),
  diffusion policy, VLA, and an **agentic LLM brain that runs on Claude or open models**
  (Ollama, vLLM, llama.cpp, Hugging Face).
- **Realistic sensors** — IMU, RTK GNSS, odometry, 2D/3D LiDAR, RGB-D, fruit detector,
  15-state EKF, each checked statistically against its datasheet.
- **Everything is a plugin** selected from YAML, so architectures can be compared
  with one command, and every run is recorded for analysis or imitation learning.

> **Status: alpha (v0.1.0).** Ground robots harvest; picker drones do not yet complete picks,
> and the full 8-robot orchard runs at ~1.2× real time (small scenes ~6×).
> See [Known limitations](#known-limitations).

---

## Contents

1. [Requirements](#requirements)
2. [Installation](#installation)
3. [Quick start](#quick-start)
4. [Usage](#usage)
5. [Using real AI models](#using-real-ai-models)
6. [ROS 2](#ros-2)
7. [Testing](#testing)
8. [Project layout](#project-layout)
9. [Documentation](#documentation)
10. [Known limitations](#known-limitations)

---

## Requirements

| | Minimum | Notes |
|---|---|---|
| OS | Linux (Ubuntu 24.04 tested, incl. WSL2) | macOS/Windows untested |
| Python | 3.10 or newer | 3.12 tested |
| CPU | any x86-64 or ARM64 | no GPU needed |
| C++ compiler | optional (`g++` or `clang++`) | enables the fastest ray caster |
| OpenGL | 3.3+ (software rendering is fine) | GUI only |
| ROS 2 | Jazzy | optional; only for the ROS bridge |

## Installation

**1. Clone the repository**

```bash
git clone git@github.com:theohrogalski/low-spec-ag-robotics-sim.git ag_sim
cd ag_sim
```

**2. Create and activate a virtual environment**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

**3. Install AgSim with the extras you need**

```bash
pip install -e ".[fast,gui]"        # recommended: fast simulation + GUI
```

| Extra | Adds | Install when you want… |
|---|---|---|
| `fast` | numba | **speed — strongly recommended** (≈5× faster than without) |
| `gui` | moderngl, glfw, imgui-bundle, pillow | the 3D GUI |
| `ml` | torch | RL, diffusion and VLA brains, training scripts |
| `llm` | anthropic | the agentic brain on Claude |
| `llm-local` | transformers, torch | open LLMs running in-process |
| `vla-local` | lerobot, websockets, msgpack… | open-source VLAs (SmolVLA, π0, OpenVLA) |
| `docs` | python-pptx, matplotlib | rebuilding plots and the slide deck |

Everything at once: `pip install -e ".[fast,gui,ml,llm]"`.

> Without `fast`, AgSim still runs but falls back to the slow reference ray caster and prints
> a `RuntimeWarning` saying so.

**4. Check the install**

```bash
agsim-run --cfg configs/scenarios/small_test.yaml --duration 10 --no-record
```

You should see a metrics table ending in a line like `wall 3.0 s, real-time factor 6.7x`.

## Quick start

All commands assume the virtual environment is active (`source .venv/bin/activate`).

**Run a simulation headless** — prints live progress, then per-robot metrics:

```bash
agsim-run --cfg configs/scenarios/small_test.yaml --duration 60
```

**Watch it in the GUI:**

```bash
agsim-gui --cfg configs/scenarios/small_test.yaml --quality low
```

| Key | Action |
|---|---|
| `Space` | play / pause |
| `1` `2` `3` `4` | camera: orbit · follow · map · first-person |
| `Tab` | select next robot |
| `F` | follow selected robot |

Each robot's card on the dashboard has a dropdown to swap its brain while it runs.
For the full orchard use `configs/scenarios/orchard_default.yaml --quality medium`.

**Swap the brain** — append `key=value` overrides to any command:

```bash
agsim-run --cfg configs/scenarios/small_test.yaml --duration 120 brains.harvester.type=rl
```

**Compare brains across seeds:**

```bash
agsim-sweep --cfg configs/scenarios/small_test.yaml --duration 120 \
    --grid brains.harvester.type=fsm,rl,llm --seeds 3
```

## Usage

### Scenarios

| File | What it runs |
|---|---|
| `small_test.yaml` | 3 robots, a few trees — fast, good for trying things |
| `orchard_default.yaml` | 6 rows × 16 trees, 8-robot mixed fleet |
| `drones_only.yaml` / `ground_only.yaml` | single-type fleets |
| `mixed_brains.yaml` | different brains on different robots |
| `llm_fleet.yaml` | every robot on the agentic LLM brain + LLM task allocator |
| `vla_demo.yaml` | vision-language-action brain |
| `fruiting_wall_vs_vtrellis.yaml` | canopy-architecture comparison |

All live in `configs/scenarios/`. A scenario can `extends:` another and override only what changes.

### Common overrides

| Override | Values |
|---|---|
| `brains.harvester.type` | `fsm` `bt` `mpc` `hybrid` `rl` `diffusion` `vla` `llm` |
| `coordination.allocator` | `greedy` `hungarian` `auction` `llm` |
| `environment.architecture` | `standard` `v_trellis` `fruiting_wall` `mixed` |
| `environment.crop` | `apple` `peach` `pear` `citrus` |
| `environment.foliage_density` | `0`–`1` (more = more fruit hidden) |
| `fleet.0.count` | number of robots in fleet entry 0 |
| `compute.raycaster` | `numba` `native` (C++) `numpy` `torch` |
| `compute.gpu` | `true` to enable the GPU section (needs CUDA torch) |
| `seed` | any integer — same seed, same run |

### Output

Each `agsim-run` writes `runs/<name>_<timestamp>/` containing the resolved config, an event log
(`events.jsonl`), time series and final metrics. Add `--dataset` to also write
observation/action pairs for imitation learning. Use `--no-record` to write nothing.

## Using real AI models

By default the `llm` brain uses an **offline mock policy**, so nothing is sent anywhere.
If a configured backend is unreachable, AgSim logs why and falls back to the mock.

**Claude** (needs `pip install -e ".[llm]"`):

```bash
ant auth login                    # or: export ANTHROPIC_API_KEY=...
agsim-run --cfg configs/scenarios/small_test.yaml \
    brains.harvester.type=llm brains.harvester.backend=anthropic
```

**Open models via Ollama:**

```bash
ollama pull qwen2.5:7b-instruct
agsim-run --cfg configs/scenarios/small_test.yaml \
    brains.harvester.type=llm brains.harvester.backend=ollama \
    brains.harvester.model=qwen2.5:7b-instruct
```

Other backends: `openai_compat` (vLLM, llama.cpp server, LM Studio) and `hf_local`.
See [docs/teams/control_agentic.md](docs/teams/control_agentic.md) for every option and
cost estimates. ⚠️ Real model calls cost money and run at seconds per decision.

## ROS 2

The in-process bus is the default. To publish everything as real ROS 2 topics
(41 topics, 3 services, a C++ safety monitor, rviz2 and rosbag2 support):

```bash
source /opt/ros/jazzy/setup.bash
cd ros2_ws
colcon build --symlink-install
source install/setup.bash
ros2 launch agsim_ros sim.launch.py
```

Run a robot's brain as its own ROS node:

```bash
ros2 launch agsim_ros distributed.launch.py brains:=harvester_0 brain_type:=fsm
```

Details: [docs/teams/ros.md](docs/teams/ros.md).

## Testing

```bash
python -m pytest -q tests                 # everything, ~3 min
python -m pytest -q tests/verification    # independent black-box / oracle tests, ~1 min
```

Expected: all tests pass, plus a few **xfailed** tests. Each xfail is a known, documented
discrepancy found by the independent audit (see `docs/worklog/auditor.md`), not a broken install.

AgSim is *verified*, not only tested: fast code is compared ray-for-ray against slow reference
implementations, physics against closed-form solutions, sensors against datasheet statistics,
and the task allocator against a brute-force optimum.

## Project layout

```
agsim/
  core/          simulation loop, plugin registry, config, bus, RNG
  world/         orchard generator, fruit & branch physics, pick physics, visibility
  robots/        URDF parser, dynamics, arms + IK  (URDFs in robots/urdf/)
  sensors/       sensor models, fruit detector, EKF, ray casters
  control/       skills, classical brains, learning/, llm/ (agentic)
  coordination/  shared fruit map, allocators, communication model
  data/          run recorder, datasets          experiments/  CLIs, sweeps, reports
  gui/           ModernGL + ImGui dashboard     ros/          ROS 2 bridge
  gpu/           optional GPU code (off by default)
  native/        C++ ray caster (built automatically on first use)
configs/scenarios/   scenario YAMLs
models/              trained policies (PPO, diffusion, TinyVLA)
ros2_ws/             ROS 2 packages (interfaces, bridge, C++ safety monitor)
scripts/             benchmarks, training, brain comparison
tests/               unit tests and verification/ (black-box, oracle)
presentation/        AgSim.pptx system overview and its generator
```

## Documentation

| Document | Contents |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | contracts, step order, plugin categories, performance budgets |
| [presentation/AgSim.pptx](presentation/AgSim.pptx) | 20-slide system overview |
| [docs/teams/](docs/teams/) | per-component design, verification evidence and benchmarks |
| [docs/results/brains_comparison.md](docs/results/brains_comparison.md) | brain comparison (5 seeds × 300 s) |
| [docs/worklog/STATUS.md](docs/worklog/STATUS.md) | project status and open issues |

## Known limitations

- Picker drones map fruit but do not yet complete picks.
- The full orchard runs at ~1.2× real time on a laptop CPU (target 10×); small scenes ~6×.
- The onboard position estimator reports less uncertainty than its true error (audit finding AUDIT-3).
- `sim.reset(seed)` after a run does not exactly reproduce a fresh run (AUDIT-1).
- No real LLM or open VLA has been exercised end-to-end yet; protocols are verified against fakes.

## Version

`0.1.0` — first alpha. The version is defined in `pyproject.toml` and `agsim/__init__.py`.
