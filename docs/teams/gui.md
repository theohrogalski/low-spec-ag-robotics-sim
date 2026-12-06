# GUI: `agsim-gui` (ModernGL renderer + Dear ImGui dashboard)

The renderer and dashboard are built for low-spec PCs without a GPU. The reference machine is
ARM64 WSL2 with no GPU, OpenGL 4.5 through **llvmpipe** (software rasterizer) and WSLg for display.

## Run

```bash
source .venv/bin/activate
agsim-gui --cfg configs/scenarios/orchard_default.yaml          # real Simulation (child process)
agsim-gui --cfg configs/scenarios/small_test.yaml --quality low --speed 4
agsim-gui --cfg configs/scenarios/orchard_default.yaml fleet.0.count=3 seed=7   # dotted overrides
agsim-gui --demo                                                 # built-in DemoScene (no sim needed)
python scripts/run_gui.py --cfg ...                              # same as agsim-gui
agsim-gui --cfg ... --screenshot out.png --frames 10 --warmup 30 --quality high   # headless PNG
python scripts/gui_screenshots.py [--only hero] [--presets]     # regenerate docs/screenshots/
LP_NUM_THREADS=4 python scripts/bench_gui.py --cfg configs/scenarios/orchard_default.yaml --json bench.jsonl
```

If `--cfg` is given, the GUI runs the **real** `agsim.core.sim.Simulation`. If the scenario fails
to build, it prints the error and falls back to the DemoScene. `--sim-mode` chooses where the sim
steps:

* `process` (default with `--cfg`): `agsim/gui/simproc.py::ProcessRunner`. The sim runs in a spawned child process and streams `snapshot()` through a pipe at 30 Hz. The GUI process keeps an unstepped *shadow* Simulation with the same config, for static geometry and robot specs/meshes/sensor mounts (those objects cannot be pickled). Sensor messages are forwarded only for topics the GUI asks for (`ProxyBus.latest`). Hot swaps go through `runner.call("set_brain", rid, type)`, `call("set_allocator", name)` and `reset(seed)`.
* `thread`: a background thread in the GUI process. It shares the GIL with rendering, and on orchard_default the frame rate halves (41 → 19 FPS at low).
* `inline` (DemoScene, tests, screenshots): the sim is stepped inside the frame within an 8 ms budget.

Keys: Space play/pause · 1–4 camera orbit/follow/map/FPV · Tab next robot · F follow ·
H hide UI · P screenshot · Q cycle quality · R reset · Home frame all · Esc quit. Mouse: left
drag orbits, right/middle drag pans, wheel zooms, click a robot to select it.

## Dashboard (agsim/gui/dashboard.py, theme.py)

* **Top bar**: play/pause, step 0.1 s, reset, speed ×0.25 to ×64 (achieved speed shown), sim clock, camera modes (orbit / follow / map / FPV), quality preset combo, screenshot, frame recording, hide UI, FPS.
* **Fleet panel**: harvest progress, then one card per robot with kind icon, battery bar, payload bar and status/task text (collision warning). Each card has a **brain hot-swap dropdown** that lists the registry (`available("brain")`: bt, diffusion, fsm, hybrid, llm, mpc, rl, vla) and calls `sim.set_brain`.
* **Inspector tabs**:
  * Metrics: KPI tiles plus ImPlot live charts of harvested fruit, pick success, drops/damage and energy, and an "all metrics" table.
  * Events: a filterable event log.
  * Agent: the LLM/agent trace viewer (`snapshot["brain_traces"]`, prompts, tool calls, replies).
  * Sensors: the selected robot's RGB camera with detection boxes (green = true fruit, red = false positive), a colourised depth image and a topic table. Cameras render pixels only while this tab shows them (`simrunner.set_camera_view`, 320x240), because `render_images` is off by default for speed.
  * Profiler: frame-time plot, per-stage ms, renderer counters, sim step ms.
  * Scene: overlay toggles, **allocator switch** (greedy / hungarian / auction / llm → `sim.set_allocator`), seed + reset, sun azimuth/elevation.
* 3D labels above robots (battery tick), belief markers, task lines, planned paths, sensor frustums and LiDAR points for the selected robot.

## Renderer (agsim/gui/renderer.py, shaders/*.glsl)

Forward renderer. Every primitive type is a single instanced draw.

* **CPU culling and LOD**. Chunked frustum culling and distance bands: near foliage is a low-poly icosphere, mid foliage is a sphere impostor with exact `gl_FragDepth`, and far foliage is a **canopy cluster impostor** (`scene.foliage_clusters`, k-means of about 6 leaf spheres) with flat depth so llvmpipe's early-z keeps working. Twigs are culled by distance.
* **Internal render scale** (0.42 / 0.6 / 1.0), bilinear upscale plus vignette (and FXAA on high) in one post pass.
* **Ground**: the static albedo (grass, herbicide strips, mown lanes with wheel tracks) is **baked once** into a mipmapped texture (`ground.glsl` BAKE). Per pixel there is one fetch plus fine detail noise, instead of looping over 48 lane/row segments.
* **Dashboard cache**. ImGui's big blended panels cost about 5 ms/frame of llvmpipe fill. They are rasterized into a premultiplied texture only when they change: every 0.1 s, on input over the UI, or on resize. The cached texture is composited inside the post pass. 3D-anchored labels (background draw list) are still drawn live every frame.
* Materials do tonemapping (ACES fit) and fog themselves, with no extra HDR pass and no `pow()` in the per-pixel tonemap or fog. Noise comes from a baked tileable texture. Lighting is a golden-hour sun with long shadows: blob shadows on low/medium and a 1024² PCF shadow map on high. Fruit are 2-triangle sphere impostors coloured by ripeness and state (held fruit glow, bruised or dropped fruit darken).

## Performance (1280x720, orchard_default: 96 trees, 3741 leaf spheres, 9679 fruit, 8 robots; sim running)

`LP_NUM_THREADS=4 python scripts/bench_gui.py --cfg configs/scenarios/orchard_default.yaml`
(llvmpipe capped at 4 raster threads because the machine is shared, roughly a 4-core low-spec PC.
llvmpipe's default uses every core and is faster.) The camera orbits slowly, the dashboard is on and the
sim runs at 1× in its own process.

Measured 2026-12-06 on ARM64 WSL2, llvmpipe (LLVM 20.1.2, 128-bit), no GPU. Load average was about 2 to 3 from other agents:

| preset | before (baseline, 8 threads, sim in GUI thread) | after (4 threads, sim in child process) | p5 FPS | ms/frame (render submit) | triangles | target |
|---|---|---|---|---|---|---|
| low    | 18.6 | **51.5** | 44.2 | 19.4 (13.0) | 33.5 k | ≥ 50 ✔ |
| medium | 15.0 | **30.9** to 31.8 | 28.0 | 32.3 (25.0) | 40.6 k | ≥ 30 ✔ |
| high   | 6.7  | **9.5**  | 9.2  | 105 (93) | 436 k | best looks (no target) |

The "after" numbers use half the raster threads of the "before" numbers. These changes mattered most:

1. **ProcessRunner**: the Python sim was starving the render loop of the GIL. Moving it to a child process took low from 18.6 to 41 FPS.
2. Ground bake.
3. Flat far impostors (early-z).
4. Dashboard texture cache (−5 ms).
5. Render scale 0.42 / 0.6.

At 8 threads, expect more. Per-stage timings are printed by `bench_gui.py` (`build frame`, `ui`, `render`, `swap`), and `--json` appends machine-readable results (raw runs: `docs/teams/gui_bench.jsonl`; the high row comes from the first run, when low was still at scale 0.45).

## Tests

`timeout 900 python -m pytest -q tests/unit/gui -p no:cacheprovider` (marker `gui`; skipped without an OpenGL 3.3 context):

* `test_shaders.py`: every program and variant compiles for every preset, and compile errors are raised.
* `test_render_headless.py`: renders the **real** small_test sim headless. Checks: bluish sky, no black holes, lit ground, image has content; red fruit pixels in a close-up; instance counts; frustum culling; tris low < medium < high; render scale; cluster LOD; ground bake texture; dashboard cache redraw rate and that it is composited; map camera; the `agsim-gui --screenshot` CLI.
* `test_simproc.py`: ProcessRunner. Snapshots stream and speed applies, pause/step, brain + allocator hot swap reach the child, errors are surfaced without killing it, ProxyBus forwards watched topics, on-demand camera rendering (`camera_view`), a failed call does not freeze the sim, reset and prewarm.

## Screenshots (docs/screenshots/, 1600x900, regenerate with scripts/gui_screenshots.py)

| file | what |
|---|---|
| `hero_orchard.png` | Golden-hour overview of the whole orchard at high quality: V-trellis rows, long canopy shadows, robots at work |
| `closeup_arm_drone.png` | Close-up from the headland. A wheeled harvester's arm reaches into the canopy while picker drones work the next row. The script steps the sim until a ground picker and a picker drone are within 4.5 m, then picks a camera yaw that keeps both robots in frame and the eye clear of canopy and robots |
| `dashboard.png` | The full dashboard (medium): fleet cards with brain selectors, metrics charts, top bar |
| `map_mode.png` | Top-down map camera: rows, headland lanes, task paths, belief markers, bins and the event log |
| `sensor_view.png` | Follow camera on harvester_0 with the Sensors tab: live 320x240 RGB with detection boxes, colourised depth and a topic table |
| `preset_{low,medium,high}.png` | The same view at each quality preset |

Each file is under 2 MB (the script asserts this).
