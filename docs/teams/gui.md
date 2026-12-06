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
* **Internal render scale** (0.45 / 0.6 / 1.0), bilinear upscale plus vignette (and FXAA on high) in one post pass.
* **Ground**: the static albedo (grass, herbicide strips, mown lanes with wheel tracks) is **baked once** into a mipmapped texture (`ground.glsl` BAKE). Per pixel there is one fetch plus fine detail noise, instead of looping over 48 lane/row segments.
* **Dashboard cache**. ImGui's big blended panels cost about 5 ms/frame of llvmpipe fill. They are rasterized into a premultiplied texture only when they change: every 0.1 s, on input over the UI, or on resize. The cached texture is composited inside the post pass. 3D-anchored labels (background draw list) are still drawn live every frame.
* Materials do tonemapping (ACES fit) and fog themselves, with no extra HDR pass and no `pow()` in the per-pixel tonemap or fog. Noise comes from a baked tileable texture. Lighting is a golden-hour sun with long shadows: blob shadows on low/medium and a 1024² PCF shadow map on high. Fruit are 2-triangle sphere impostors coloured by ripeness and state (held fruit glow, bruised or dropped fruit darken).

## Performance (1280x720, orchard_default: 96 trees, 3741 leaf spheres, 9679 fruit, 8 robots; sim running)

`LP_NUM_THREADS=4 python scripts/bench_gui.py --cfg configs/scenarios/orchard_default.yaml`
(llvmpipe capped at 4 raster threads because the machine is shared, roughly a 4-core low-spec PC.
llvmpipe's default uses every core and is faster.) The camera orbits slowly, the dashboard is on and the
sim runs at 1× in its own process.

FPS_TABLE_PLACEHOLDER

## Tests

`timeout 900 python -m pytest -q tests/unit/gui -p no:cacheprovider` (marker `gui`; skipped without an OpenGL 3.3 context):

* `test_shaders.py`: every program and variant compiles for every preset, and compile errors are raised.
* `test_render_headless.py`: renders the **real** small_test sim headless. Checks: bluish sky, no black holes, lit ground, image has content; red fruit pixels in a close-up; instance counts; frustum culling; tris low < medium < high; render scale; cluster LOD; ground bake texture; dashboard cache redraw rate and that it is composited; map camera; the `agsim-gui --screenshot` CLI.
* `test_simproc.py`: ProcessRunner. Snapshots stream and speed applies, pause/step, brain + allocator hot swap reach the child, errors are surfaced without killing it, ProxyBus forwards watched topics, reset and prewarm.

## Screenshots (docs/screenshots/, 1600x900, regenerate with scripts/gui_screenshots.py)

SHOTS_PLACEHOLDER
