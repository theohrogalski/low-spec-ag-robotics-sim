# gui work log
## Current state            (rewrite in place)
- Done (agsim/gui/): glmath.py (matrices, frustum culling), meshes.py (icosphere, capsule, box, cylinder),
  quality.py (low/medium/high presets), shaderlib.py (single-file GLSL + common.glsl + defines),
  shaders/*.glsl (sky, ground, foliage [mesh + IMPOSTOR mode], bark, fruit impostors, robot, blob, lines,
  points, post/FXAA, imgui), scene.py (StaticScene/FrameScene, static_from_env, RobotVisualCache),
  renderer.py (Renderer: chunked culling + LOD, instancing, shadow map on high, post upscale),
  frame_builder.py (snapshot -> FrameScene incl. overlays), camera.py (orbit/follow/map/fpv smooth),
  demo.py (DemoScene: Simulation look-alike with orchard, 8 robots, sensors on LocalBus).
- Also done: imgui_backend.py (moderngl ImGui renderer + GlfwPlatform), renderer direct-to-screen mode, noise texture.
- In progress: app.py (App, SimRunner thread, headless screenshot), theme.py, dashboard.py.
- Not started: imgui moderngl backend + glfw input, theme/dashboard, app.py main, scripts/run_gui.py,
  scripts/bench_gui.py, tests/unit/gui, docs/teams/gui.md, screenshots.
- Last test run: scratch render script (scratchpad t1.py) — renders OK; medium ~6-11 FPS under load 9 (before noise texture).
## Next steps               (ordered; rewrite in place)
1. Finish perf tuning (target medium >=30, low >=50 FPS 1280x720).
2. imgui_moderngl.py (renderer + glfw platform), theme.py, dashboard.py, app.py (+ --screenshot headless).
3. Real Simulation adapter (agsim/core/sim.py now exists) via --cfg.
4. bench_gui.py, tests (gui marker), screenshots, docs/teams/gui.md.
## Decisions & rationale    (append)
- Own moderngl ImGui renderer instead of imgui_bundle python backends — those need PyOpenGL (not installed).
- Fruit = 2-tri sphere impostors; foliage mid/far = impostors with gl_FragDepth — llvmpipe vertex work is
  single-threaded (~1-2M verts/s), so triangle budget ~50k/frame.
- Tonemap+fog in material shaders (LDR target) — avoids an HDR full-screen pass.
- Noise from baked tileable texture (u_noise, unit 6) instead of hash ALU noise — cheaper per fragment.
- Render order robots, bark, foliage, fruit, ground, decals, sky(depth==1), overlays — early-z for ground/sky.
## Contract requests / cross-team notes   (append)
- (planned) snapshot robots[i]['path'] optional list of 3D points for planned path overlay.
## Journal                  (append, newest last, timestamped)
- 2026-12-05T20:54:50-05:00 — log created; renderer + demo working headless, tuning perf.
- 2026-12-05T22:01:45-05:00 — imgui backend written; real Simulation verified importable (agsim.core.sim.Simulation(cfg_path)), but build ~47 s and ~0.4 s/step under load 9 -> GUI must run sim in a background thread. Perf: llvmpipe full-screen flush ~16-20 ms under load (load avg ~9 from other teams), so FPS numbers are load-dependent.
