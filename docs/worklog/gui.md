# gui work log
## Current state            (rewrite in place)
- (Continued by consolidated agent C; detailed log docs/worklog/agent_interfaces.md.) As of 2026-12-06T08:25-05:00 (COMPLETE):
- Done: app.py (agsim-gui, --cfg real Simulation with demo fallback, --sim-mode, --screenshot), simrunner.py (thread/inline + call/prewarm/camera_view),
  simproc.py (ProcessRunner: real sim in a child process -> no GIL contention), dashboard.py (fleet cards + brain hot-swap from registry,
  allocator combo, play/pause/step/reset/speed, ImPlot charts, events, agent trace, sensors tab with on-demand camera rendering + detections,
  profiler, quality presets, screenshot/record), theme.py, imgui_backend.py (draw-list filter, stale texture fix).
- Perf: ground albedo bake, far-band flat impostors, canopy cluster LOD (far), pow-free tonemap/fog, cached dashboard composited in post.
- Tests: tests/unit/gui (21 tests, ~5 s): shaders, headless pixel stats on the real sim, instance counts/culling/LOD, UI cache, map mode, CLI screenshot, ProcessRunner.
- Tests: +1 camera_view test (22 total).
- FPS (LP_NUM_THREADS=4, 1280x720, UI on, sim running): low 51.5, medium 30.9, high 9.5 (targets met). See docs/teams/gui.md.
- Screenshots: scripts/gui_screenshots.py --presets -> docs/screenshots/ (hero_orchard, closeup_arm_drone, dashboard, map_mode,
  sensor_view, preset_*), each < 2 MB.
## Next steps               (ordered; rewrite in place)
1. COMPLETE (2026-12-06T08:25): 22 gui tests + 74 ros pass. Ideas: high preset is ~9.5 FPS on llvmpipe (436k tris; a coarser near foliage LOD would help);
   closeup camera search is heuristic and scenario-dependent.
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
- 2026-12-06T03:44:12-05:00 — (agent C) app/dashboard on real sim via ProcessRunner; perf work; gui tests 21 pass.
