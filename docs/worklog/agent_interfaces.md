# agent_interfaces (Agent C: ros + gui) work log
## Current state            (rewrite in place)
- ROS: COMPLETE (see docs/worklog/ros.md, docs/teams/ros.md). 74 ROS tests pass; colcon build OK, colcon test 14/0.
- GUI (2026-12-06T03:33:39-05:00) in progress:
  - NEW agsim/gui/simproc.py: ProcessRunner (real Simulation in a spawned child process; snapshots via pipe at 30 Hz; ProxyBus.latest
    forwards watched sensor topics; call(name,*args) for set_brain/set_allocator/reset). GUI keeps an unstepped shadow Simulation for
    static geometry/robot objects. app.make_runner(mode auto|process|thread|inline); `agsim-gui --sim-mode`. Fixed GIL starvation:
    orchard_default low 18.6 -> 41 FPS with sim running (8 llvmpipe threads, load ~1.5).
  - SimRunner.call/prewarm/bus added; dashboard uses runner.call; app.bus used for sensors.
  - Renderer perf: ground albedo baked to texture (ground.glsl BAKE/BAKED), far-band flat impostors (foliage IMPOSTOR_FLAT, Quality.flat_band),
    canopy cluster LOD beyond lod_dist[1] (scene.foliage_clusters; mid-range clusters looked like balls -> far only), pow() removed from
    tonemap/fog, cached dashboard texture composited in post pass (App._ui_cached, ui_period 0.1 s, bg draw list = labels drawn live),
    presets low scale 0.45 / medium 0.6.
  - Benchmarks MUST use LP_NUM_THREADS<=4 (shared machine rule). Machine load from other agents is 5-7 now -> FPS unreliable; re-bench later.
- Next: dashboard feature check (allocator switch, brain list, trace, sensors view, quality, screenshot), tests/unit/gui, screenshots, docs/teams/gui.md.
## Next steps               (ordered; rewrite in place)
1. GUI features verify + tests/unit/gui (gui marker): shader compile, headless pixel stats, instance counts, ProcessRunner.
2. Screenshots docs/screenshots (hero, closeup arm+drone, dashboard, map, sensor view) — iterate on looks (sky/golden hour).
3. Bench at low load, docs/teams/gui.md, gui.md worklog.
## Decisions & rationale    (append)
## Contract requests / cross-team notes   (append)
## Journal                  (append, newest last)
- 2026-12-06T03:02:35-05:00 — started; reading logs.
- 2026-12-06T03:11:51-05:00 — ROS milestone: pose_est fix, real-sim live + distributed tests, bus overhead bench; 74 ROS tests pass.
- 2026-12-06T03:33:39-05:00 — GUI: process runner, ground bake, UI cache, LOD; benches noisy (load 7).
