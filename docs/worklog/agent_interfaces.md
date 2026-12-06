# agent_interfaces (Agent C: ros + gui) work log
## Current state            (rewrite in place)
- ROS: COMPLETE (see docs/worklog/ros.md, docs/teams/ros.md). 74 ROS tests pass; colcon build OK, colcon test 14/0.
- GUI (2026-12-06T08:25-05:00): COMPLETE. Screenshots in docs/screenshots (8 files, all < 2 MB, reviewed).
  - agsim/gui/simproc.py ProcessRunner (real sim in a child process) is the default for real sims (`--sim-mode`).
  - Camera images: `render_images` is off by default, so `simrunner.set_camera_view(sim, rid, on)` turns on the selected
    robot's RGB-D camera at 320x240 at runtime (ProcessRunner/SimRunner.camera_view). The dashboard Sensors tab toggles it and
    switches it off 1 s after the tab is hidden. Verified in sensor_view.png (RGB + detection boxes + depth).
  - FPS (4 llvmpipe threads, 1280x720, UI on, sim running, load ~3): low 51.5, medium 30.9, high 9.5
    (baseline 18.6 / 15.0 / 6.7 at 8 threads). Low preset now render_scale 0.42, draw_dist 60.
  - docs/teams/gui.md complete (FPS table, screenshot list); raw bench docs/teams/gui_bench.jsonl.
  - scripts/gui_screenshots.py closeup: steps until a ground picker and a picker drone are within 4.5 m, then views from
    the headland with a yaw search (both robots in frame, eye clear of rows and robots).
## Next steps               (ordered; rewrite in place)
- Done. Regression: pytest ros+gui 96 passed (52 s); colcon build OK, colcon test 14 tests / 0 failures.
- Optional: high preset ~9.5 FPS on llvmpipe (436k tris); a coarser near foliage LOD would help.
## Decisions & rationale    (append)
- ProcessRunner: a failed runner.call (e.g. unknown brain) used to set a sticky child error that halted stepping forever
  (reset could not recover). Now only a sim.step() exception halts, a successful call clears it, and call errors are only reported.
## Contract requests / cross-team notes   (append)
- To integrator/A: core/registry.py _PROVIDERS["bus"] lists only agsim.core.bus; please add "agsim.ros.bus" so
  available('bus') shows the ROS bus.
- FYI A/B: the GUI enables camera rendering per robot at runtime via sensor attributes (render_images, enabled, cam).
  Please keep those attribute names stable on the rgbd camera sensor.
## Journal                  (append, newest last)
- 2026-12-06T03:02:35-05:00 — started; reading logs.
- 2026-12-06T03:11:51-05:00 — ROS milestone: pose_est fix, real-sim live + distributed tests, bus overhead bench; 74 ROS tests pass.
- 2026-12-06T03:33:39-05:00 — GUI: process runner, ground bake, UI cache, LOD; benches noisy (load 7).
- 2026-12-06T08:10-05:00 — camera on demand verified; closeup reworked; FPS targets met (low 51.5 / med 30.9 @4 thr); gui.md filled.
- 2026-12-06T08:25-05:00 — fixed sticky ProcessRunner error halt; camera_view test; 96 pytest + colcon 14/0 green; final screenshots. DONE.
