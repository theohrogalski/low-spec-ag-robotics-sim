"""Decouples simulation stepping from the render loop.

Two modes:
  * ``threaded=True`` (default for the real Simulation): a daemon thread steps
    the sim toward ``speed`` x real time; the render thread only reads the
    latest snapshot (taken by the sim thread between steps under a lock), so a
    slow step (raycasting, torch brains, LLM backends) never blocks rendering.
    Python's GIL is shared, so ``sys.setswitchinterval`` is lowered to keep
    the render thread responsive.
  * ``threaded=False`` (DemoScene, tests): ``tick(wall_dt)`` steps inline within
    a per-frame time budget (``budget_ms``); unfinished debt is dropped and
    the achieved speed is reported.
Hot-swaps (brain, allocator, reset) are queued and applied by the stepping
thread between steps.
"""
from __future__ import annotations

import sys
import threading
import time
from collections import deque


def set_camera_view(sim, robot_id: str, on: bool, width: int = 320, height: int = 240) -> None:
    """GUI sensor view: cameras normally do not render images (``render_images: false``, the
    detector does not need pixels). While the dashboard shows a robot's sensors, enable its RGB-D
    camera(s) at ``width``x``height``; restore the original configuration when it is hidden."""
    rob = getattr(sim, "robot_by_id", {}).get(robot_id) if hasattr(sim, "robot_by_id") else None
    if rob is None:
        rob = next((r for r in getattr(sim, "robots", []) if r.id == robot_id), None)
    if rob is None:
        return
    for s in getattr(rob, "sensors", {}).values():
        if not hasattr(s, "render_images") or not hasattr(s, "cam"):
            continue
        if on and not hasattr(s, "_gui_orig"):
            s._gui_orig = (s.render_images, s.enabled, s.cam)
            from agsim.sensors.camera import CameraModel
            s.cam = CameraModel(dict(getattr(s, "cfg", {}) or {}, width=width, height=height))
            s.render_images = True
            s.enabled = True
        elif not on and hasattr(s, "_gui_orig"):
            s.render_images, s.enabled, s.cam = s._gui_orig
            del s._gui_orig


class SimRunner:
    def __init__(self, sim, threaded: bool = False, budget_ms: float = 8.0,
                 snapshot_hz: float = 30.0):
        self.sim = sim
        self.threaded = threaded
        self.budget_ms = budget_ms
        self.speed = 1.0
        self.paused = False
        self.dt = float(getattr(sim, "dt", 0.01))
        self._debt = 0.0
        self._lock = threading.Lock()
        self._cmds: deque = deque()
        self._snap = None
        self._snap_period = 1.0 / snapshot_hz
        self._last_snap_wall = 0.0
        self.achieved_speed = 0.0
        self.step_ms = 0.0               # EMA of one sim step
        self.steps_total = 0
        self.error: str | None = None
        self._single = 0
        self._stop = False
        self._thread = None
        self._take_snapshot()
        if threaded:
            sys.setswitchinterval(0.001)
            self._thread = threading.Thread(target=self._loop, name="agsim-sim", daemon=True)
            self._thread.start()

    # ------------------------------------------------------------ control
    def submit(self, fn) -> None:
        """Queue ``fn(sim)`` to run between steps (thread-safe)."""
        self._cmds.append(fn)
        if not self.threaded:
            self._drain()

    @property
    def bus(self):
        return getattr(self.sim, "bus", None)

    def call(self, name: str, *args) -> None:
        """Run ``sim.<name>(*args)`` between steps (same API as ProcessRunner)."""
        self.error = None
        self.submit(lambda s: getattr(s, name)(*args))

    def camera_view(self, robot_id: str, on: bool) -> None:
        self.submit(lambda s: set_camera_view(s, robot_id, on))

    def prewarm(self, seconds: float) -> list:
        """Blocking: advance ``seconds`` sim-s; returns snapshots every 0.5 s (for chart history)."""
        every = max(1, int(round(0.5 / self.dt)))
        hist = []
        with self._lock:
            for i in range(int(seconds / self.dt)):
                self.sim.step()
                if i % every == 0:
                    hist.append(self.sim.snapshot())
        self._take_snapshot(force=True)
        return hist

    def step_once(self, n: int = 1) -> None:
        self._single += n
        if not self.threaded:
            self._advance(n)
            self._single = 0
            self._take_snapshot()

    def reset(self, seed=None) -> None:
        self.submit(lambda s: s.reset(seed))
        self.submit(lambda s: None)

    def stop(self) -> None:
        self._stop = True
        if self._thread:
            self._thread.join(timeout=2.0)

    # ------------------------------------------------------------ internals
    def _drain(self):
        while self._cmds:
            fn = self._cmds.popleft()
            try:
                with self._lock:
                    fn(self.sim)
            except Exception as e:  # noqa: BLE001 — surface in the UI, keep running
                self.error = f"{type(e).__name__}: {e}"
            self._take_snapshot(force=True)

    def _advance(self, n: int) -> int:
        done = 0
        for _ in range(n):
            t0 = time.perf_counter()
            try:
                with self._lock:
                    self.sim.step()
            except Exception as e:  # noqa: BLE001
                self.error = f"{type(e).__name__}: {e}"
                self.paused = True
                break
            ms = (time.perf_counter() - t0) * 1000.0
            self.step_ms = ms if self.step_ms == 0 else self.step_ms * 0.95 + ms * 0.05
            done += 1
        self.steps_total += done
        return done

    def _take_snapshot(self, force=False):
        now = time.perf_counter()
        if not force and now - self._last_snap_wall < self._snap_period:
            return
        self._last_snap_wall = now
        try:
            with self._lock:
                snap = self.sim.snapshot()
        except Exception as e:  # noqa: BLE001
            self.error = f"snapshot: {type(e).__name__}: {e}"
            return
        self._snap = snap

    def _loop(self):
        last = time.perf_counter()
        sim_t0, wall_t0 = 0, last
        while not self._stop:
            self._drain()
            now = time.perf_counter()
            wall_dt = min(now - last, 0.25)
            last = now
            if self._single:
                n, self._single = self._single, 0
                self._advance(n)
                self._take_snapshot(force=True)
                continue
            if self.paused:
                time.sleep(0.01)
                self.achieved_speed = 0.0
                continue
            self._debt = min(self._debt + wall_dt * self.speed, 0.5 * max(self.speed, 1.0))
            n = int(self._debt / self.dt)
            if n <= 0:
                time.sleep(min(self.dt / max(self.speed, 1e-3) * 0.5, 0.005))
                continue
            done = self._advance(min(n, 50))
            self._debt -= done * self.dt
            self._take_snapshot()
            if now - wall_t0 > 1.0:
                self.achieved_speed = (self.steps_total - sim_t0) * self.dt / (now - wall_t0)
                sim_t0, wall_t0 = self.steps_total, now
            time.sleep(0)            # yield the GIL to the render thread

    # ------------------------------------------------------------ per frame
    def tick(self, wall_dt: float) -> None:
        """Inline mode: step within the frame budget. Threaded: no-op."""
        if self.threaded:
            return
        self._drain()
        if self.paused:
            self.achieved_speed = 0.0
            return
        self._debt = min(self._debt + min(wall_dt, 0.1) * self.speed, 0.5 * max(self.speed, 1.0))
        n = int(self._debt / self.dt)
        t0 = time.perf_counter()
        done = 0
        while done < n and (time.perf_counter() - t0) * 1000.0 < self.budget_ms:
            if self._advance(1) == 0:
                break
            done += 1
        self._debt = self._debt - done * self.dt if done == n else 0.0
        if wall_dt > 0:
            inst = done * self.dt / wall_dt
            self.achieved_speed = self.achieved_speed * 0.9 + inst * 0.1
        if done:
            self._take_snapshot(force=True)

    def snapshot(self) -> dict | None:
        return self._snap
