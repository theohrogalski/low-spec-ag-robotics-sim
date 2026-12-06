"""Real Simulation stepped in a CHILD PROCESS (``ProcessRunner``).

Why: the render loop is Python + moderngl, and the Simulation is Python + numpy/numba. In one
process they share the GIL, and on llvmpipe the sim thread alone halved the frame rate
(orchard_default: low preset 41 -> 19 FPS). A child process gives the renderer its own
interpreter. The child streams ``sim.snapshot()`` at ``snapshot_hz`` through a pipe; a receiver
thread in the GUI unpickles and keeps only the newest one, so the sim never waits on the renderer.

The GUI process also keeps a *shadow* Simulation built from the same config (never stepped). It
provides static geometry and the robot objects (specs, link meshes, sensor mounts) that the
renderer and dashboard need and which cannot be pickled. Reset with the same seed regenerates the
same orchard, so the shadow only rebuilds when the seed changes.

Sensor messages: ``ProxyBus.latest(topic)`` records which topics the GUI looks at (selected
robot's camera / depth / detections / scan) and the child sends only those, each only when its
stamp changed.

Same interface as ``SimRunner``: speed, paused, dt, achieved_speed, step_ms, steps_total, error,
tick(), snapshot(), call(name, *args), step_once(n), reset(seed), prewarm(s), stop(), bus.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import threading
import time


def _child_main(conn, cfg, overrides, seed, snapshot_hz):          # pragma: no cover (subprocess)
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    try:
        import agsim  # noqa: F401  (numba cpu name)
        from agsim.core.sim import Simulation
        sim = Simulation(cfg, overrides=list(overrides or []), seed=seed, record=False)
    except Exception as e:  # noqa: BLE001
        conn.send(("error", f"{type(e).__name__}: {e}"))
        return
    conn.send(("ready", {"dt": float(sim.dt)}))
    dt = float(sim.dt)
    speed, paused = 1.0, False
    watch: set = set()
    sent: dict = {}
    debt = 0.0
    snap_period = 1.0 / snapshot_hz
    last = time.perf_counter()
    last_snap = 0.0
    st = {"steps_total": 0, "step_ms": 0.0, "achieved_speed": 0.0, "error": None, "t": 0.0}
    halted = False                                    # a sim.step() raised: stop stepping until a call succeeds
    rate_w, rate_steps = last, 0

    def advance(n):
        nonlocal halted
        done = 0
        for _ in range(n):
            t0 = time.perf_counter()
            try:
                sim.step()
            except Exception as e:  # noqa: BLE001
                st["error"], halted = f"{type(e).__name__}: {e}", True
                return done, False
            ms = (time.perf_counter() - t0) * 1000.0
            st["step_ms"] = ms if st["step_ms"] == 0 else st["step_ms"] * 0.95 + ms * 0.05
            done += 1
        st["steps_total"] += done
        return done, True

    def send_snapshot():
        nonlocal last_snap
        last_snap = time.perf_counter()
        try:
            snap = sim.snapshot()
        except Exception as e:  # noqa: BLE001
            st["error"] = f"snapshot: {type(e).__name__}: {e}"
            return
        msgs = {}
        bus = getattr(sim, "bus", None)
        if bus is not None and watch:
            for tp in watch:
                m = bus.latest(tp)
                if m is None:
                    continue
                stamp = getattr(getattr(m, "header", None), "stamp", None)
                key = stamp if stamp is not None else id(m)
                if sent.get(tp) != key:
                    sent[tp] = key
                    msgs[tp] = m
        st["t"] = float(getattr(sim, "t", 0.0))
        conn.send(("snap", snap, msgs, dict(st, paused=paused)))

    send_snapshot()
    while True:
        try:
            while conn.poll():
                msg = conn.recv()
                op = msg[0]
                if op == "stop":
                    sim.close()
                    return
                if op == "speed":
                    speed = float(msg[1])
                elif op == "paused":
                    paused = bool(msg[1])
                elif op == "watch":
                    watch = set(msg[1])
                    sent.clear()
                elif op == "step":
                    advance(int(msg[1]))
                    send_snapshot()
                elif op == "prewarm":
                    n = int(float(msg[1]) / dt)
                    every = max(1, int(round(0.5 / dt)))
                    hist = []
                    for i in range(n):
                        advance(1)
                        if i % every == 0:
                            hist.append(sim.snapshot())
                    conn.send(("history", hist))
                    send_snapshot()
                elif op == "camera_view":
                    from agsim.gui.simrunner import set_camera_view
                    set_camera_view(sim, msg[1], bool(msg[2]))
                elif op == "call":
                    # a failed call (e.g. unknown brain) is reported but does not stop the sim;
                    # a successful call (e.g. reset) clears a previous error / halt
                    try:
                        getattr(sim, msg[1])(*msg[2])
                        st["error"], halted = None, False
                        if msg[1] == "reset":
                            sent.clear()
                    except Exception as e:  # noqa: BLE001
                        st["error"] = f"{msg[1]}: {type(e).__name__}: {e}"
                    send_snapshot()
        except (EOFError, OSError):
            return                                    # GUI went away
        now = time.perf_counter()
        wall_dt = min(now - last, 0.25)
        last = now
        if paused or halted:
            st["achieved_speed"] = 0.0
            if now - last_snap > 0.25:
                send_snapshot()
            time.sleep(0.01)
            continue
        debt = min(debt + wall_dt * speed, 0.5 * max(speed, 1.0))
        n = int(debt / dt)
        if n > 0:
            done, ok = advance(min(n, 50))
            debt -= done * dt
            if not ok:
                debt = 0.0
        else:
            time.sleep(min(dt / max(speed, 1e-3) * 0.5, 0.005))
        if now - rate_w > 1.0:
            st["achieved_speed"] = (st["steps_total"] - rate_steps) * dt / (now - rate_w)
            rate_w, rate_steps = now, st["steps_total"]
        if time.perf_counter() - last_snap >= snap_period:
            try:
                send_snapshot()
            except (EOFError, OSError, BrokenPipeError):
                return


class ProxyBus:
    """``latest(topic)`` view of the child's bus; requested topics are forwarded."""

    def __init__(self, runner: "ProcessRunner"):
        self._r = runner
        self._msgs: dict = {}
        self._want: set = set()
        self._sent_want: frozenset = frozenset()

    def latest(self, topic: str):
        if topic not in self._want:
            self._want.add(topic)
        return self._msgs.get(topic)

    def _sync(self):
        w = frozenset(self._want)
        if w != self._sent_want:
            self._sent_want = w
            self._r._send(("watch", sorted(w)))
        self._want = set()                            # rebuilt by this frame's latest() calls

    def subscribe(self, *_a, **_k):                   # GUI never subscribes; Bus API shape
        return None


class ProcessRunner:
    threaded = True

    def __init__(self, cfg, overrides=None, seed=None, snapshot_hz: float = 30.0, timeout: float = 180.0):
        ctx = mp.get_context("spawn")                 # never fork a process holding a GL context
        self._conn, child = ctx.Pipe(duplex=True)
        self.proc = ctx.Process(target=_child_main, args=(child, cfg, list(overrides or []), seed, snapshot_hz),
                                name="agsim-sim", daemon=True)
        self.proc.start()
        child.close()
        self._lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._snap = None
        self._speed = 1.0
        self._paused = False
        self.achieved_speed = 0.0
        self.step_ms = 0.0
        self.steps_total = 0
        self.error: str | None = None
        self.sim_t = 0.0
        self.bus = ProxyBus(self)
        self._history = None
        self._hist_evt = threading.Event()
        self._closed = False
        self.n_snaps = 0
        if not self._conn.poll(timeout):
            self.stop()
            raise RuntimeError("simulation process did not start in time")
        kind, payload = self._conn.recv()
        if kind == "error":
            self.stop()
            raise RuntimeError(payload)
        self.dt = payload["dt"]
        self._rx = threading.Thread(target=self._recv_loop, name="agsim-sim-rx", daemon=True)
        self._rx.start()
        t0 = time.time()
        while self._snap is None and time.time() - t0 < 10:
            time.sleep(0.01)

    # ------------------------------------------------------------ io
    def _send(self, msg):
        if self._closed:
            return
        try:
            with self._send_lock:
                self._conn.send(msg)
        except (OSError, BrokenPipeError, EOFError):
            self.error = self.error or "simulation process exited"

    def _recv_loop(self):
        while not self._closed:
            try:
                msg = self._conn.recv()
            except (EOFError, OSError):
                if not self._closed:
                    self.error = self.error or "simulation process exited"
                return
            kind = msg[0]
            if kind == "snap":
                _, snap, msgs, st = msg
                with self._lock:
                    self._snap = snap
                    self.bus._msgs.update(msgs)
                self.n_snaps += 1
                self.achieved_speed = st["achieved_speed"]
                self.step_ms = st["step_ms"]
                self.steps_total = st["steps_total"]
                self.sim_t = st["t"]
                if st["error"]:
                    self.error = st["error"]
            elif kind == "history":
                self._history = msg[1]
                self._hist_evt.set()

    # ------------------------------------------------------------ runner API
    @property
    def speed(self):
        return self._speed

    @speed.setter
    def speed(self, v):
        self._speed = float(v)
        self._send(("speed", self._speed))

    @property
    def paused(self):
        return self._paused

    @paused.setter
    def paused(self, v):
        self._paused = bool(v)
        self._send(("paused", self._paused))

    def tick(self, wall_dt: float) -> None:
        self.bus._sync()

    def snapshot(self):
        return self._snap

    def call(self, name: str, *args) -> None:
        self.error = None
        self._send(("call", name, args))

    def camera_view(self, robot_id: str, on: bool) -> None:
        self._send(("camera_view", robot_id, bool(on)))

    def submit(self, fn) -> None:
        raise TypeError("ProcessRunner cannot run closures in the sim process; use call(name, *args)")

    def step_once(self, n: int = 1) -> None:
        self._send(("step", int(n)))

    def reset(self, seed=None) -> None:
        self.bus._msgs.clear()
        self.call("reset", seed)

    def prewarm(self, seconds: float, timeout: float = 600.0) -> list:
        """Blocking: advance the child ``seconds`` sim-s; returns snapshots every 0.5 s."""
        self._hist_evt.clear()
        self._send(("prewarm", float(seconds)))
        self._hist_evt.wait(timeout)
        h, self._history = self._history or [], None
        t0 = time.time()
        n0 = self.n_snaps
        while self.n_snaps == n0 and time.time() - t0 < 5:
            time.sleep(0.01)
        return h

    def stop(self) -> None:
        if self._closed:
            return
        try:
            with self._send_lock:
                self._conn.send(("stop",))
        except Exception:  # noqa: BLE001
            pass
        self._closed = True
        self.proc.join(timeout=5)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(timeout=2)
        try:
            self._conn.close()
        except Exception:  # noqa: BLE001
            pass
