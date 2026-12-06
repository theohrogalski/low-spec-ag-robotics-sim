"""ProcessRunner: the real Simulation stepped in a child process behind the SimRunner API."""
import time

import pytest

CFG = "configs/scenarios/small_test.yaml"


@pytest.fixture(scope="module")
def runner():
    from agsim.gui.simproc import ProcessRunner
    r = ProcessRunner(CFG, snapshot_hz=30)
    yield r
    r.stop()
    assert not r.proc.is_alive()


def _wait(pred, timeout=10.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_snapshots_stream_and_speed(runner):
    assert runner.dt > 0 and runner.snapshot() is not None
    runner.speed = 4.0
    runner.paused = False
    assert _wait(lambda: runner.sim_t > 2.0, 20), runner.sim_t
    s = runner.snapshot()
    assert {"t", "robots", "fruit", "metrics"} <= set(s)
    assert len(s["robots"]) == 3 and s["fruit"]["pos"].shape[1] == 3
    assert runner.error is None


def test_pause_and_step(runner):
    runner.paused = True
    time.sleep(0.3)
    t0 = runner.sim_t
    time.sleep(0.4)
    assert abs(runner.sim_t - t0) < 1e-9
    n0 = runner.steps_total
    runner.step_once(10)
    assert _wait(lambda: runner.steps_total >= n0 + 10)


def test_hot_swap_brain_and_allocator(runner):
    rid = runner.snapshot()["robots"][0]["id"]
    runner.call("set_brain", rid, "bt")
    runner.call("set_allocator", "auction")
    runner.step_once(5)
    assert _wait(lambda: next(r for r in runner.snapshot()["robots"] if r["id"] == rid).get("brain") == "bt"), \
        next(r for r in runner.snapshot()["robots"] if r["id"] == rid).get("brain")
    assert runner.error is None
    runner.call("set_brain", rid, "no_such_brain_type")
    runner.step_once(1)
    assert _wait(lambda: runner.error is not None)          # error surfaced, child keeps running
    assert runner.proc.is_alive()
    t0 = runner.sim_t                                       # ...and a failed call does not freeze the sim
    runner.step_once(10)
    assert _wait(lambda: runner.sim_t > t0)


def test_proxy_bus_forwards_watched_topics(runner):
    rid = runner.snapshot()["robots"][0]["id"]
    topic = f"/{rid}/imu"
    runner.paused = False
    for _ in range(100):
        runner.bus.latest(topic)                  # GUI asks for it each frame...
        runner.tick(1 / 30)                       # ...tick() forwards the watch list
        if runner.bus.latest(topic) is not None:
            break
        time.sleep(0.05)
    m = runner.bus.latest(topic)
    assert m is not None and type(m).__name__ == "ImuMsg"
    runner.paused = True


def test_camera_view_renders_on_demand(runner):
    """Cameras render no pixels by default; camera_view() turns them on for one robot only."""
    runner.reset(None)                            # fresh episode
    assert _wait(lambda: runner.sim_t < 0.5)
    runner.speed = 1.0
    rid = next(r["id"] for r in runner.snapshot()["robots"] if r.get("kind") != "drone")
    topic = f"/{rid}/camera/rgb"

    def poll(n):
        for _ in range(n):
            runner.bus.latest(topic)
            runner.tick(1 / 30)
            m = runner.bus.latest(topic)
            if m is not None and getattr(m, "data", None) is not None and len(m.data):
                return m
            time.sleep(0.05)
        return None

    runner.paused = False
    assert poll(20) is None                       # off by default (render_images: false)
    runner.camera_view(rid, True)
    m = poll(150)
    assert m is not None and m.data.shape == (240, 320, 3)
    runner.camera_view(rid, False)
    runner.paused = True


def test_reset_and_prewarm(runner):
    runner.reset(None)
    assert _wait(lambda: runner.sim_t < 0.5)
    hist = runner.prewarm(2.0)
    assert len(hist) >= 3 and hist[-1]["t"] >= 1.4
