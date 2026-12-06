"""Black-box multi-rate scheduling and bus-topic checks in the real sim (independent auditor).

Spec: agsim/sensors/base.py ("Rates are realised exactly ... fires every 1/f"),
agsim/core/sim.py docstring ("a component with rate f fires at the first step
with t >= k/f, so over T s it fires floor(T*f)+1 times (+-1) for any dt <= 1/f"),
ARCHITECTURE.md step order (publish on ``/<rid>/<sensor.topic_suffix>``),
agsim/sensors/msgs.py (every message carries ``header.stamp`` in sim seconds),
runtime.md (gaps within [1/f - dt, 1/f + dt]).
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from agsim.core.sim import Simulation

pytestmark = pytest.mark.verification

SMALL = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "scenarios", "small_test.yaml")
T = 10.0


@pytest.fixture(scope="module")
def traffic():
    sim = Simulation(SMALL, overrides=["recording.enabled=false"], seed=3)
    log: dict[str, list] = {}
    expect = {}
    for r in sim.robots:
        for name, s in r.sensors.items():
            if not s.enabled:
                continue
            topic = f"/{r.id}/{s.topic_suffix}"
            assert topic not in expect, f"two sensors publish on {topic}"
            expect[topic] = (s.rate_hz, name)

            def cb(tp, msg, _log=log):
                _log.setdefault(tp, []).append((sim.t, msg))

            sim.bus.subscribe(topic, cb)
    sim.run(T)
    dt = sim.dt
    sim.close()
    return log, expect, dt


def test_every_enabled_sensor_publishes_on_its_topic(traffic):
    log, expect, _ = traffic
    missing = [t for t in expect if not log.get(t)]
    assert not missing, missing


def test_message_counts_follow_rate(traffic):
    log, expect, dt = traffic
    bad = {}
    for topic, (f, name) in expect.items():
        n = len(log.get(topic, []))
        if f * dt > 1.0:    # faster than the physics step: resyncs to one per step
            exp = int(round(T / dt))
        else:
            exp = int(np.floor(T * f)) + 1
        if abs(n - exp) > 1:
            bad[topic] = (f, n, exp)
    assert not bad, bad


def test_stamps_equal_publish_time_and_gaps(traffic):
    log, expect, dt = traffic
    for topic, items in log.items():
        f = expect[topic][0]
        ts = np.array([t for t, _ in items])
        stamps = np.array([m.header.stamp for _, m in items])
        assert np.allclose(stamps, ts, atol=1e-9), topic
        assert np.all(np.diff(ts) > 0), topic
        if f * dt <= 1.0 and len(ts) > 2:
            g = np.diff(ts)
            assert g.min() >= 1.0 / f - dt - 1e-9 and g.max() <= 1.0 / f + dt + 1e-9, (topic, g.min(), g.max())
