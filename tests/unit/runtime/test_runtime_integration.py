"""End-to-end: configs/scenarios/small_test.yaml with the REAL world/robots/sensors/brains.

Skipped (with the reason) while another team's plugin is missing."""
import os

import numpy as np
import pytest

from agsim.core.registry import available

CFG = os.path.join(os.path.dirname(__file__), "..", "..", "..", "configs", "scenarios", "small_test.yaml")


def _missing():
    need = {"environment": ["orchard"], "robot": ["drone_scout", "drone_picker", "small_4w_arm"],
            "brain": ["fsm"]}
    miss = [f"{c}:{n}" for c, ns in need.items() for n in ns if n not in available(c)]
    try:
        from agsim.sensors import build_sensors_for  # noqa: F401
    except ImportError:
        miss.append("agsim.sensors.build_sensors_for")
    return miss


MISSING = _missing()
pytestmark = [pytest.mark.skipif(bool(MISSING), reason=f"other teams' modules missing: {MISSING}"),
              pytest.mark.filterwarnings("ignore")]


def test_small_test_end_to_end_conservation_and_schema():
    from agsim.core.sim import Simulation, fruit_conservation_ok
    sim = Simulation(CFG, record=False)
    N = sim.env.fruits.n
    assert len(sim.robots) == 3 and N > 0
    assert len({r.index for r in sim.robots}) == 3
    final = 0
    for k in range(int(15.0 / sim.dt)):
        sim.step()
        if k % 10 == 0:
            st = sim.env.fruits.state
            assert st.size == N and fruit_conservation_ok(sim.env)
            f = int(np.isin(st, (3, 4, 5)).sum())
            assert f >= final
            final = f
    m = sim.metrics()
    assert m["harvested"] + m["dropped"] + m["on_tree"] + m["held"] == N
    assert m["t"] == pytest.approx(15.0)
    assert m["belief_tracks"] > 0, "detections must reach the belief"
    assert sum(len(q) for q in sim.task_queues.values()) > 0, "coordinator must hand out tasks"
    s = sim.snapshot()
    assert len(s["robots"]) == 3 and s["fruit"]["pos"].shape == (N, 3)
    assert not sim.info.get("estimator_fallback"), "real robots must use the EKF"
    sim.close()


def test_small_test_deterministic():
    from agsim.core.sim import Simulation

    def run():
        sim = Simulation(CFG, record=False, overrides=["seed=5"])
        sim.run(6.0)
        m = dict(sim.metrics())
        m.pop("perf")
        p = np.array([r.state.pose.position for r in sim.robots])
        sim.close()
        return m, p
    a, b = run(), run()
    assert a[0] == b[0] and np.array_equal(a[1], b[1])
