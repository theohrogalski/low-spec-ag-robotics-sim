"""Black-box spawn placement invariants (independent auditor).

Spec: docs/teams/runtime.md §1 Spawn / agsim/core/sim.py docstring: "every pose keeps
``clearance`` (0.3 m) to tree canopies and to other robots' footprint circles, inside
env.bounds()". Footprint circle radius = Robot.footprint_radius() (robots/base.py);
canopy = disc of ``canopy_radius`` around the tree position (Environment.trees()).
"""
from __future__ import annotations

import itertools
import os

import numpy as np
import pytest

from agsim.core.sim import Simulation

pytestmark = pytest.mark.verification
SCEN = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "scenarios")
CLEAR = 0.3


@pytest.mark.parametrize("name", ["small_test", "ground_only", "drones_only", "orchard_default"])
def test_spawn_clearance_and_bounds(name):
    sim = Simulation(os.path.join(SCEN, f"{name}.yaml"), overrides=["recording.enabled=false"], seed=1)
    try:
        xmin, xmax, ymin, ymax = sim.env.bounds()
        trees = sim.env.trees()
        for r in sim.robots:
            p = r.state.pose
            assert xmin <= p.x <= xmax and ymin <= p.y <= ymax, (r.id, p.x, p.y)
            assert np.all(np.isfinite([p.x, p.y, p.z, p.yaw]))
            fr = r.footprint_radius()
            for t in trees:
                d = np.hypot(p.x - t["pos"][0], p.y - t["pos"][1]) - t["canopy_radius"] - fr
                assert d >= CLEAR - 1e-6, (r.id, t["id"], d)
        for a, b in itertools.combinations(sim.robots, 2):
            d = np.hypot(a.state.pose.x - b.state.pose.x, a.state.pose.y - b.state.pose.y)
            assert d - a.footprint_radius() - b.footprint_radius() >= CLEAR - 1e-6, (a.id, b.id, d)
        # dense indices, ids <fleet.name>_<k>
        assert [r.index for r in sim.robots] == list(range(len(sim.robots)))
    finally:
        sim.close()
