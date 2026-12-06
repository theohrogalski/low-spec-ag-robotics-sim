"""Per-step cost budget: default fleet (8 robots) x 100 Hz. Target < 1 ms per sim step
for all robots together; asserted loosely (shared machine), measured value printed."""
import time

import numpy as np

from agsim.core.types import Twist
from agsim.robots import make_robot
from agsim.robots.base import Command
from tests.unit.robots.mockenv import MockEnv

FLEET = ["drone_scout", "drone_scout", "drone_picker", "drone_picker", "small_4w_arm", "small_4w_arm",
         "tank_arm", "large_4w_platform"]


def test_fleet_step_cost():
    env = MockEnv(capsules=[((x, y, 0.0), (x, y, 2.5), 0.08) for x in range(-20, 20, 2) for y in (-3.6, 3.6)])
    robots = []
    for i, t in enumerate(FLEET):
        z = 3.0 if "drone" in t else 0.0
        r = make_robot(t, f"r{i}", i, {"pose": (i * 4.0 - 16, 0.0, z, 0, 0, 0)})
        cmd = Command(twist=Twist(vx=0.3, wz=0.05))
        if r.arms:
            cmd.ee_target = r.state.ee_pos + np.array([0.2, 0.1, 0.1])
        r.apply_command(cmd)
        robots.append(r)
    for _ in range(50):
        for r in robots:
            r.step(0.01, env)
    best = np.inf
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(300):
            for r in robots:
                r.step(0.01, env)
        best = min(best, (time.perf_counter() - t0) / 300)
    print(f"\n8-robot step: {best * 1e3:.3f} ms ({best * 1e6 / 8:.1f} us/robot)")
    assert best < 2.5e-3
