"""Minimal Environment for robots-team unit tests (no dependency on the world team)."""
from __future__ import annotations

import numpy as np

from agsim.core.types import FruitState
from agsim.world.base import Environment, FruitField, PickOutcome, SceneGeometry


class MockEnv(Environment):
    """Flat (or sloped) terrain, optional constant wind, a few fruit, simple pick physics:
    grasp ok if ee within r+3 cm, detach if pull_force >= detach_force, release -> IN_BIN if at_bin."""

    def __init__(self, n_fruit=0, wind=(0.0, 0.0, 0.0), slope=(0.0, 0.0), capsules=None, boxes=None, bins=None,
                 stations=None):
        super().__init__({})
        self.wind = np.asarray(wind, float)
        self.slope = slope
        self.calls: list = []
        g = SceneGeometry()
        if capsules:
            p0, p1, r = zip(*capsules)
            g.capsule_p0 = np.array(p0, np.float32)
            g.capsule_p1 = np.array(p1, np.float32)
            g.capsule_radius = np.array(r, np.float32)
            g.capsule_rigid = np.ones(len(r), bool)
            g.capsule_owner = np.zeros(len(r), np.int32)
        if boxes:
            g.box_lo = np.array([b[0] for b in boxes], np.float32)
            g.box_hi = np.array([b[1] for b in boxes], np.float32)
        self.geometry = g
        self._bins = bins or []
        self._stations = stations or []
        n = n_fruit
        z3 = lambda: np.zeros((n, 3))  # noqa: E731
        self.fruits = FruitField(pos=z3(), vel=z3(), anchor=z3(), stem_len=np.full(n, 0.03),
                                 radius=np.full(n, 0.04), mass=np.full(n, 0.2), ripeness=np.ones(n),
                                 detach_force=np.full(n, 15.0), bend_factor=np.full(n, 0.6),
                                 state=np.zeros(n, np.int8), tree_id=np.zeros(n, np.int32),
                                 cluster_id=np.full(n, -1, np.int32), bruise=np.zeros(n),
                                 holder=np.full(n, -1, np.int32), branch_id=np.zeros(n, np.int32))

    def reset(self, seed):
        pass

    def step(self, dt):
        self.t += dt

    def bounds(self):
        return (-100, 100, -100, 100)

    def terrain_height(self, x, y):
        return self.slope[0] * np.asarray(x, float) + self.slope[1] * np.asarray(y, float)

    def wind_at(self, p, t):
        return self.wind

    def lanes(self):
        return []

    def trees(self):
        return []

    def bins(self):
        return self._bins

    def charging_stations(self):
        return self._stations

    def fruit_visibility(self, eye, ids, n_samples=8):
        return np.ones(len(ids))

    def interact(self, req):
        self.calls.append((req.phase, req.fruit_id, req.at_bin))
        f, i = self.fruits, req.fruit_id
        if req.phase == "approach":
            return PickOutcome(True, "moving")
        if req.phase == "grasp":
            if np.linalg.norm(req.ee_pos - f.pos[i]) <= f.radius[i] + 0.03:
                f.state[i] = FruitState.GRASPED
                f.holder[i] = req.robot_index
                return PickOutcome(True, "grasped")
            return PickOutcome(False, "missed")
        if req.phase == "detach":
            if req.pull_force >= f.detach_force[i]:
                f.state[i] = FruitState.DETACHED_HELD
                return PickOutcome(True, "detached")
            return PickOutcome(False, "contact")
        if req.phase == "release":
            if f.state[i] == FruitState.DETACHED_HELD:
                f.state[i] = FruitState.IN_BIN if req.at_bin else FruitState.DROPPED
            else:
                f.state[i] = FruitState.ON_TREE
            f.holder[i] = -1
            return PickOutcome(True, "binned" if req.at_bin else "dropped")
        return PickOutcome(False, "missed")
