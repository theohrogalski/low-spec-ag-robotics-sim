"""Camera controller: orbit / follow / top-down map / first-person, with
smooth (exponential) transitions between any two modes.

Each mode produces a *desired* (eye, target, fov); the rendered camera
exponentially approaches it, so switching modes or targets glides.
"""
from __future__ import annotations

import math

import numpy as np

from .glmath import look_at, perspective, rpy_matrix
from .renderer import CameraState

MODES = ("orbit", "follow", "map", "fpv")


class Camera:
    def __init__(self, center=(0.0, 0.0, 0.0), extent: float = 30.0):
        self.mode = "orbit"
        self.target = np.array(center, float) + (0, 0, 1.0)
        self.yaw = math.radians(-125.0)
        self.pitch = math.radians(28.0)
        self.dist = extent * 0.55
        self.fov = 50.0
        self.follow_idx = -1
        self.smooth = 6.0             # 1/s
        self._eye = None
        self._tgt = None
        self._fov = self.fov
        self.extent = extent
        self.center = np.array(center, float)
        self.near, self.far = 0.08, 800.0

    # ------------------------------------------------------------ input
    def orbit(self, dx, dy):
        if self.mode == "fpv":
            return
        self.yaw -= dx * 0.006
        self.pitch = float(np.clip(self.pitch + dy * 0.005, math.radians(3), math.radians(89)))
        if self.mode == "map":
            self.mode = "orbit"

    def pan(self, dx, dy):
        if self.mode in ("follow", "fpv"):
            self.mode = "orbit"
        s = self.dist * 0.0018
        right = np.array([math.sin(self.yaw), -math.cos(self.yaw), 0.0])
        fwd = np.array([math.cos(self.yaw), math.sin(self.yaw), 0.0])
        self.target += (-right * dx + fwd * dy) * s

    def zoom(self, steps):
        self.dist = float(np.clip(self.dist * (0.88 ** steps), 1.0, 400.0))

    def set_mode(self, mode: str, follow_idx: int | None = None):
        if follow_idx is not None:
            self.follow_idx = follow_idx
        if mode in ("follow", "fpv") and self.follow_idx < 0:
            mode = "orbit"
        if mode == "follow":
            self.dist = min(self.dist, 9.0)
            self.pitch = max(self.pitch, math.radians(22))
        self.mode = mode

    def frame_all(self):
        self.mode = "orbit"
        self.target = self.center + (0, 0, 1.0)
        self.dist = self.extent * 0.55
        self.pitch = math.radians(28.0)

    # ------------------------------------------------------------ desired pose
    def _desired(self, robots: list):
        r = robots[self.follow_idx] if 0 <= self.follow_idx < len(robots) else None
        if self.mode == "map":
            h = self.extent / (2 * math.tan(math.radians(30) / 2)) * 1.1
            tgt = self.center.copy()
            eye = tgt + np.array([0.0, -0.01, h])
            return eye, tgt, 30.0
        if self.mode == "fpv" and r is not None:
            p = np.asarray(r["pose"], float)
            R = rpy_matrix(*p[3:])
            off = np.array([0.25, 0.0, 0.05]) if r.get("kind") == "drone" else np.array([0.3, 0.0, 1.25])
            if r.get("kind") == "large_4w":
                off = np.array([1.2, 0.0, 2.2])
            eye = p[:3] + R @ off
            fwd = R @ np.array([1.0, 0.0, -0.12 if r.get("kind") != "drone" else -0.25])
            return eye, eye + fwd * 5.0, 70.0
        if self.mode == "follow" and r is not None:
            p = np.asarray(r["pose"], float)
            self.target = self.target + (p[:3] + (0, 0, 0.5) - self.target) * 0.25
        cp = math.cos(self.pitch)
        d = np.array([math.cos(self.yaw) * cp, math.sin(self.yaw) * cp, math.sin(self.pitch)])
        return self.target + d * self.dist, self.target.copy(), self.fov

    def update(self, dt: float, robots: list, aspect: float, snap: bool = False) -> CameraState:
        eye, tgt, fov = self._desired(robots)
        if self._eye is None or snap:
            self._eye, self._tgt, self._fov = eye, tgt, fov
        else:
            k = 1.0 - math.exp(-dt * (self.smooth if self.mode != "fpv" else 12.0))
            self._eye = self._eye + (eye - self._eye) * k
            self._tgt = self._tgt + (tgt - self._tgt) * k
            self._fov += (fov - self._fov) * k
        # keep above ground
        self._eye[2] = max(self._eye[2], 0.15)
        view = look_at(self._eye, self._tgt, (0, 0, 1))
        proj = perspective(self._fov, aspect, self.near, self.far)
        return CameraState(view, proj, self._eye.copy(), self._tgt.copy(), self._fov, self.near, self.far)
