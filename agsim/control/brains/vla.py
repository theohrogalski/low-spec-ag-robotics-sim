"""``vla`` brain: vision-language-action control with pluggable backends.
OWNER: control-learning.

Config::

    brain:
      type: vla
      vla_backend: builtin        # builtin | openvla_http | openpi | lerobot
      mode: skill                 # skill (builtin only) | ee (low-level ee deltas)
      checkpoint: vla_tiny.pt     # builtin model (models/)
      camera: null                # sensor name of the ImageMsg; null = first image found
      instruction: null           # overrides obs.instruction (else the mission text)
      fallback: builtin           # builtin | hold  (used when a backend is unavailable)
      retry_s: 10.0               # re-try an unavailable backend after this many sim seconds
      chunk: {mode: receding, exec_steps: 4, query_every: 1, m: 0.1}   # or mode: ensemble
      backend_cfg: {...}          # passed to the adapter (url, unnorm_key, keys, repo_id,
                                  #   mapping: {...}, action_stats: {...})

Modes
  skill  The builtin TinyVLA's skill head picks a skill from the catalog + side
         + image target (u, v); it is turned into a SkillCall executed by the
         classical executive (SkillBrain). pick_fruit's belief_id is found by
         matching (u, v) to the nearest detection bbox centre and that
         detection's 3-D position to the nearest belief entry; failing that it
         falls back to pick_visible on that side. Without an instruction the
         classical FSM decider handles the coordinator's tasks.
  ee     Every tick: the adapter's action chunk (canonical ee7: dxyz, drpy,
         grip; see agsim.control.learning.vla_adapters) is executed through a
         ChunkExecutor (receding horizon or ACT temporal ensembling) and mapped
         to Command(ee_target = ee + R(yaw) dxyz, tool = close|open).
         External backends always run in ee mode.

Failure handling: a missing checkpoint gives a random-init model + warning;
an unreachable / missing backend gives one warning, then ``fallback``
(builtin model or hold command) until ``retry_s`` passes. The brain never
raises out of act().
"""
from __future__ import annotations

import math
import warnings

import numpy as np

from agsim.control.executive import LatchedDecider, SkillBrain, SkillCall
from agsim.core.registry import register
from agsim.core.types import Twist
from agsim.robots.base import Command


def latest_image(obs, camera=None):
    from agsim.sensors.msgs import ImageMsg
    for src in (obs.new_msgs or {}, obs.sensors or {}):
        items = [(camera, src.get(camera))] if camera else list(src.items())
        for _, m in items:
            ms = m if isinstance(m, (list, tuple)) else [m]
            for x in ms:
                if isinstance(x, ImageMsg):
                    return x
    return None


def latest_detections(obs):
    from agsim.sensors.msgs import DetectionsMsg
    for src in (obs.new_msgs or {}, obs.sensors or {}):
        for m in src.values():
            for x in (m if isinstance(m, (list, tuple)) else [m]):
                if isinstance(x, DetectionsMsg):
                    return x
    return None


def proprio_vector(obs) -> np.ndarray:
    """[ee - base position rotated into the base frame (3, m), gripper closed,
    holding, battery] (PROPRIO_DIM = 6)."""
    P = obs.pose_est
    c, s = math.cos(P.yaw), math.sin(P.yaw)
    d = np.asarray(obs.ee_pos, float) - P.position
    rel = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]])
    return np.r_[rel, float(obs.tool_state in ("closed", "holding")), float(int(obs.held_fruit) >= 0),
                 float(obs.battery)].astype(np.float32)


def ee7_to_command(a7, obs, frame: str = "base") -> Command:
    """Canonical ee7 action -> Command (base holds still; ee target + tool)."""
    a = np.asarray(a7, float).ravel()
    d = a[:3]
    if frame == "base":
        y = obs.pose_est.yaw
        c, s = math.cos(y), math.sin(y)
        d = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]])
    cmd = Command(twist=Twist(), ee_target=np.asarray(obs.ee_pos, float) + d)
    cmd.tool = "close" if a[6] > 0 else "open"
    return cmd


def _load_builtin(path):
    from agsim.control.learning import checkpoint as ckpt
    from agsim.control.learning.vla_model import TinyVLA, VLAConfig
    ck = ckpt.load(path, "vla_tiny") if path else None
    m = TinyVLA(VLAConfig(**ck["config"]) if ck else VLAConfig())
    if ck:
        m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck is not None


class VLADecider(LatchedDecider):
    """Skill-mode decider: TinyVLA skill head -> SkillCall."""
    name = "vla"

    def __init__(self, cfg, brain):
        super().__init__(cfg)
        from agsim.control.brains.fsm import FSMDecider
        self.brain = brain
        self.classical = FSMDecider(cfg)
        self.last_pred = None

    def reset(self, obs, mem):
        self.classical.reset(obs, mem)
        self._latched = None

    def decide(self, obs, mem):
        if not self.brain.instruction(obs):
            return self.classical.decide(obs, mem)
        if self._latched is None and (self.brain.model is None or latest_image(obs, self.brain.camera) is None):
            # no camera image (cameras render only with sensors.camera.render_images: true) or no
            # model: the classical FSM keeps the robot productive instead of idling forever
            if not getattr(self, "_warned_noimg", False):
                self._warned_noimg = True
                warnings.warn(f"[vla] {obs.robot_id}: no camera image yet (enable "
                              "sensors.camera.render_images) -> classical FSM decides meanwhile")
            return self.classical.decide(obs, mem)
        return super().decide(obs, mem)

    def on_result(self, call, status, result, obs, mem):
        super().on_result(call, status, result, obs, mem)
        self.classical.on_result(call, status, result, obs, mem)

    def choose(self, obs, mem):
        img = latest_image(obs, self.brain.camera)
        if img is None or self.brain.model is None:
            return None
        instr = self.brain.instruction(obs)
        p = self.brain.model.predict(img.data, instr, proprio_vector(obs)[None])
        self.last_pred = p
        skill, side, uv = p["skill"][0], int(p["side"][0]), p["uv"][0]
        self.brain.trace.append({"t": obs.t, "instruction": instr, "skill": skill, "side": side,
                                 "uv": uv.tolist(), "p": float(p["skill_probs"][0].max())})
        del self.brain.trace[:-50]
        call = self.to_call(obs, skill, side, uv, img)
        self.status_text = f"vla: {instr!r} -> {call}"
        return call

    # -------------------------------------------------------------- mapping
    def _side_tree(self, obs, side):
        from agsim.control.nav import map_view
        mv = map_view(obs.prior_map)
        if getattr(mv, "tree_xy", np.zeros((0, 2))).shape[0] == 0:
            return None, None, mv
        P = obs.pose_est
        c, s = math.cos(P.yaw), math.sin(P.yaw)
        rel = mv.tree_xy - P.position[:2]
        y_body = -s * rel[:, 0] + c * rel[:, 1]
        d = np.linalg.norm(rel, axis=1) + np.where(np.sign(y_body) == side, 0.0, 1e3)
        k = int(np.argmin(d))
        tc = mv.tree_xy[k]
        n = mv.left_normal_at(tc)
        work_side = 1 if float(np.dot(P.position[:2] - tc, n)) >= 0 else -1
        ids = getattr(mv, "tree_ids", None)
        tid = int(ids[k]) if ids is not None else k
        return tid, work_side, mv

    def _belief_from_uv(self, obs, uv, img):
        det = latest_detections(obs)
        b = obs.belief
        if det is None or not det.detections or b is None or getattr(b, "m", 0) == 0:
            return None
        H, W = img.data.shape[:2]
        u, v = uv[0] * W, uv[1] * H
        cen = np.array([[(d.bbox[0] + d.bbox[2]) / 2, (d.bbox[1] + d.bbox[3]) / 2] for d in det.detections])
        j = int(np.argmin(np.linalg.norm(cen - [u, v], axis=1)))
        dist = np.linalg.norm(np.asarray(b.est_pos) - np.asarray(det.detections[j].position), axis=1)
        i = int(np.argmin(dist))
        return i if dist[i] < 0.15 else None

    def to_call(self, obs, skill, side, uv, img):
        from agsim.control.skills import SKILLS, validate_params
        tid, wside, mv = self._side_tree(obs, side)
        params = {}
        if skill == "pick_fruit":
            bid = self._belief_from_uv(obs, uv, img)
            if bid is not None:
                params = {"belief_id": bid}
            elif tid is not None:
                skill, params = "pick_visible", {"tree_id": tid, "side": wside, "max_fruits": 1}
            else:
                return None
        elif skill in ("pick_visible", "scan_tree"):
            if tid is None:
                return None
            params = {"tree_id": tid, "side": wside}
        elif skill == "goto":
            if tid is None:
                return None
            xy, _, _ = mv.side_point(tid, wside, 1.0)
            params = {"x": float(xy[0]), "y": float(xy[1])}
        elif skill == "hover_or_wait":
            params = {"seconds": 2.0}
        try:
            params = validate_params(SKILLS[skill].params_schema, params)
        except Exception:  # noqa: BLE001
            params = {}
        tag = {"unload": "unload", "recharge": "recharge", "return_home": "home"}.get(skill, "idle")
        return SkillCall.make(skill, params, task_id=-1, tag=tag)


@register("brain", "vla")
class VLABrain(SkillBrain):
    def __init__(self, cfg: dict, robot_id: str = "", spec=None, **kw):
        self.backend_name = cfg.get("vla_backend", "builtin")
        self.mode = cfg.get("mode", "skill" if self.backend_name == "builtin" else "ee")
        if self.backend_name != "builtin":
            self.mode = "ee"
        self.camera = cfg.get("camera")
        self.fixed_instruction = cfg.get("instruction")
        self.fallback = cfg.get("fallback", "builtin")
        self.retry_s = float(cfg.get("retry_s", 10.0))
        self.model, self.loaded = None, False
        try:
            self.model, self.loaded = _load_builtin(cfg.get("checkpoint", "vla_tiny.pt"))
        except Exception as e:  # noqa: BLE001 - torch missing etc.
            warnings.warn(f"[vla] builtin model unavailable: {e!r}")
        super().__init__(cfg, robot_id, spec, **kw)
        from agsim.control.learning.vla_adapters import BuiltinAdapter, ChunkExecutor
        self.builtin = BuiltinAdapter(cfg.get("builtin_cfg"), model=self.model) if self.model is not None else None
        self.adapter = None
        self.disabled_until = -1.0
        self._warned = set()
        self._make_adapter()
        ch = dict(cfg.get("chunk", {}))
        self.executor = ChunkExecutor(ch.get("mode", "receding"), int(ch.get("exec_steps", 4)),
                                      int(ch.get("query_every", 1)), float(ch.get("m", 0.1)))
        self.active_backend = self.backend_name

    def make_decider(self):
        return VLADecider(self.cfg, self)

    def instruction(self, obs) -> str:
        return self.fixed_instruction if self.fixed_instruction is not None else (obs.instruction or "")

    def _warn_once(self, key, msg):
        if key not in self._warned:
            self._warned.add(key)
            warnings.warn(msg)

    def _make_adapter(self):
        from agsim.control.learning.vla_adapters import BACKENDS, AdapterUnavailable
        if self.backend_name == "builtin":
            self.adapter = self.builtin
            return
        try:
            cls = BACKENDS[self.backend_name]
            self.adapter = cls(self.cfg.get("backend_cfg", {}))
        except (AdapterUnavailable, KeyError, ImportError) as e:
            self.adapter = None
            self._warn_once("init", f"[vla] backend {self.backend_name!r} unavailable ({e}); fallback={self.fallback}")

    def reset(self, obs):
        super().reset(obs)
        self.executor.reset()
        for a in (self.adapter, self.builtin):
            if a is not None:
                a.reset()

    # -------------------------------------------------------------- ee mode
    def _hold(self, obs) -> Command:
        return Command(twist=Twist(), ee_target=np.asarray(obs.ee_pos, float).copy())

    def _query(self, obs, img):
        from agsim.control.learning.vla_adapters import AdapterUnavailable
        instr, pro = self.instruction(obs), proprio_vector(obs)
        primary_ok = self.adapter is not None and obs.t >= self.disabled_until
        if self.adapter is None and self.backend_name != "builtin" and obs.t >= self.disabled_until:
            self._make_adapter()
            primary_ok = self.adapter is not None
            if not primary_ok:
                self.disabled_until = obs.t + self.retry_s
        if primary_ok:
            try:
                ch = self.adapter.predict_ee7(img.data, instr, pro)
                self.active_backend = self.backend_name
                return ch, self.adapter.mapping.frame
            except AdapterUnavailable as e:
                self._warn_once("rt", f"[vla] backend {self.backend_name!r} failed ({e}); fallback={self.fallback}")
                self.disabled_until = obs.t + self.retry_s
        if self.fallback == "builtin" and self.builtin is not None and self.adapter is not self.builtin:
            self.active_backend = "builtin(fallback)"
            return self.builtin.predict_ee7(img.data, instr, pro), self.builtin.mapping.frame
        self.active_backend = "hold"
        return None, "base"

    def act(self, obs) -> Command:
        if self.mode != "ee":
            try:
                return super().act(obs)
            except Exception as e:  # noqa: BLE001
                self._warn_once("skill", f"[vla] skill mode error {e!r}; holding")
                return self._hold(obs)
        try:
            img = latest_image(obs, self.camera)
            if img is None:
                self.status_text = "vla: no image"
                return self._hold(obs)
            if self.executor.need_query():
                ch, self._frame = self._query(obs, img)
                if ch is None:
                    self.status_text = "vla: hold (backend unavailable)"
                    return self._hold(obs)
                self.executor.push(ch)
            a = self.executor.pop()
            if a is None:
                return self._hold(obs)
            self.status_text = f"vla[{self.active_backend}] grip={a[6]:+.1f}"
            return ee7_to_command(a, obs, getattr(self, "_frame", "base"))
        except Exception as e:  # noqa: BLE001 - never crash the sim
            self._warn_once("ee", f"[vla] ee mode error {e!r}; holding")
            return self._hold(obs)

    def close(self):
        if self.adapter is not None:
            self.adapter.close()
