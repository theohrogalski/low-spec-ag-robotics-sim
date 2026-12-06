"""Run recorder (registry ``recorder``: ``default``, ``null``).  OWNER: runtime.

Run directory ``<out_dir>/<YYYYmmdd-HHMMSS>_<name>_s<seed>/`` (or ``run_dir`` if
given, e.g. by agsim-sweep) containing:

  config.yaml            fully resolved config (incl. seed)
  meta.json              agsim version, seed, start/end time, wall time, host
                         (platform, python, numpy, cpu count), sim.info warnings,
                         robot list
  events.jsonl           one JSON object per event (brain, world, coord, sim),
                         streamed during the run; keys t, src, type, robot_id, ...
  timeseries.npz         robots (T,R,F) float64 + robot_fields, robot_ids;
                         fleet (T,G) + fleet_fields; sampled at timeseries_hz
  timeseries_robots.csv  long format: t,robot_id,<robot_fields...>
  timeseries_fleet.csv   t,<fleet_fields...>
  metrics.json           final ``sim.metrics()``
  dataset/<rid>.npz      (``dataset: true``) see agsim.data.dataset
  llm_traces.jsonl       new ``brain.trace`` entries (any brain with a trace) with
                         robot_id, if ``record_traces`` (default true)

cfg (``recording`` section): enabled, out_dir ('runs'), name (cfg.name),
run_dir, timeseries_hz (5), dataset (false), dataset_hz (0 = every brain tick),
record_images (false), image_size (64), image_sensor (first ImageMsg), record_traces (true).
"""
from __future__ import annotations

import json
import os
import platform
import time
from datetime import datetime

import numpy as np
import yaml

from agsim.core.registry import register
from agsim.data import dataset as ds

ROBOT_FIELDS = ("x", "y", "z", "roll", "pitch", "yaw", "est_x", "est_y", "est_z", "est_yaw",
                "battery", "payload", "energy_j", "distance_m", "collided", "n_tasks", "held_fruit")
FLEET_FIELDS = ("harvested", "in_bin", "damaged", "dropped", "on_tree", "held",
                "belief_tracks", "belief_confirmed", "open_tasks")


def to_jsonable(o):
    """Recursively convert numpy / dataclass / set values to JSON types."""
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if o is None or isinstance(o, (str, int, bool)):
        return o
    if hasattr(o, "__dataclass_fields__"):
        return {k: to_jsonable(getattr(o, k)) for k in o.__dataclass_fields__}
    return str(o)


class Recorder:
    """Interface used by Simulation."""

    run_dir: str | None = None

    def __init__(self, cfg: dict | None = None):
        self.cfg = dict(cfg or {})

    def begin(self, sim) -> None: ...
    def on_step(self, sim) -> None: ...
    def on_events(self, events: list[dict]) -> None: ...
    def on_act(self, sim, robot_id, obs, cmd) -> None: ...
    def close(self, sim): return self.run_dir


@register("recorder", "null")
class NullRecorder(Recorder):
    pass


@register("recorder", "default")
class DefaultRecorder(Recorder):
    def __init__(self, cfg: dict | None = None):
        super().__init__(cfg)
        self.hz = float(self.cfg.get("timeseries_hz", 5.0))
        self.dataset = bool(self.cfg.get("dataset", False))
        self.dataset_hz = float(self.cfg.get("dataset_hz", 0) or 0)
        self.record_images = bool(self.cfg.get("record_images", False))
        self.image_size = int(self.cfg.get("image_size", 64))
        self.image_sensor = self.cfg.get("image_sensor")
        self.record_traces = bool(self.cfg.get("record_traces", True))
        self.run_dir = None
        self._events_f = None
        self._traces_f = None
        self._closed = True
        self._rows_t: list[float] = []

    # ------------------------------------------------------------ lifecycle
    def _make_dir(self, sim) -> str:
        if self.cfg.get("run_dir"):
            d = self.cfg["run_dir"]
        else:
            name = self.cfg.get("name") or sim.cfg.get("name", "run")
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            base = os.path.join(self.cfg.get("out_dir", "runs"), f"{stamp}_{name}_s{sim.seed}")
            d, k = base, 1
            while os.path.exists(d):
                k += 1
                d = f"{base}_{k}"
        os.makedirs(d, exist_ok=True)
        return d

    def begin(self, sim) -> None:
        if not self._closed and self._rows_t:     # reset() after a recorded episode
            self.close(sim)
            if not self.cfg.get("run_dir"):
                self.run_dir = None
        if self.run_dir is None:
            self.run_dir = self._make_dir(sim)
        self._closed = False
        self._wall0 = time.time()
        self._next_t = 0.0
        self._period = 1.0 / self.hz if self.hz > 0 else float("inf")
        self._rows_t: list[float] = []
        self._rows_r: list[np.ndarray] = []
        self._rows_f: list[np.ndarray] = []
        self._robot_ids = [r.id for r in sim.robots]
        self._ds = {rid: {"t": [], "obs": [], "act": [], "task": [], "img": [], "next": 0.0}
                    for rid in self._robot_ids}
        self._trace_n = {rid: 0 for rid in self._robot_ids}
        with open(os.path.join(self.run_dir, "config.yaml"), "w") as f:
            yaml.safe_dump(to_jsonable(sim.cfg), f, sort_keys=False)
        self._meta = {
            "agsim_version": _version(), "name": sim.cfg.get("name", "run"), "seed": sim.seed,
            "dt": sim.dt, "start_time": datetime.now().isoformat(timespec="seconds"),
            "host": {"platform": platform.platform(), "machine": platform.machine(),
                     "python": platform.python_version(), "numpy": np.__version__,
                     "cpu_count": os.cpu_count(), "node": platform.node()},
            "robots": [{"id": r.id, "kind": r.kind, "index": r.index,
                        "brain": getattr(type(sim.brains[r.id]), "_registry_name", "")}
                       for r in sim.robots],
            "info": to_jsonable(sim.info),
        }
        self._write_meta()
        self._open_files_reset()

    def _open_files_reset(self):
        for f in (self._events_f, self._traces_f):
            if f is not None:
                f.close()
        self._events_f = open(os.path.join(self.run_dir, "events.jsonl"), "w")
        self._traces_f = None

    def _write_meta(self):
        with open(os.path.join(self.run_dir, "meta.json"), "w") as f:
            json.dump(to_jsonable(self._meta), f, indent=2)

    # ------------------------------------------------------------ hooks
    def on_step(self, sim) -> None:
        t = sim.t
        if t + 1e-9 < self._next_t:
            return
        self._next_t += self._period
        if self._next_t < t:
            self._next_t = t + self._period
        R = np.zeros((len(sim.robots), len(ROBOT_FIELDS)))
        for i, r in enumerate(sim.robots):
            st = r.state
            p = st.pose
            pe = sim._est[r.id].pose(r)
            R[i] = (p.x, p.y, p.z, p.roll, p.pitch, p.yaw, pe.x, pe.y, pe.z, pe.yaw,
                    st.battery, st.payload, st.energy_used_j, st.distance_travelled,
                    float(st.collided), len(sim.task_queues.get(r.id) or []), st.held_fruit)
        hs = sim.env.harvest_summary()
        tl = getattr(sim.coordinator, "tasks", {})
        n_open = sum(1 for tk in tl.values() if tk.status == "open") if isinstance(tl, dict) else 0
        F = np.array([hs["in_bin"] + hs["damaged"], hs["in_bin"], hs["damaged"], hs["dropped"],
                      hs["on_tree"], hs["held"], sim.belief.m,
                      int(sim.belief.confirmed_mask().sum()), n_open], float)
        self._rows_t.append(t)
        self._rows_r.append(R)
        self._rows_f.append(F)
        if self.record_traces:
            for rid, b in sim.brains.items():
                tr = getattr(b, "trace", None)
                if not tr:
                    continue
                n0 = self._trace_n.get(rid, 0)
                if len(tr) < n0:     # brain swapped / trace truncated
                    n0 = 0
                if len(tr) > n0:
                    if self._traces_f is None:
                        self._traces_f = open(os.path.join(self.run_dir, "llm_traces.jsonl"), "a")
                    for e in tr[n0:]:
                        self._traces_f.write(json.dumps(to_jsonable({"t": t, "robot_id": rid,
                                                                     "entry": e})) + "\n")
                    self._trace_n[rid] = len(tr)

    def on_events(self, events: list[dict]) -> None:
        if self._events_f is None:
            return
        for e in events:
            self._events_f.write(json.dumps(to_jsonable(e)) + "\n")

    def on_act(self, sim, robot_id, obs, cmd) -> None:
        if not self.dataset:
            return
        d = self._ds.get(robot_id)
        if d is None:
            return
        if self.dataset_hz > 0:
            if obs.t + 1e-9 < d["next"]:
                return
            d["next"] = obs.t + 1.0 / self.dataset_hz
        d["t"].append(obs.t)
        d["obs"].append(ds.obs_features(obs))
        d["act"].append(ds.command_to_action(cmd))
        d["task"].append(ds.task_kind_index(obs))
        if self.record_images:
            img = None
            for name, m in obs.sensors.items():
                if type(m).__name__ == "ImageMsg" and (self.image_sensor in (None, name)):
                    img = ds.downsample_image(m.data, self.image_size)
                    break
            if img is None:
                img = np.zeros((self.image_size, self.image_size, 3), np.uint8)
            d["img"].append(img)
        if "instruction" not in d:
            d["instruction"] = obs.instruction

    # ------------------------------------------------------------ finish
    def close(self, sim, final_metrics: bool = True):
        if self._closed:
            return self.run_dir
        self._closed = True
        rd = self.run_dir
        T = len(self._rows_t)
        t = np.asarray(self._rows_t)
        R = np.stack(self._rows_r) if T else np.zeros((0, len(self._robot_ids), len(ROBOT_FIELDS)))
        F = np.stack(self._rows_f) if T else np.zeros((0, len(FLEET_FIELDS)))
        np.savez_compressed(os.path.join(rd, "timeseries.npz"), t=t, robots=R,
                            robot_fields=np.array(ROBOT_FIELDS), robot_ids=np.array(self._robot_ids),
                            fleet=F, fleet_fields=np.array(FLEET_FIELDS))
        with open(os.path.join(rd, "timeseries_robots.csv"), "w") as f:
            f.write("t,robot_id," + ",".join(ROBOT_FIELDS) + "\n")
            for k in range(T):
                for i, rid in enumerate(self._robot_ids):
                    f.write(f"{t[k]:.6g},{rid}," + ",".join(f"{v:.9g}" for v in R[k, i]) + "\n")
        with open(os.path.join(rd, "timeseries_fleet.csv"), "w") as f:
            f.write("t," + ",".join(FLEET_FIELDS) + "\n")
            for k in range(T):
                f.write(f"{t[k]:.6g}," + ",".join(f"{v:.9g}" for v in F[k]) + "\n")
        if final_metrics:
            with open(os.path.join(rd, "metrics.json"), "w") as f:
                json.dump(to_jsonable(sim.metrics()), f, indent=2)
        if self.dataset:
            os.makedirs(os.path.join(rd, "dataset"), exist_ok=True)
            for rid, d in self._ds.items():
                if not d["t"]:
                    continue
                r = sim.robot_by_id.get(rid)
                arrs = dict(t=np.asarray(d["t"]), obs=np.stack(d["obs"]), act=np.stack(d["act"]),
                            task_kind=np.asarray(d["task"], np.int8),
                            obs_fields=np.array(ds.OBS_FIELDS), act_fields=np.array(ds.ACT_FIELDS),
                            task_kinds=np.array(ds.TASK_KINDS),
                            instruction=np.array(d.get("instruction", "")), robot_id=np.array(rid),
                            robot_kind=np.array(r.kind if r else ""),
                            brain=np.array(getattr(type(sim.brains.get(rid)), "_registry_name", "")))
                if d["img"]:
                    arrs["images"] = np.stack(d["img"])
                np.savez_compressed(os.path.join(rd, "dataset", f"{rid}.npz"), **arrs)
        for fattr in ("_events_f", "_traces_f"):
            f = getattr(self, fattr)
            if f is not None:
                f.close()
                setattr(self, fattr, None)
        self._meta.update({"end_time": datetime.now().isoformat(timespec="seconds"),
                           "wall_time_s": time.time() - self._wall0, "sim_time_s": sim.t,
                           "steps": sim.step_count, "info": to_jsonable(sim.info)})
        self._write_meta()
        return rd


def _version() -> str:
    try:
        import agsim
        return agsim.__version__
    except Exception:  # noqa: BLE001
        return "unknown"
