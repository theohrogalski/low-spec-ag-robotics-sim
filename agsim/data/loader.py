"""Read recorded runs back (pandas-free).  OWNER: runtime.

    run = load_run("runs/20261205-120000_orchard_default_s42")
    run.metrics["harvested"], run.config, run.meta, run.events (list[dict])
    run.timeseries["t"], run.robot_series("scout_0", "battery"), run.fleet_series("harvested")
    run.dataset["harvester_0"]["obs"]          # if recorded
    runs = list_runs("runs")                   # run dirs (have meta.json), sorted
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field

import numpy as np
import yaml


@dataclass
class RunData:
    path: str
    config: dict
    meta: dict
    metrics: dict
    events: list[dict]
    timeseries: dict = field(default_factory=dict)
    dataset: dict = field(default_factory=dict)
    traces: list[dict] = field(default_factory=list)

    def robot_series(self, robot_id: str, fieldname: str) -> np.ndarray:
        ts = self.timeseries
        i = list(ts["robot_ids"]).index(robot_id)
        j = list(ts["robot_fields"]).index(fieldname)
        return ts["robots"][:, i, j]

    def fleet_series(self, fieldname: str) -> np.ndarray:
        ts = self.timeseries
        return ts["fleet"][:, list(ts["fleet_fields"]).index(fieldname)]

    def events_of(self, type_: str) -> list[dict]:
        return [e for e in self.events if e.get("type") == type_]


def _jsonl(path):
    out = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
    return out


def load_run(path: str, dataset: bool = True) -> RunData:
    def j(name, default):
        p = os.path.join(path, name)
        if not os.path.exists(p):
            return default
        with open(p) as f:
            return json.load(f)
    cfgp = os.path.join(path, "config.yaml")
    config = {}
    if os.path.exists(cfgp):
        with open(cfgp) as f:
            config = yaml.safe_load(f) or {}
    ts = {}
    tsp = os.path.join(path, "timeseries.npz")
    if os.path.exists(tsp):
        with np.load(tsp) as z:
            ts = {k: z[k] for k in z.files}
            for k in ("robot_fields", "robot_ids", "fleet_fields"):
                if k in ts:
                    ts[k] = [str(x) for x in ts[k]]
    dsd = {}
    if dataset:
        for p in sorted(glob.glob(os.path.join(path, "dataset", "*.npz"))):
            with np.load(p) as z:
                d = {k: z[k] for k in z.files}
            for k in ("obs_fields", "act_fields", "task_kinds"):
                if k in d:
                    d[k] = [str(x) for x in d[k]]
            for k in ("instruction", "robot_id", "robot_kind", "brain"):
                if k in d:
                    d[k] = str(d[k])
            dsd[os.path.splitext(os.path.basename(p))[0]] = d
    return RunData(path=path, config=config, meta=j("meta.json", {}), metrics=j("metrics.json", {}),
                   events=_jsonl(os.path.join(path, "events.jsonl")), timeseries=ts, dataset=dsd,
                   traces=_jsonl(os.path.join(path, "llm_traces.jsonl")))


def list_runs(root: str = "runs") -> list[str]:
    return sorted(os.path.dirname(p) for p in glob.glob(os.path.join(root, "**", "meta.json"),
                                                         recursive=True))
