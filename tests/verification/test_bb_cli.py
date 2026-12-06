"""Black-box CLI tests for ``agsim-run`` and ``agsim-sweep`` (independent auditor).

Spec: docs/teams/runtime.md §4 (run directory contents) and §5 (CLIs), and
the CLIs' --help text:
* run dir: config.yaml (resolved), meta.json (seed, ...), events.jsonl,
  timeseries.npz (robots (T,R,17), fleet (T,9) + field names),
  timeseries_robots.csv, timeseries_fleet.csv, metrics.json; ``--json`` also
  writes the final metrics; positional key=value overrides; exit code 0.
* sweep: <out>/sweep_<stamp>_<name>/ with c<k>_s<seed>/ runs, summary.json /
  summary.csv (one row per run: params, seed, scalar metrics, run_dir, error)
  and the report; each run reproducible via ``agsim-run --cfg <run>/config.yaml``.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
import yaml

pytestmark = pytest.mark.verification

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SMALL = os.path.join(ROOT, "configs", "scenarios", "small_test.yaml")
BIN = os.path.dirname(sys.executable)


def _exe(name):
    p = os.path.join(BIN, name)
    return [p] if os.path.exists(p) else [shutil.which(name) or name]


def _run(cmd, cwd, timeout=300):
    env = dict(os.environ)
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        env.pop(k, None)
    return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)


def _scalar(m):
    return {k: v for k, v in m.items() if k != "perf" and not isinstance(v, (dict, list))}


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cli")
    rd = tmp / "myrun"
    mj = tmp / "m.json"
    p = _run(_exe("agsim-run") + ["--cfg", SMALL, "--duration", "20", "--seed", "7", "--run-dir", str(rd),
                                  "--quiet", "--progress", "0", "--json", str(mj),
                                  "coordination.allocator=greedy"], cwd=str(tmp))
    assert p.returncode == 0, p.stderr[-3000:]
    return rd, mj


def test_run_dir_has_documented_files(run_dir):
    rd, _ = run_dir
    for f in ("config.yaml", "meta.json", "events.jsonl", "timeseries.npz", "timeseries_robots.csv",
              "timeseries_fleet.csv", "metrics.json"):
        assert (rd / f).is_file(), f


def test_config_is_resolved_with_overrides(run_dir):
    rd, _ = run_dir
    cfg = yaml.safe_load((rd / "config.yaml").read_text())
    assert "extends" not in cfg                       # resolved
    assert cfg["environment"]["rows"] == 2            # from small_test
    assert cfg["sim"]["dt"] == 0.01                   # from orchard_default (parent)
    assert cfg["coordination"]["allocator"] == "greedy"  # CLI override
    meta = json.loads((rd / "meta.json").read_text())
    assert meta.get("seed") == 7


def test_metrics_json_and_json_flag_agree(run_dir):
    rd, mj = run_dir
    a = json.loads((rd / "metrics.json").read_text())
    b = json.loads(mj.read_text())
    assert _scalar(a) == _scalar(b)
    assert a["t"] == pytest.approx(20.0)
    assert a["seed"] == 7
    assert a["fruit_total"] == a["on_tree"] + a["harvested"] + a["dropped"] + a["held"]


def test_timeseries_shapes(run_dir):
    rd, _ = run_dir
    z = np.load(rd / "timeseries.npz", allow_pickle=True)
    R = z["robots"]
    F = z["fleet"]
    cfg = yaml.safe_load((rd / "config.yaml").read_text())
    n_rob = sum(int(e.get("count", 1)) for e in cfg["fleet"])
    assert R.ndim == 3 and R.shape[1] == n_rob and R.shape[2] == 17
    assert F.ndim == 2 and F.shape[1] == 9
    assert R.shape[0] == F.shape[0]
    hz = cfg["recording"]["timeseries_hz"]
    assert abs(R.shape[0] - 20 * hz) <= 2
    assert np.all(np.isfinite(R.astype(float)))
    # CSVs hold the same number of rows
    with open(rd / "timeseries_fleet.csv") as fh:
        rows = list(csv.reader(fh))
    assert len(rows) - 1 == F.shape[0]
    with open(rd / "timeseries_robots.csv") as fh:
        rows = list(csv.reader(fh))
    assert len(rows) - 1 == R.shape[0] * R.shape[1]


def test_events_jsonl_well_formed(run_dir):
    rd, _ = run_dir
    ev = [json.loads(l) for l in (rd / "events.jsonl").read_text().splitlines() if l.strip()]
    assert ev, "a 20 s small_test run produces events (tasks, collisions, ...)"
    srcs = {e.get("src") for e in ev}
    assert srcs <= {"brain", "world", "coord", "sim"}, srcs
    ts = [e["t"] for e in ev if "t" in e]
    assert all(0.0 <= t <= 20.0 + 1e-6 for t in ts)


def test_run_reproducible_from_its_config(run_dir, tmp_path):
    rd, _ = run_dir
    rd2 = tmp_path / "again"
    p = _run(_exe("agsim-run") + ["--cfg", str(rd / "config.yaml"), "--duration", "20", "--seed", "7",
                                  "--run-dir", str(rd2), "--quiet", "--progress", "0"], cwd=str(tmp_path))
    assert p.returncode == 0, p.stderr[-3000:]
    a = json.loads((rd / "metrics.json").read_text())
    b = json.loads((rd2 / "metrics.json").read_text())
    assert _scalar(a) == _scalar(b)


@pytest.fixture(scope="module")
def sweep(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sweep")
    p = _run(_exe("agsim-sweep") + ["--cfg", SMALL, "--grid", "coordination.allocator=greedy,hungarian",
                                    "--seeds", "1", "--seed0", "3", "--workers", "2", "--duration", "8",
                                    "--out", str(tmp), "--name", "audit"], cwd=str(tmp), timeout=400)
    assert p.returncode == 0, p.stderr[-3000:]
    dirs = glob.glob(str(tmp / "sweep_*_audit"))
    assert len(dirs) == 1, os.listdir(tmp)
    return dirs[0]


def test_sweep_layout_and_summary(sweep):
    for c in ("c0_s3", "c1_s3"):
        d = os.path.join(sweep, c)
        assert os.path.isdir(d), os.listdir(sweep)
        assert os.path.isfile(os.path.join(d, "metrics.json"))
        assert os.path.isfile(os.path.join(d, "config.yaml"))
    for f in ("summary.json", "summary.csv"):
        assert os.path.isfile(os.path.join(sweep, f))
    assert glob.glob(os.path.join(sweep, "report*")), os.listdir(sweep)
    summ = json.load(open(os.path.join(sweep, "summary.json")))
    rows = summ if isinstance(summ, list) else summ.get("rows", summ.get("runs"))
    assert isinstance(rows, list) and len(rows) == 2
    allocs = set()
    for r in rows:
        assert r.get("seed") == 3
        assert not r.get("error"), r.get("error")
        params = dict(r.get("params", {}))
        params.update({k.split(":", 1)[1]: v for k, v in r.items() if k.startswith("param:")})
        assert "coordination.allocator" in params, r.keys()
        allocs.add(params["coordination.allocator"])
        assert "harvested" in r or "harvested" in r.get("metrics", {})
    assert allocs == {"greedy", "hungarian"}
    with open(os.path.join(sweep, "summary.csv")) as fh:
        assert len(list(csv.DictReader(fh))) == 2
    # each run's config carries its grid value
    got = {yaml.safe_load(open(os.path.join(sweep, c, "config.yaml")))["coordination"]["allocator"]
           for c in ("c0_s3", "c1_s3")}
    assert got == {"greedy", "hungarian"}


def test_sweep_run_reproducible_with_agsim_run(sweep, tmp_path):
    src = os.path.join(sweep, "c1_s3")
    rd = tmp_path / "rep"
    p = _run(_exe("agsim-run") + ["--cfg", os.path.join(src, "config.yaml"), "--duration", "8",
                                  "--run-dir", str(rd), "--quiet", "--progress", "0"], cwd=str(tmp_path))
    assert p.returncode == 0, p.stderr[-3000:]
    a = json.load(open(os.path.join(src, "metrics.json")))
    b = json.loads((rd / "metrics.json").read_text())
    assert _scalar(a) == _scalar(b)
