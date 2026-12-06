"""Recorder round trip (write -> load equality), dataset format, CLI & sweep end-to-end on fakes."""
import json
import os

import numpy as np
import yaml

import runtime_fakes as F
from agsim.core.sim import Simulation
from agsim.data import dataset as ds
from agsim.data.loader import list_runs, load_run
from agsim.data.recorder import FLEET_FIELDS, ROBOT_FIELDS, to_jsonable


def test_recorder_round_trip(tmp_path):
    cfg = F.fake_cfg(recording={"enabled": True, "out_dir": str(tmp_path), "timeseries_hz": 2,
                                "dataset": True, "dataset_hz": 2, "record_images": True})
    sim = Simulation(cfg)
    rows = []
    sim.run(30.0)
    m = to_jsonable(sim.metrics())
    rec = sim.recorder
    R = np.stack(rec._rows_r)
    n_ev = len(rec._events_f.name) and None
    out = sim.close()
    run = load_run(out)
    # metrics, config, meta
    m.pop("perf"); run.metrics.pop("perf")
    assert run.metrics == m
    assert run.config["seed"] == sim.seed and run.config["name"] == "fake_small"
    assert run.meta["seed"] == sim.seed and run.meta["steps"] == sim.step_count
    # timeseries: exact arrays, 2 Hz over 30 s (t=0.05 first tick .. 30.0)
    ts = run.timeseries
    assert np.array_equal(ts["robots"], R)
    assert ts["robot_fields"] == list(ROBOT_FIELDS) and ts["fleet_fields"] == list(FLEET_FIELDS)
    assert abs(len(ts["t"]) - 2 * 30) <= 1
    assert ts["robot_ids"] == [r.id for r in sim.robots]
    assert run.fleet_series("harvested")[-1] <= m["harvested"]
    # CSV matches npz
    csv = np.genfromtxt(os.path.join(out, "timeseries_fleet.csv"), delimiter=",", names=True)
    assert np.allclose(csv["harvested"], run.fleet_series("harvested"))
    # events: every brain fruit_picked event recorded
    assert len(run.events_of("fruit_picked")) == m["picks_reported"]
    assert all("t" in e and "src" in e for e in run.events)
    # dataset
    d = run.dataset["ground_0"]
    assert d["obs"].shape[1] == ds.D_OBS and d["act"].shape[1] == ds.D_ACT
    assert d["obs"].shape[0] == d["act"].shape[0] == d["t"].shape[0] == d["images"].shape[0]
    assert d["images"].shape[1:] == (64, 64, 3) and d["obs_fields"] == list(ds.OBS_FIELDS)
    assert np.all(np.diff(d["t"]) >= 0.5 - 1e-9)        # dataset_hz = 2
    assert list_runs(str(tmp_path)) == [out]


def test_reset_starts_new_run_dir(tmp_path):
    sim = Simulation(F.fake_cfg(recording={"enabled": True, "out_dir": str(tmp_path)}))
    sim.run(2.0)
    d1 = sim.recorder.run_dir
    sim.reset()
    sim.run(2.0)
    d2 = sim.close()
    assert d1 != d2 and os.path.exists(os.path.join(d1, "timeseries.npz"))
    assert os.path.exists(os.path.join(d2, "metrics.json"))


def test_action_codec_round_trip():
    from agsim.core.types import Twist
    from agsim.robots.base import Command
    c = Command(twist=Twist(0.5, 0, 0.1, 0, 0, -0.3), ee_target=np.array([1.0, 2, 3]), tool="pull",
                pull_dir=np.array([0, 0, -1.0]), pull_force=12.0, twist_torque=0.4, target_fruit=5)
    a = ds.command_to_action(c)
    c2 = ds.action_to_command(a)
    assert np.allclose(ds.command_to_action(c2)[:20], a[:20]) and c2.tool == "pull"
    assert ds.action_to_command(ds.command_to_action(Command())).ee_target is None


def _write_cfg(tmp_path, **over):
    p = tmp_path / "fake.yaml"
    with open(p, "w") as f:
        yaml.safe_dump(F.fake_cfg(**over), f)
    return str(p)


def test_cli_run(tmp_path, capsys):
    from agsim.experiments.cli import main
    cfgp = _write_cfg(tmp_path)
    js = tmp_path / "m.json"
    rc = main(["--cfg", cfgp, "--duration", "10", "--out", str(tmp_path / "runs"), "--progress", "5",
               "--json", str(js), "seed=3", "coordination.allocator=greedy"])
    out = capsys.readouterr().out
    assert rc == 0 and "harvest_rate_per_hour" in out and "run directory" in out
    m = json.load(open(js))
    assert m["seed"] == 3 and m["t"] == 10.0
    run = load_run(list_runs(str(tmp_path / "runs"))[0])
    assert run.config["coordination"]["allocator"] == "greedy"


def test_sweep_and_report(tmp_path):
    from agsim.experiments.sweep import main
    cfgp = _write_cfg(tmp_path)
    rc = main(["--cfg", cfgp, "--duration", "15", "--seeds", "2", "--workers", "2",
               "--out", str(tmp_path), "--grid", "coordination.allocator=greedy,auction"])
    assert rc == 0
    sd = [d for d in os.listdir(tmp_path) if d.startswith("sweep_")][0]
    sd = os.path.join(tmp_path, sd)
    summ = json.load(open(os.path.join(sd, "summary.json")))
    assert len(summ["rows"]) == 4 and not any(r["error"] for r in summ["rows"])
    labels = {r["label"] for r in summ["rows"]}
    assert labels == {"coordination.allocator=greedy", "coordination.allocator=auction"}
    # same (combo, seed) reproduces the sequential run exactly
    r0 = next(r for r in summ["rows"] if r["combo"] == 0 and r["seed"] == 7)
    sim = Simulation(load_run(r0["run_dir"]).config)
    sim.run(15.0)
    assert sim.metrics()["harvested"] == r0["harvested"]
    assert sim.metrics()["belief_confirmed"] == r0["belief_confirmed"]
    rep = open(os.path.join(sd, "report.md")).read()
    assert "coordination.allocator=greedy" in rep and "± " in rep
    assert os.path.exists(os.path.join(sd, "plots", "overview.png"))
    assert os.path.exists(os.path.join(sd, "report.csv"))
