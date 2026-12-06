"""``agsim-sweep``: grid x seeds parameter sweep with multiprocessing.

    agsim-sweep --cfg configs/scenarios/orchard_default.yaml --duration 300 \\
        --grid brains.harvester.type=fsm,bt \\
        --grid coordination.allocator=greedy,hungarian,auction --seeds 3 --workers 4

Without ``--grid`` the config's ``sweep:`` section is used::

    sweep: {grid: {environment.architecture: [fruiting_wall, v_trellis]}, seeds: 3, duration: 300}

Output: ``<out>/sweep_<stamp>_<name>/`` with one recorded run per (combo, seed)
(``c<k>_s<seed>/``), ``summary.json`` / ``summary.csv`` (one row per run: params,
seed, scalar metrics, run_dir, error) and the report (see ``report.py``).
Seeds are ``seed0 .. seed0+seeds-1``; each run is reproducible on its own via
``agsim-run --cfg <run>/config.yaml``.
"""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from datetime import datetime

import yaml


def parse_grid(items: list[str]) -> dict[str, list]:
    grid = {}
    for it in items or []:
        k, _, v = it.partition("=")
        grid[k.strip()] = [yaml.safe_load(x) for x in v.split(",")]
    return grid


def expand(grid: dict[str, list], seeds: list[int]) -> list[dict]:
    keys = list(grid)
    jobs = []
    for ci, combo in enumerate(itertools.product(*[grid[k] for k in keys]) if keys else [()]):
        params = dict(zip(keys, combo))
        label = ",".join(f"{'.'.join(k.split('.')[-2:])}={v}" for k, v in params.items()) or "base"
        for s in seeds:
            jobs.append({"combo": ci, "label": label, "params": params, "seed": s})
    return jobs


SCALAR_SKIP = {"per_robot", "tasks", "world_events", "brain_events", "perf"}


def flatten_metrics(m: dict) -> dict:
    out = {k: v for k, v in m.items() if k not in SCALAR_SKIP and not isinstance(v, (dict, list))}
    perf = m.get("perf") or {}
    out["wall_time_s"] = perf.get("wall_time_s")
    out["rt_factor"] = perf.get("rt_factor")
    return out


def run_job(job: dict) -> dict:
    """Run one sweep job (in a worker process). Never raises."""
    from agsim.core.config import load_config, set_dotted
    from agsim.core.sim import Simulation
    w0 = time.time()
    row = {"combo": job["combo"], "label": job["label"], "seed": job["seed"],
           **{f"param:{k}": v for k, v in job["params"].items()}}
    try:
        cfg = load_config(job["cfg_path"], job.get("overrides"))
        for k, v in job["params"].items():
            set_dotted(cfg, k, v)
        cfg.pop("sweep", None)
        cfg["seed"] = job["seed"]
        rec = cfg.setdefault("recording", {})
        rec["enabled"] = True
        rec["run_dir"] = job["run_dir"]
        if job.get("dataset"):
            rec["dataset"] = True
        sim = Simulation(cfg)
        sim.run(job["duration"])
        m = sim.metrics()
        sim.close()
        row.update(flatten_metrics(m))
        row["run_dir"] = job["run_dir"]
        row["error"] = None
    except Exception as e:  # noqa: BLE001
        row["error"] = f"{type(e).__name__}: {e}"
        row["traceback"] = traceback.format_exc()
    row["job_wall_s"] = time.time() - w0
    return row


def write_summary(sweep_dir: str, rows: list[dict], grid: dict) -> None:
    from agsim.data.recorder import to_jsonable
    rows = sorted(rows, key=lambda r: (r["combo"], r["seed"]))
    with open(os.path.join(sweep_dir, "summary.json"), "w") as f:
        json.dump(to_jsonable({"grid": grid, "rows": rows}), f, indent=2)
    cols: list[str] = []
    for r in rows:
        for k in r:
            if k not in cols and k != "traceback":
                cols.append(k)
    with open(os.path.join(sweep_dir, "summary.csv"), "w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(_csv(r.get(c)) for c in cols) + "\n")


def _csv(v) -> str:
    if v is None:
        return ""
    s = str(v)
    return '"' + s.replace('"', '""') + '"' if ("," in s or '"' in s) else s


def build_parser():
    p = argparse.ArgumentParser(prog="agsim-sweep", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cfg", required=True)
    p.add_argument("--grid", action="append", default=[], help="key=v1,v2,... (repeatable)")
    p.add_argument("--seeds", type=int, default=None, help="number of seeds (default sweep.seeds or 1)")
    p.add_argument("--seed0", type=int, default=None, help="first seed (default cfg.seed)")
    p.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) // 2)))
    p.add_argument("--duration", type=float, default=None)
    p.add_argument("--out", default=None, help="output root (default cfg.recording.out_dir or runs)")
    p.add_argument("--name", default=None)
    p.add_argument("--dataset", action="store_true", help="record imitation datasets in every run")
    p.add_argument("--no-report", action="store_true")
    p.add_argument("overrides", nargs="*", help="dotted key=value overrides applied to every run")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    from agsim.core.config import load_config
    base = load_config(args.cfg, args.overrides)
    sw = base.get("sweep") or {}
    grid = parse_grid(args.grid) if args.grid else {k: list(v) for k, v in (sw.get("grid") or {}).items()}
    n_seeds = args.seeds if args.seeds is not None else int(sw.get("seeds", 1))
    seed0 = args.seed0 if args.seed0 is not None else int(base.get("seed", 0))
    duration = args.duration if args.duration is not None else float(
        sw.get("duration", base.get("sim", {}).get("duration", 60)))
    name = args.name or base.get("name", "sweep")
    root = args.out or (base.get("recording") or {}).get("out_dir", "runs")
    sweep_dir = os.path.join(root, f"sweep_{datetime.now().strftime('%Y%m%d-%H%M%S')}_{name}")
    os.makedirs(sweep_dir, exist_ok=True)
    jobs = expand(grid, list(range(seed0, seed0 + n_seeds)))
    for j in jobs:
        j.update(cfg_path=os.path.abspath(args.cfg), overrides=list(args.overrides),
                 duration=duration, dataset=args.dataset,
                 run_dir=os.path.join(sweep_dir, f"c{j['combo']}_s{j['seed']}"))
    with open(os.path.join(sweep_dir, "sweep.yaml"), "w") as f:
        yaml.safe_dump({"cfg": os.path.abspath(args.cfg), "grid": grid, "seeds": n_seeds,
                        "seed0": seed0, "duration": duration, "overrides": list(args.overrides),
                        "combos": {j["combo"]: j["label"] for j in jobs}}, f, sort_keys=False)
    print(f"[agsim-sweep] {len(jobs)} runs ({len(jobs) // max(n_seeds, 1)} combos x {n_seeds} seeds), "
          f"{args.workers} workers, {duration:.0f} s each -> {sweep_dir}", flush=True)
    rows = []
    w0 = time.time()
    if args.workers <= 1:
        it = map(run_job, jobs)
        pool = None
    else:
        pool = mp.get_context("spawn").Pool(args.workers)
        it = pool.imap_unordered(run_job, jobs)
    try:
        for k, row in enumerate(it, 1):
            rows.append(row)
            status = "ERROR " + row["error"] if row.get("error") else \
                f"harvested={row.get('harvested')} rate={row.get('harvest_rate_per_hour', 0):.1f}/h"
            print(f"  [{k}/{len(jobs)}] {row['label']} seed={row['seed']}: {status} "
                  f"({row['job_wall_s']:.1f} s)", flush=True)
            write_summary(sweep_dir, rows, grid)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    print(f"[agsim-sweep] done in {time.time() - w0:.1f} s", flush=True)
    if not args.no_report:
        from agsim.experiments.report import make_report
        path = make_report(sweep_dir)
        print(f"[agsim-sweep] report: {path}")
    return 0 if all(not r.get("error") for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
