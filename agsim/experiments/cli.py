"""``agsim-run``: headless simulation run with live progress and a final metrics table.

    agsim-run --cfg configs/scenarios/orchard_default.yaml --duration 300 \\
              brains.harvester.type=bt coordination.allocator=auction seed=3

Positional ``key=value`` arguments are dotted config overrides (YAML-parsed values).
Writes a run directory (see agsim.data.recorder) unless ``--no-record``.
Exit code 0 on success.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

KEY_METRICS = [
    ("harvested", "{:d}"), ("harvested_good", "{:d}"), ("dropped", "{:d}"), ("damaged", "{:d}"),
    ("on_tree", "{:d}"), ("harvest_rate_per_hour", "{:.1f}"), ("pick_success_rate", "{:.3f}"),
    ("cycle_time_s", "{:.1f}"), ("detection_precision", "{:.3f}"), ("detection_recall", "{:.3f}"),
    ("belief_confirmed", "{:d}"), ("belief_duplicates", "{:d}"), ("belief_coverage", "{:.3f}"),
    ("energy_per_fruit_j", "{:.0f}"), ("distance_m", "{:.1f}"), ("idle_frac", "{:.3f}"),
    ("collisions", "{:d}"), ("robot_robot_collisions", "{:d}"),
]


def fmt(v, f="{}"):
    if v is None:
        return "-"
    try:
        return f.format(v)
    except (ValueError, TypeError):
        return str(v)


def metrics_table(m: dict) -> str:
    lines = ["", f"== metrics at t = {m['t']:.1f} s (seed {m['seed']}) =="]
    w = max(len(k) for k, _ in KEY_METRICS)
    for k, f in KEY_METRICS:
        lines.append(f"  {k:<{w}}  {fmt(m.get(k), f)}")
    pr = m.get("per_robot") or {}
    if pr:
        lines.append("")
        cols = ["picked", "pick_failed", "tasks_done", "tasks_failed", "distance_m", "energy_j",
                "battery", "idle_frac", "collisions"]
        idw = max(len(r) for r in pr) + 2
        lines.append(f"  {'robot':<{idw}}{'brain':<12}" + "".join(f"{c:>13}" for c in cols))
        for rid, d in pr.items():
            row = f"  {rid:<{idw}}{str(d.get('brain', ''))[:11]:<12}"
            for c in cols:
                v = d.get(c)
                row += f"{fmt(v, '{:.2f}' if isinstance(v, float) else '{}'):>13}"
            lines.append(row)
    perf = m.get("perf") or {}
    if perf:
        lines.append("")
        lines.append(f"  wall {perf.get('wall_time_s', 0):.1f} s, real-time factor "
                     f"{perf.get('rt_factor', 0):.1f}x")
        for k, v in (perf.get("profile_ms") or {}).items():
            lines.append(f"    {k:<14} {v.get('ms', 0):.3f} ms/step")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="agsim-run", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cfg", required=True, help="scenario YAML")
    p.add_argument("--duration", type=float, default=None, help="sim seconds (default cfg.sim.duration)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--name", default=None, help="run name (default cfg.name)")
    p.add_argument("--out", default=None, help="output root dir; implies recording (default cfg.recording.out_dir)")
    p.add_argument("--run-dir", default=None, help="exact run directory")
    p.add_argument("--no-record", action="store_true")
    p.add_argument("--dataset", action="store_true", help="record imitation dataset")
    p.add_argument("--profile", action="store_true", help="per-phase timing (agsim.perf.Profiler)")
    p.add_argument("--progress", type=float, default=10.0, help="print every N sim seconds (0=off)")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--json", default=None, help="also write final metrics to this file")
    p.add_argument("overrides", nargs="*", help="dotted key=value config overrides")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    from agsim.core.config import load_config
    from agsim.core.sim import Simulation
    cfg = load_config(args.cfg, args.overrides)
    rec = cfg.setdefault("recording", {})
    if args.no_record:
        rec["enabled"] = False
    if args.out:
        rec["out_dir"] = args.out
        rec["enabled"] = not args.no_record
    if args.run_dir:
        rec["run_dir"] = args.run_dir
        rec["enabled"] = True
    if args.name:
        cfg["name"] = args.name
    if args.dataset:
        rec["dataset"] = True
    if args.profile:
        cfg.setdefault("sim", {})["profile"] = True
    if args.seed is not None:
        cfg["seed"] = args.seed
    duration = args.duration if args.duration is not None else float(cfg.get("sim", {}).get("duration", 60))
    t_build = time.perf_counter()
    sim = Simulation(cfg)
    if not args.quiet:
        print(f"[agsim-run] {cfg.get('name', 'run')}: {len(sim.robots)} robots, "
              f"{sim.env.fruits.n} fruit, dt={sim.dt}, seed={sim.seed}, "
              f"built in {time.perf_counter() - t_build:.1f} s")
        for w in sim.info.get("warnings", []):
            print(f"[agsim-run] warning: {w}")
    w0 = time.perf_counter()
    nxt = [args.progress]

    def progress(s):
        if args.quiet or args.progress <= 0 or s.t + 1e-9 < nxt[0]:
            return True
        nxt[0] += args.progress
        m = s.metrics()
        el = time.perf_counter() - w0
        print(f"  t={s.t:7.1f}s  x{s.t / el if el else 0:5.1f} RT  harvested={m['harvested']:5d} "
              f"dropped={m['dropped']:4d}  rate={m['harvest_rate_per_hour']:7.1f}/h  "
              f"belief={m['belief_confirmed']:5d} recall={m['detection_recall']:.2f}  "
              f"idle={m['idle_frac']:.2f}", flush=True)
        return True

    try:
        sim.run(duration, callback=progress)
    except KeyboardInterrupt:
        print("\n[agsim-run] interrupted; finalising run")
    m = sim.metrics()
    out = sim.close()
    if not args.quiet:
        print(metrics_table(m))
        if out:
            print(f"\n[agsim-run] run directory: {out}")
    if args.json:
        from agsim.data.recorder import to_jsonable
        with open(args.json, "w") as f:
            json.dump(to_jsonable(m), f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
