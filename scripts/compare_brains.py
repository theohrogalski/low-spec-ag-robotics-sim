#!/usr/bin/env python
"""Brain comparison on one scenario with the agsim-sweep machinery (``agsim.experiments.sweep``):
same robots, same seeds, only ``brains.harvester`` changes (picker drone + ground arm in
small_test; the scout keeps its fsm brain).

    python scripts/compare_brains.py --cfg configs/scenarios/small_test.yaml --duration 180 --seeds 2 --workers 2
    python scripts/compare_brains.py --only fsm,llm_mock          # subset
    python scripts/compare_brains.py --from runs/sweep_..._brains  # re-plot an existing sweep

Per run it records the sweep's scalar metrics plus brain compute time (ms per ``act`` of the
compared brains) and, for LLM brains / deciders, ``agsim.control.llm.bench.collect_llm_metrics``.
Output: the sweep dir (summary.csv/json + report) and docs/results/brains_comparison.md + PNGs.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

INSTR = "pick the ripest apple on the left tree"
CAM = {"camera": {"render_images": True, "rate_hz": 2.0}}

# label -> (description, brain cfg for brains.harvester, extra dotted overrides)
BRAINS = {
    "fsm": ("classical FSM decider + classical skills", {"type": "fsm"}, {}),
    "llm_mock": ("agentic LLM brain, mock backend (deterministic offline policy)",
                 {"type": "llm", "backend": "mock", "decision_period": 2.0}, {}),
    "rl": ("FSM + PPO detachment pull (learned pull direction/force; classical approach+grasp)",
           {"type": "rl"}, {}),
    "diffusion": ("FSM + Diffusion Policy detachment pull (classical approach+grasp)", {"type": "diffusion"}, {}),
    "rl_full": ("FSM + PPO controlling the whole pick (servo, grasp, detach)",
                {"type": "rl", "rl_phases": ["servo", "grasp", "detach"]}, {}),
    "diffusion_full": ("FSM + Diffusion Policy controlling the whole pick (servo, grasp, detach)",
                       {"type": "diffusion", "rl_phases": ["servo", "grasp", "detach"]}, {}),
    "vla": ("TinyVLA skill mode, instruction-driven, rendered camera",
            {"type": "vla", "instruction": INSTR}, {"fleet.1.sensors": CAM, "fleet.2.sensors": CAM}),
    "hybrid_llm": ("hybrid: LLM decider (mock) + classical executive",
                   {"type": "hybrid", "decider": {"type": "llm", "backend": "mock", "decision_period": 2.0}}, {}),
    "hybrid_vla": ("hybrid: TinyVLA decider + classical executive",
                   {"type": "hybrid", "decider": {"type": "vla", "instruction": INSTR}},
                   {"fleet.1.sensors": CAM, "fleet.2.sensors": CAM}),
}


def run_one(job: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import warnings
    warnings.simplefilter("ignore")
    import agsim  # noqa: F401
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    from agsim.control.llm.bench import collect_llm_metrics
    from agsim.core.config import load_config, set_dotted
    from agsim.core.sim import Simulation
    from agsim.experiments.sweep import flatten_metrics
    row = {"combo": job["combo"], "label": job["label"], "seed": job["seed"]}
    w0 = time.time()
    try:
        cfg = load_config(job["cfg_path"])
        cfg["brains"]["harvester"] = {**job["brain"], "control_hz": 20}
        for k, v in job["extra"].items():
            set_dotted(cfg, k, v)
        cfg.pop("sweep", None)
        cfg["seed"] = job["seed"]
        cfg["recording"] = {"enabled": True, "run_dir": job["run_dir"]}
        sim = Simulation(cfg)
        timed = {}
        for rid, b in sim.brains.items():
            if sim._entries[rid].get("brain") != "harvester":
                continue
            acc = timed.setdefault(rid, [0.0, 0])
            orig = b.act

            def act(obs, _o=orig, _a=acc):
                t = time.perf_counter()
                c = _o(obs)
                _a[0] += time.perf_counter() - t
                _a[1] += 1
                return c
            b.act = act
        sim.run(job["duration"])
        m = sim.metrics()
        row.update(flatten_metrics(m))
        row["brain_ms_per_act"] = 1e3 * sum(a[0] for a in timed.values()) / max(1, sum(a[1] for a in timed.values()))
        row["per_robot"] = {rid: {k: v for k, v in pr.items() if k in ("picked", "pick_failed", "lost", "brain",
                                                                         "tasks_done", "tasks_failed")}
                            for rid, pr in (m.get("per_robot") or {}).items()}
        llm = collect_llm_metrics(sim).get("llm", {})
        if llm:
            g = next(iter(llm.values()))
            row.update({"llm_backend": next(iter(llm)), "llm_decisions": g["decisions"],
                        "llm_tool_calls": g["tool_calls"], "llm_malformed_rate": g["malformed_rate"],
                        "llm_rejections": g["validator_rejections"], "llm_fallbacks": g["fallbacks"],
                        "llm_latency_mean_s": g["latency_mean_s"]})
        sim.close()
        row["run_dir"] = job["run_dir"]
        row["error"] = None
    except Exception as e:  # noqa: BLE001
        row["error"] = f"{type(e).__name__}: {e}"
        row["traceback"] = traceback.format_exc()
    row["job_wall_s"] = time.time() - w0
    return row


# ------------------------------------------------------------------ results
METRICS = [("harvested", "fruit harvested (in bin)", "{:.1f}"),
           ("pick_success_rate", "pick success rate", "{:.2f}"),
           ("picks_reported", "picks reported by brains", "{:.1f}"),
           ("brain_ms_per_act", "brain compute, ms per act", "{:.2f}")]


def _agg(rows, key):
    import numpy as np
    out = {}
    for r in rows:
        if r.get("error"):
            continue
        v = r.get(key)
        out.setdefault(r["label"], []).append(np.nan if v is None else float(v))
    return {k: (float(np.nanmean(v)) if np.isfinite(v).any() else float("nan"),
                float(np.nanstd(v)) if np.isfinite(v).any() else float("nan"), v) for k, v in out.items()}


def plot(rows, labels, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    blue, ink, ink2, grid = "#257de0", "#191919", "#666666", "#e6e6e6"
    fig, axes = plt.subplots(1, len(METRICS), figsize=(4.0 * len(METRICS), 0.45 * len(labels) + 1.6), sharey=True)
    y = np.arange(len(labels))[::-1]
    for ax, (key, title, fmt) in zip(axes, METRICS):
        a = _agg(rows, key)
        means = [a.get(l, (np.nan,))[0] for l in labels]
        ax.barh(y, np.nan_to_num(means), height=0.55, color=blue, edgecolor="white", linewidth=2, zorder=2)
        for yi, l in zip(y, labels):
            pts = [p for p in a.get(l, (0, 0, []))[2] if np.isfinite(p)]
            ax.scatter(pts, [yi] * len(pts), s=22, color=ink, zorder=3, edgecolor="white", linewidth=1)
        xmax = max([m for m in means if np.isfinite(m)] + [p for l in labels for p in a.get(l, (0, 0, []))[2]
                                                          if np.isfinite(p)] + [0.0])
        if key == "pick_success_rate" or xmax <= 0:
            xmax = 1.0
        for yi, m in zip(y, means):           # value column right of every bar and seed dot
            ax.text(xmax * 1.08, yi, "n/a" if not np.isfinite(m) else fmt.format(m),
                    va="center", ha="left", fontsize=9, color=ink)
        ax.set_xlim(0, xmax * 1.3)
        ax.set_title(title, fontsize=10, color=ink, loc="left")
        ax.grid(axis="x", color=grid, zorder=0)
        ax.tick_params(colors=ink2, labelsize=9)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(grid)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=10, color=ink)
    fig.text(0.01, 0.005, "bars = mean over seeds, dots = individual seeds", fontsize=8, color=ink2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def write_markdown(sweep_dir, rows, labels, meta, md_path, png_rel):
    def f(v, nd=2):
        return "–" if v is None or v != v else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))
    cols = [("harvested", 1), ("harvest_rate_per_hour", 1), ("picks_reported", 1), ("pick_failures", 1),
            ("pick_success_rate", 2), ("energy_per_fruit_j", 0), ("idle_frac", 3), ("brain_ms_per_act", 2),
            ("rt_factor", 2)]
    L = [f"# Brain comparison — {meta['scenario']}", "",
         f"Generated {meta['when']} by `scripts/compare_brains.py` (agsim-sweep machinery). "
         f"{meta['duration']:.0f} s simulated per run, seeds {meta['seeds']}, "
         f"`brains.harvester` varied (the picker drone and the ground arm); the scout drone keeps fsm. "
         f"Sweep dir: `{os.path.relpath(sweep_dir, ROOT)}`.", "",
         f"![brains comparison]({png_rel})", "",
         "Mean ± std over seeds (`–` = undefined, e.g. no picks attempted).", "",
         "| brain | " + " | ".join(c for c, _ in cols) + " | errors |",
         "|---|" + "---|" * (len(cols) + 1)]
    for l in labels:
        rs = [r for r in rows if r["label"] == l]
        ok = [r for r in rs if not r.get("error")]
        cells = []
        for c, nd in cols:
            vals = [float(r[c]) for r in ok if r.get(c) is not None]
            if not vals:
                cells.append("–")
            else:
                import numpy as np
                cells.append(f"{np.mean(vals):.{nd}f} ± {np.std(vals):.{nd}f}" if len(vals) > 1
                             else f"{vals[0]:.{nd}f}")
        L.append(f"| `{l}` | " + " | ".join(cells) + f" | {len(rs) - len(ok)} |")
    L += ["", "Brains:", ""] + [f"* `{l}`: {BRAINS[l][0]}" for l in labels]
    llm = [r for r in rows if r.get("llm_decisions")]
    if llm:
        L += ["", "## LLM metrics (`agsim.control.llm.bench.collect_llm_metrics`)", "",
              "| brain | seed | backend | decisions | tool calls | malformed rate | validator rejections | "
              "fallbacks | mean latency (s) |", "|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(llm, key=lambda r: (r["label"], r["seed"])):
            L.append(f"| `{r['label']}` | {r['seed']} | {r['llm_backend']} | {r['llm_decisions']} | "
                     f"{r['llm_tool_calls']} | {f(r['llm_malformed_rate'], 3)} | {r['llm_rejections']} | "
                     f"{r['llm_fallbacks']} | {f(r['llm_latency_mean_s'], 4)} |")
    L += ["", "## Per-robot picks (sum over seeds)", "", "| brain | robot | picked | pick_failed | lost |",
          "|---|---|---|---|---|"]
    for l in labels:
        agg = {}
        for r in rows:
            if r["label"] != l or r.get("error"):
                continue
            for rid, pr in (r.get("per_robot") or {}).items():
                a = agg.setdefault(rid, [0, 0, 0])
                a[0] += pr.get("picked", 0); a[1] += pr.get("pick_failed", 0); a[2] += pr.get("lost", 0)
        for rid, a in agg.items():
            L.append(f"| `{l}` | {rid} | {a[0]} | {a[1]} | {a[2]} |")
    errs = [r for r in rows if r.get("error")]
    if errs:
        L += ["", "## Errors", ""] + [f"* `{r['label']}` seed {r['seed']}: {r['error']}" for r in errs]
    L += ["", "Reproduce: `python scripts/compare_brains.py --cfg " + meta["cfg_rel"] +
          f" --duration {meta['duration']:.0f} --seeds {len(meta['seeds'])}`", ""]
    notes = os.path.splitext(md_path)[0] + "_notes.md"      # hand-written findings, kept across re-runs
    if os.path.exists(notes):
        with open(notes) as fh:
            L += ["", fh.read()]
    with open(md_path, "w") as fh:
        fh.write("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", default=os.path.join(ROOT, "configs/scenarios/small_test.yaml"))
    ap.add_argument("--duration", type=float, default=180.0)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", default=None, help="comma list of brain labels")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs"))
    ap.add_argument("--md", default=os.path.join(ROOT, "docs/results/brains_comparison.md"))
    ap.add_argument("--from", dest="from_dir", default=None, help="re-plot an existing sweep dir")
    a = ap.parse_args(argv)
    from agsim.experiments.sweep import write_summary
    labels = [l for l in (a.only.split(",") if a.only else BRAINS)]
    if a.from_dir:
        sweep_dir = a.from_dir
        with open(os.path.join(sweep_dir, "summary.json")) as fh:
            rows = json.load(fh)["rows"]
        with open(os.path.join(sweep_dir, "meta.json")) as fh:
            meta = json.load(fh)
        labels = [l for l in labels if any(r["label"] == l for r in rows)]
    else:
        seeds = list(range(a.seed0, a.seed0 + a.seeds))
        sweep_dir = os.path.join(a.out, f"sweep_{datetime.now().strftime('%Y%m%d-%H%M%S')}_brains")
        os.makedirs(sweep_dir, exist_ok=True)
        jobs = []
        for ci, l in enumerate(labels):
            desc, brain, extra = BRAINS[l]
            for s in seeds:
                jobs.append({"combo": ci, "label": l, "seed": s, "brain": brain, "extra": extra,
                             "cfg_path": os.path.abspath(a.cfg), "duration": a.duration,
                             "run_dir": os.path.join(sweep_dir, f"c{ci}_{l}_s{s}")})
        meta = {"scenario": os.path.basename(a.cfg), "cfg_rel": os.path.relpath(os.path.abspath(a.cfg), ROOT),
                "duration": a.duration, "seeds": seeds, "when": datetime.now().isoformat(timespec="minutes")}
        with open(os.path.join(sweep_dir, "meta.json"), "w") as fh:
            json.dump(meta, fh)
        print(f"[compare_brains] {len(jobs)} runs, {a.workers} workers -> {sweep_dir}", flush=True)
        rows = []
        pool = mp.get_context("spawn").Pool(a.workers) if a.workers > 1 else None
        it = pool.imap_unordered(run_one, jobs) if pool else map(run_one, jobs)
        try:
            for k, r in enumerate(it, 1):
                rows.append(r)
                print(f"  [{k}/{len(jobs)}] {r['label']} s{r['seed']}: "
                      + (f"ERROR {r['error']}" if r.get("error") else
                         f"harvested={r.get('harvested')} picks={r.get('picks_reported')} "
                         f"fail={r.get('pick_failures')} ms/act={r.get('brain_ms_per_act', 0):.2f}")
                      + f" ({r['job_wall_s']:.0f} s)", flush=True)
                write_summary(sweep_dir, rows, {"brains.harvester": labels})
        finally:
            if pool:
                pool.close()
                pool.join()
        try:
            from agsim.experiments.report import make_report
            make_report(sweep_dir)
        except Exception as e:  # noqa: BLE001
            print("report failed:", e)
    os.makedirs(os.path.dirname(a.md), exist_ok=True)
    png = os.path.splitext(a.md)[0] + ".png"
    plot(rows, labels, png)
    write_markdown(sweep_dir, rows, labels, meta, a.md, os.path.basename(png))
    print(f"[compare_brains] wrote {a.md} and {png}")


if __name__ == "__main__":
    main()
