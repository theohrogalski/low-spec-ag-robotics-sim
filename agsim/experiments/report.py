"""Comparison tables + plots for a sweep directory (or any set of run dirs).

    python -m agsim.experiments.report runs/sweep_20261205-120000_orchard_default

Reads ``summary.json`` (written by agsim-sweep) - or, if absent, every run dir
below the given directory via ``agsim.data.load_run`` - groups runs by
configuration label, and writes into that directory:

  report.md      markdown table: mean +- std (n seeds) per metric per configuration
  report.csv     the same numbers, machine readable
  plots/<metric>.png   horizontal bars = mean, whiskers = +-1 std, dots = individual seeds
  plots/overview.png   small multiples of the headline metrics
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

METRICS = [
    ("harvested", "Fruit harvested", "{:.1f}"),
    ("harvest_rate_per_hour", "Harvest rate (fruit/h)", "{:.1f}"),
    ("pick_success_rate", "Pick success rate", "{:.3f}"),
    ("cycle_time_s", "Cycle time per fruit (s)", "{:.1f}"),
    ("dropped", "Fruit dropped", "{:.1f}"),
    ("damaged", "Fruit damaged", "{:.1f}"),
    ("detection_recall", "Detection recall", "{:.3f}"),
    ("detection_precision", "Detection precision", "{:.3f}"),
    ("belief_coverage", "Belief coverage (trees)", "{:.3f}"),
    ("energy_per_fruit_j", "Energy per fruit (J)", "{:.0f}"),
    ("idle_frac", "Idle fraction", "{:.3f}"),
    ("collisions", "Collisions", "{:.1f}"),
    ("rt_factor", "Real-time factor", "{:.1f}"),
]
OVERVIEW = ["harvested", "harvest_rate_per_hour", "pick_success_rate", "detection_recall",
            "energy_per_fruit_j", "idle_frac"]

# palette (dataviz reference instance): single series, recessive axes
SERIES = "#257de0"
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"


def _rows_from_dir(d: str) -> list[dict]:
    p = os.path.join(d, "summary.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)["rows"]
    from agsim.data.loader import list_runs, load_run
    from agsim.experiments.sweep import flatten_metrics
    rows = []
    for rd in list_runs(d):
        r = load_run(rd, dataset=False)
        if not r.metrics:
            continue
        rows.append({"label": r.meta.get("name", os.path.basename(rd)), "seed": r.meta.get("seed"),
                     "run_dir": rd, **flatten_metrics(r.metrics)})
    return rows


def aggregate(rows: list[dict]) -> tuple[list[str], dict]:
    """labels (in first-seen order) and stats[label][metric] = (mean, std, n, values)."""
    labels: list[str] = []
    for r in rows:
        if r.get("error"):
            continue
        if r["label"] not in labels:
            labels.append(r["label"])
    stats = {}
    for lab in labels:
        rs = [r for r in rows if r["label"] == lab and not r.get("error")]
        stats[lab] = {}
        for k, _, _ in METRICS:
            vals = np.array([float(r[k]) for r in rs if r.get(k) is not None], float)
            if vals.size:
                stats[lab][k] = (float(vals.mean()), float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
                                 int(vals.size), vals)
    return labels, stats


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _bar(ax, labels, stats, key, title):
    y = np.arange(len(labels))[::-1]
    means = [stats[lab].get(key, (np.nan,))[0] for lab in labels]
    stds = [stats[lab].get(key, (0, 0))[1] for lab in labels]
    ax.barh(y, np.nan_to_num(means), height=0.6, color=SERIES, edgecolor=SURFACE, linewidth=2)
    ax.errorbar(np.nan_to_num(means), y, xerr=stds, fmt="none", ecolor=TEXT2, elinewidth=1.2, capsize=3)
    for yi, lab in zip(y, labels):
        v = stats[lab].get(key)
        if v is not None and v[2] > 1:
            ax.scatter(v[3], np.full(v[2], yi), s=14, color=TEXT, zorder=3, linewidths=0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, color=TEXT, fontsize=8)
    ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    _style(ax)


def make_report(sweep_dir: str) -> str:
    rows = _rows_from_dir(sweep_dir)
    labels, stats = aggregate(rows)
    errors = [r for r in rows if r.get("error")]
    lines = [f"# AgSim sweep report: `{os.path.basename(os.path.normpath(sweep_dir))}`", "",
             f"{len(rows)} runs, {len(labels)} configurations, {len(errors)} errors. "
             "Cells: mean ± std (n seeds).", ""]
    present = [(k, t, f) for k, t, f in METRICS if any(k in stats[lab] for lab in labels)]
    lines.append("| configuration | " + " | ".join(t for _, t, _ in present) + " |")
    lines.append("|---|" + "---|" * len(present))
    for lab in labels:
        cells = []
        for k, _, f in present:
            v = stats[lab].get(k)
            cells.append("-" if v is None else f"{f.format(v[0])} ± {f.format(v[1])} ({v[2]})")
        lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    if errors:
        lines += ["", "## Errors", ""] + [f"- {r['label']} seed {r['seed']}: {r['error']}" for r in errors]
    with open(os.path.join(sweep_dir, "report.csv"), "w") as f:
        f.write("configuration,metric,mean,std,n\n")
        for lab in labels:
            for k, _, _ in present:
                v = stats[lab].get(k)
                if v is not None:
                    f.write(f"\"{lab}\",{k},{v[0]:.9g},{v[1]:.9g},{v[2]}\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        pd = os.path.join(sweep_dir, "plots")
        os.makedirs(pd, exist_ok=True)
        h = 0.45 * len(labels) + 1.2
        for k, t, _ in present:
            fig, ax = plt.subplots(figsize=(7, h), facecolor=SURFACE)
            _bar(ax, labels, stats, k, t)
            fig.tight_layout()
            fig.savefig(os.path.join(pd, f"{k}.png"), dpi=120)
            plt.close(fig)
        ov = [k for k in OVERVIEW if any(k == p[0] for p in present)]
        if ov and labels:
            cols = 2
            nr = (len(ov) + 1) // cols
            fig, axs = plt.subplots(nr, cols, figsize=(12, nr * h), facecolor=SURFACE, squeeze=False)
            titles = {k: t for k, t, _ in METRICS}
            for ax, k in zip(axs.ravel(), ov):
                _bar(ax, labels, stats, k, titles[k])
            for ax in axs.ravel()[len(ov):]:
                ax.set_visible(False)
            fig.tight_layout()
            fig.savefig(os.path.join(pd, "overview.png"), dpi=110)
            plt.close(fig)
        lines += ["", "## Plots", "", "![overview](plots/overview.png)", ""]
        lines += [f"- [{t}](plots/{k}.png)" for k, t, _ in present]
    except ImportError:
        lines += ["", "(matplotlib not available: no plots)"]
    out = os.path.join(sweep_dir, "report.md")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    return out


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        return 2
    for d in argv:
        print(make_report(d))
    return 0


if __name__ == "__main__":
    sys.exit(main())
