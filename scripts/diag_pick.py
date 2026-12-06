#!/usr/bin/env python
"""Trace picks end to end on a scenario (default small_test, fsm brains).

For every robot it follows the chain
  coordinator task -> brain skill (pick_visible / pick_fruit) -> phase -> Command
  -> robot tool state / env.interact outcome (state.last_pick) -> world events -> bin
and prints one line per phase transition plus a periodic status line for the
robot(s) selected with --robot.  At the end: pick outcome histogram, skill
results, world/brain events and harvest metrics.

    python scripts/diag_pick.py --duration 120 --robot harvester_0
    python scripts/diag_pick.py --cfg configs/scenarios/small_test.yaml --every 0.5 --quiet
"""
from __future__ import annotations

import argparse
import collections
import time

import numpy as np

import agsim  # noqa: F401  (numba workaround)
from agsim.core.sim import Simulation


def leaf_skill(brain):
    sk = getattr(brain, "current", None)
    chain = []
    while sk is not None:
        chain.append(sk)
        sk = getattr(sk, "sub", None)
    return chain


def find_pick(chain):
    for sk in chain:
        if getattr(sk, "name", "") == "pick_fruit":
            return sk
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", default="configs/scenarios/small_test.yaml")
    ap.add_argument("--duration", type=float, default=120.0)
    ap.add_argument("--robot", action="append", default=None, help="robot id(s) to trace (default all)")
    ap.add_argument("--every", type=float, default=0.0, help="periodic status line period (s); 0=off")
    ap.add_argument("--quiet", action="store_true", help="only summary")
    ap.add_argument("overrides", nargs="*", help="dotted config overrides, e.g. brains.harvester.type=bt")
    a = ap.parse_args(argv)

    sim = Simulation(a.cfg, overrides=a.overrides)
    env = sim.env
    trace = set(a.robot or [r.id for r in sim.robots])
    last_phase, last_pick, last_skill = {}, {}, {}
    outcomes = collections.Counter()
    skill_results = collections.Counter()
    t_next = 0.0
    wall0 = time.time()

    def log(*x):
        if not a.quiet:
            print(f"{sim.t:7.2f}", *x)

    n = int(round(a.duration / sim.dt))
    for _ in range(n):
        sim.step()
        for r in sim.robots:
            rid = r.id
            b = sim.brains[rid]
            chain = leaf_skill(b)
            top = chain[0] if chain else None
            # skill start/end
            key = id(top) if top is not None else None
            if last_skill.get(rid) != key:
                prev = last_skill.get(rid + "_obj")
                if prev is not None and getattr(prev, "status", None) is not None:
                    st = getattr(prev.status, "name", str(prev.status))
                    res = getattr(prev, "result", {}) or {}
                    skill_results[(prev.name, st, res.get("reason", ""))] += 1
                    if rid in trace:
                        log(rid, "END", prev.name, st, {k: v for k, v in res.items()
                                                        if k in ("reason", "picked", "failed", "details",
                                                                 "n_detections", "new_fruit", "detail")})
                if top is not None and rid in trace:
                    log(rid, "START", b.current_call)
                last_skill[rid] = key
                last_skill[rid + "_obj"] = top
            pk = find_pick(chain)
            if pk is not None and hasattr(pk, "phase"):
                ph = pk.phase
                if last_phase.get(rid) != (id(pk), ph):
                    last_phase[rid] = (id(pk), ph)
                    if rid in trace:
                        tr = getattr(pk, "tracker", None)
                        fid = int(tr.fruit_id) if tr is not None else -1
                        tgt = tr.x if tr is not None else None
                        truth = env.fruits.pos[fid] if fid >= 0 else None
                        ee = r.state.ee_pos
                        log(rid, f"pick bid={pk.params.get('belief_id')} phase={ph} fid={fid}"
                                 f" n_seen={getattr(tr, 'n_seen', 0)}"
                                 f" |ee-tgt|={np.linalg.norm(ee - tgt) if tgt is not None else -1:.3f}"
                                 f" |tgt-true|={np.linalg.norm(tgt - truth) if truth is not None else -1:.3f}"
                                 f" tool={r.state.tool_state} held={r.state.held_fruit}"
                                 f" pay={r.state.payload}")
            lp = r.state.last_pick
            if lp is not None and last_pick.get(rid) is not lp:
                last_pick[rid] = lp
                outcomes[(r.kind, lp.get("phase"), lp.get("status"))] += 1
                if rid in trace and lp.get("phase") != "approach":
                    log(rid, "INTERACT", {k: lp.get(k) for k in ("phase", "fruit_id", "ok", "status",
                                                                  "applied_force", "blocked_by", "detail")})
        if a.every and sim.t >= t_next:
            t_next = sim.t + a.every
            for r in sim.robots:
                if r.id in trace:
                    log(r.id, "STATUS", sim.brains[r.id].status_text, "pose", np.round(r.state.pose.position, 2),
                        "ee", np.round(r.state.ee_pos, 2), "last", r.state.last_tool_status)
    wall = time.time() - wall0
    m = sim.metrics()
    print(f"\n=== {a.cfg} {a.duration:.0f}s sim in {wall:.1f}s wall ({a.duration / wall:.1f}x RT)")
    print("interact outcomes (kind, phase, status):")
    for k, v in sorted(outcomes.items(), key=lambda kv: -kv[1]):
        print(f"  {v:6d}  {k}")
    print("skill results (name, status, reason):")
    for k, v in sorted(skill_results.items(), key=lambda kv: -kv[1]):
        print(f"  {v:6d}  {k}")
    print("world events:", dict(sim._acc["world_events"]))
    print("brain events:", dict(sim._acc["brain_events"]))
    for k in ("harvested", "harvested_good", "dropped", "damaged", "picks_reported", "pick_failures",
              "pick_success_rate", "cycle_time_s", "detection_precision", "detection_recall", "collisions"):
        print(f"  {k}: {m.get(k)}")
    for rid, pr in (m.get("per_robot") or {}).items():
        print(f"  {rid:18s} {pr['robot_type']:18s} picked={pr['picked']} failed={pr['pick_failed']}"
              f" tasks_done={pr['tasks_done']} tasks_failed={pr['tasks_failed']} cycle={pr['cycle_time_s']}")
    sim.close()


if __name__ == "__main__":
    main()
