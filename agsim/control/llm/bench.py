"""Benchmark hooks for comparing LLM backends.

1. In a full simulation (runtime sweep)::

       from agsim.control.llm.bench import backend_sweep_overrides, collect_llm_metrics
       for label, ov in backend_sweep_overrides(["mock", "ollama:qwen2.5:7b-instruct",
                                                 "anthropic:claude-haiku-5-5"], brain="harvester"):
           sim = Simulation(cfg_path, overrides=ov); sim.run(300)
           row = collect_llm_metrics(sim)      # per-backend latency, malformed rate, tokens + harvest KPIs

2. Offline, without the simulator (decision quality on canned states)::

       python -m agsim.control.llm.bench --backend mock
       python -m agsim.control.llm.bench --backend ollama --model qwen2.5:7b-instruct --n 20
       python -m agsim.control.llm.bench --backend openai_compat --base-url http://localhost:8080/v1 --model qwen
       python -m agsim.control.llm.bench --backend anthropic --model claude-haiku-5-5 --n 5   # costs money

   Reports decision latency (mean / p95), malformed-call rate, validator
   rejection rate, fallback count and the fraction of decisions whose chosen
   action matches the reference (mock) policy.
"""
from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np


def backend_sweep_overrides(backends: list[str], brain: str = "harvester",
                            decision_period: float | None = None) -> list[tuple[str, list[str]]]:
    """``"name"`` or ``"name:model"`` -> (label, dotted overrides) switching the
    named brain config to ``type: llm`` with that backend."""
    out = []
    for b in backends:
        name, _, model = b.partition(":")
        ov = [f"brains.{brain}.type=llm", f"brains.{brain}.backend={name}"]
        if model:
            ov.append(f"brains.{brain}.model={model}")
        if decision_period is not None:
            ov.append(f"brains.{brain}.decision_period={decision_period}")
        out.append((b, ov))
    return out


def collect_llm_metrics(sim) -> dict:
    """Aggregate ``llm_metrics()`` of every LLM brain in ``sim`` per backend/model,
    plus ``sim.metrics()`` harvest KPIs under ``'harvest'``."""
    groups: dict[str, dict] = {}
    for rid, b in getattr(sim, "brains", {}).items():
        f = getattr(b, "llm_metrics", None) or getattr(getattr(b, "decider", None), "llm_metrics", None)
        if f is None:
            continue
        m = f()
        if not m:
            continue
        key = f"{m['backend']}:{m['model']}"
        g = groups.setdefault(key, {"robots": [], "decisions": 0, "llm_calls": 0, "tool_calls": 0,
                                    "malformed_calls": 0, "validator_rejections": 0, "fallbacks": 0,
                                    "_lat": [], "tokens": {}})
        g["robots"].append(rid)
        for k in ("decisions", "llm_calls", "tool_calls", "malformed_calls", "validator_rejections", "fallbacks"):
            g[k] += m[k]
        if m["llm_calls"]:
            g["_lat"].append(m["latency_mean_s"])
        for k, v in m["tokens"].items():
            g["tokens"][k] = g["tokens"].get(k, 0) + v
    for g in groups.values():
        lat = g.pop("_lat")
        g["latency_mean_s"] = float(np.mean(lat)) if lat else 0.0
        tot = g["tool_calls"] + g["malformed_calls"]
        g["malformed_rate"] = g["malformed_calls"] / tot if tot else 0.0
    out = {"llm": groups}
    try:
        out["harvest"] = sim.metrics()
    except Exception:  # noqa: BLE001
        pass
    return out


# ------------------------------------------------------------ offline bench
def canned_states(n: int, seed: int = 0) -> list[dict]:
    """Synthetic but plausible robot states (deterministic)."""
    rng = random.Random(seed)
    kinds = ["small_4w", "tank", "drone", "large_4w"]
    out = []
    for i in range(n):
        kind = kinds[i % len(kinds)]
        cap = 20 if kind != "drone" else 4
        tasks = []
        tk = rng.choice(["harvest_tree_side", "harvest_fruit", "scout_tree", "goto", None])
        if tk:
            tasks.append({"id": 100 + i, "kind": tk, "tree_id": rng.randrange(0, 96), "side": rng.choice([1, -1]),
                          "target": [round(rng.uniform(0, 50), 1), round(rng.uniform(0, 20), 1), 2.0],
                          "fruit_ids": [0, 1, 2], "priority": 1.0,
                          "status": "assigned", "remaining_fruit": [rng.randrange(0, 3)], "skills_started": 0})
        out.append({"role": "robot", "t": float(i * 2), "robot": {"id": f"r{i}", "kind": kind},
                    "pose": [round(rng.uniform(0, 50), 2), round(rng.uniform(0, 20), 2), 0.0, 0.0],
                    "battery": round(rng.choice([0.9, 0.6, 0.15]), 2), "payload": rng.choice([0, 5, cap]),
                    "capacity": cap, "tool_state": "open", "active_skill": None, "last_skill": None,
                    "tasks": tasks, "n_tasks": len(tasks),
                    "nearby_fruit": {"radius": 8.0, "count": 3, "nearest": [
                        {"id": j, "pos": [1.0 * j, 2.0, 1.5], "status": "confirmed", "ripeness": 0.9,
                         "tree_id": 3, "dist": 1.0 + j} for j in range(3)]}, "peers": 2})
    return out


def offline_bench(backend_cfg: dict, n: int = 20, seed: int = 0) -> dict:
    """Run ``n`` single decisions on canned states through a fresh agent per
    state with the real skill catalogue; compare with the mock policy."""
    from agsim.control.llm.agent import AgentSession, ToolOutcome
    from agsim.control.llm.backends.mock import robot_policy
    from agsim.control.llm.prompts import robot_system_prompt, state_message
    from agsim.control.llm.tools import build_tools, load_skills
    from agsim.control.llm.validator import ActionValidator
    from agsim.control.llm.world import WorldView
    from agsim.core.registry import build

    backend = build("llm_backend", backend_cfg)
    skills = load_skills()
    rows = []
    for st in canned_states(n, seed):
        kind = st["robot"]["kind"]
        caps = ("harvest", "scout") if kind != "drone" else ("fly", "scout", "harvest")
        tools, originals, names = build_tools(kind, caps, skills)
        backend.tool_schemas_original = originals
        val = ActionValidator({}, skills, originals)
        view = WorldView(t=st["t"], robot_id=st["robot"]["id"], kind=kind, capabilities=caps,
                         pose=np.array(st["pose"], float), battery=st["battery"], payload=st["payload"],
                         capacity=st["capacity"], max_speed=1.5, tasks=st["tasks"],
                         b_ids=np.arange(3), b_pos=np.array([[1.0 * j, 2.0, 1.5] for j in range(3)]),
                         b_status=np.ones(3, np.int8), b_ripeness=np.full(3, .9), b_tree=np.full(3, 3), belief_m=3,
                         bounds=(-10.0, -10.0, 60.0, 30.0))
        chosen = []
        rej = [0]

        def ex(call, view=view):
            ok, why = val.check(call.name, call.input, view)
            if not ok:
                rej[0] += 1
                return ToolOutcome("REJECTED: " + why, is_error=True)
            if call.name in names:
                chosen.append(call.name)
                return ToolOutcome('{"accepted": true}', ends_turn=True)
            if call.name == "query_belief":
                return ToolOutcome(json.dumps(view.query_belief(radius=8.0)))
            return ToolOutcome('{"ok": true}')

        sess = AgentSession(backend, robot_system_prompt(st["robot"]["id"], kind, caps, names), tools)
        t0 = time.perf_counter()
        rec = sess.run_decision(state_message(st), ex)
        ref_calls, _ = robot_policy(st, {t["name"]: t for t in tools}, {})
        ref = [c[0] for c in ref_calls if c[0] in names]
        rows.append({"latency_s": time.perf_counter() - t0, "malformed": rec.malformed,
                     "tool_calls": rec.tool_calls_total, "rejections": rej[0], "error": rec.error_kind,
                     "action": chosen[0] if chosen else None, "ref": ref[0] if ref else None,
                     "tokens": rec.usage})
    lat = np.array([r["latency_s"] for r in rows])
    tc = sum(r["tool_calls"] + r["malformed"] for r in rows)
    return {"backend": backend.describe(), "n": n,
            "latency_mean_s": float(lat.mean()), "latency_p95_s": float(np.percentile(lat, 95)),
            "malformed_rate": sum(r["malformed"] for r in rows) / tc if tc else 0.0,
            "rejection_rate": sum(r["rejections"] for r in rows) / tc if tc else 0.0,
            "errors": sum(1 for r in rows if r["error"]),
            "agree_with_reference": float(np.mean([r["action"] == r["ref"] for r in rows])),
            "tokens_in": sum(r["tokens"].get("input_tokens", 0) for r in rows),
            "tokens_out": sum(r["tokens"].get("output_tokens", 0) for r in rows)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--backend", default="mock")
    ap.add_argument("--model")
    ap.add_argument("--host")
    ap.add_argument("--base-url")
    ap.add_argument("--mode")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    cfg = {"type": a.backend}
    for k, v in (("model", a.model), ("host", a.host), ("base_url", a.base_url), ("mode", a.mode)):
        if v:
            cfg[k] = v
    print(json.dumps(offline_bench(cfg, a.n, a.seed), indent=2))


if __name__ == "__main__":
    main()
