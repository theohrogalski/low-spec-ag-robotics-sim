#!/usr/bin/env python
"""Train the diffusion pick policy by imitation and save models/diffusion_pick.pt.

    python scripts/train_diffusion.py --episodes 400 --seconds 120
    python scripts/train_diffusion.py --dataset runs/<run>/dataset   # recorder-format demos
Without --dataset, demos come from the scripted PickEnv expert (DART noise
injection, clean expert labels) and are also written to
runs/pick_expert/dataset/demos.npz in the recorder format.
"""
import argparse
import json
import time

import numpy as np
import torch

from agsim.control.learning import checkpoint as ckpt
from agsim.control.learning.datasets import load_dataset, save_npz, split_episodes
from agsim.control.learning.diffusion import ChunkPolicy, DiffusionConfig, action_mse, config_dict, train_diffusion
from agsim.control.learning.expert import ScriptedExpert, collect_demos
from agsim.control.learning.pick_env import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--noise", type=float, default=0.15)
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default="diffusion_pick.pt")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.dataset:
        data = load_dataset(a.dataset)
    else:
        data = collect_demos(a.episodes, noise=a.noise, seed=1)
        save_npz("runs/pick_expert/dataset/demos.npz", data, {"source": "ScriptedExpert", "noise": a.noise})
    tr, va = split_episodes(data, 0.15, seed=0)
    print("rows", len(tr["action"]), "val rows", len(va["action"]))
    cfg = DiffusionConfig()
    pol, hist = train_diffusion(tr, cfg, epochs=a.epochs, seconds=a.seconds, val=va)
    mse = action_mse(pol, va)
    var = float(va["action"].var(0).mean())
    t = time.perf_counter()
    for _ in range(50):
        pol.sample(torch.as_tensor(tr["obs_state"][:1]))
    lat = (time.perf_counter() - t) / 50 * 1e3
    res = {"val_action_mse": mse, "val_action_var": var,
           "expert": evaluate(ScriptedExpert(), 300, seed=7),
           "diffusion": evaluate(ChunkPolicy(pol), 300, seed=7),
           "latency_ms_per_chunk": lat, "params": ckpt.n_params(pol)}
    print(json.dumps(res, indent=1))
    p = ckpt.save(a.out, "diffusion_pick", config_dict(pol.cfg), pol.state_dict(), {"eval": res, "history": hist[-5:]})
    print("saved", p)


if __name__ == "__main__":
    main()
