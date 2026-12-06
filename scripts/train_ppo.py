#!/usr/bin/env python
"""Train the PPO pick policy on PickEnv and save models/ppo_pick.pt.

    python scripts/train_ppo.py --seconds 170 --out ppo_pick.pt
Prints the learning curve and the evaluation of random / expert / PPO policies;
writes the curve to models/ppo_pick_curve.csv.
"""
import argparse
import csv
import json

import numpy as np
import torch

from agsim.control.learning import checkpoint as ckpt
from agsim.control.learning.expert import ScriptedExpert
from agsim.control.learning.pick_env import PickEnv, evaluate
from agsim.control.learning.ppo import PPO, PPOConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=170)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--n-envs", type=int, default=64)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="ppo_pick.pt")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = PPOConfig(seed=a.seed)
    env = PickEnv(a.n_envs, seed=a.seed)
    ppo = PPO(env, cfg)
    curve = []

    def cb(p, rec):
        if rec["iter"] % 10 == 0:
            ev = evaluate(lambda o: p.ac.act(o), 200, seed=999)
            rec["eval_success"] = ev["success"]
            rec["eval_clean"] = ev["clean"]
            print("   eval", json.dumps({k: round(v, 3) for k, v in ev.items()}), flush=True)
        curve.append(rec)

    ppo.train(total_steps=a.steps, seconds=a.seconds, callback=cb, log_every=5)
    rng = np.random.default_rng(0)
    res = {"random": evaluate(lambda o: rng.uniform(-1, 1, (o.shape[0], 5)), 500, seed=7),
           "expert": evaluate(ScriptedExpert(), 500, seed=7),
           "ppo": evaluate(lambda o: ppo.ac.act(o), 500, seed=7)}
    for k, v in res.items():
        print(k, json.dumps({kk: round(vv, 3) for kk, vv in v.items()}))
    meta = {"eval": res, "total_steps": ppo.total_steps, "wall_s": curve[-1]["wall"],
            "params": ckpt.n_params(ppo.ac)}
    p = ckpt.save(a.out, "ppo_pick", {"ppo": ppo.config_dict(), "obs_dim": env.obs_dim, "act_dim": env.act_dim},
                  ppo.ac.state_dict(), meta)
    with open(p.with_name(p.stem + "_curve.csv"), "w", newline="") as f:
        keys = ["iter", "steps", "wall", "ep_return", "success", "eval_success", "eval_clean", "std", "kl"]
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(curve)
    print("saved", p)


if __name__ == "__main__":
    main()
