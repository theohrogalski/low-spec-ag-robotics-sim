#!/usr/bin/env python
"""Train the tiny VLA on synthetic image/instruction/action data; save models/vla_tiny.pt.

    python scripts/train_vla.py --n 6000 --seconds 240
Reports held-out metrics, the language ablation (empty / side-swapped
instruction) and single-sample inference latency.
"""
import argparse
import json
import time

import numpy as np
import torch

from agsim.control.learning import checkpoint as ckpt
from agsim.control.learning.vla_data import make_dataset, metrics, to_batch
from agsim.control.learning.vla_model import TinyVLA, VLAConfig, config_dict


def swap_side(s: str) -> str:
    return s.replace("left", "@").replace("right", "left").replace("@", "right")


def train(model, data, seconds=None, epochs=None, batch=64, lr=1e-3, verbose=True, val=None):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(data["skill"])
    t0, ep, hist = time.time(), 0, []
    while (epochs is None or ep < epochs) and (seconds is None or time.time() - t0 < seconds):
        perm = np.random.permutation(n)
        tot = 0.0
        for s in range(0, n, batch):
            b = to_batch(data, model, perm[s:s + batch])
            loss, parts = model.loss(b)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(perm[s:s + batch])
        ep += 1
        rec = {"epoch": ep, "loss": tot / n, "wall": time.time() - t0}
        if val is not None and ep % 5 == 0:
            model.eval(); rec.update(metrics(model, val)); model.train()
        hist.append(rec)
        if verbose:
            print(json.dumps({k: round(v, 4) for k, v in rec.items()}), flush=True)
    model.eval()
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--seconds", type=float, default=240)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="vla_tiny.pt")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0); np.random.seed(0)
    data = make_dataset(a.n, seed=0)
    val = make_dataset(600, seed=12345)
    model = TinyVLA(VLAConfig())
    hist = train(model, data, seconds=a.seconds, val=val)
    res = {"params": ckpt.n_params(model), "val": metrics(model, val),
           "val_empty_instruction": metrics(model, val, instructions=[""] * len(val["skill"])),
           "val_side_swapped": metrics(model, val, instructions=[swap_side(s) for s in val["instruction"]])}
    x = (val["image_raw"][:1], val["instruction"][0], val["proprio"][:1])
    torch.set_num_threads(1)
    for _ in range(5):
        model.predict(*x)
    t = time.perf_counter()
    for _ in range(50):
        model.predict(*x)
    res["latency_ms_1thread"] = (time.perf_counter() - t) / 50 * 1e3
    print(json.dumps(res, indent=1))
    p = ckpt.save(a.out, "vla_tiny", config_dict(model.cfg), model.state_dict(), {"eval": res, "history": hist[-3:]})
    print("saved", p)


if __name__ == "__main__":
    main()
