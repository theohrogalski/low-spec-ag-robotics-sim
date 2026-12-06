"""Tiny VLA: tokenizers, action-binning round trip, tiny-dataset overfit, language
conditioning (shipped checkpoint: side swap / ablation), latency."""
import time

import numpy as np
import pytest
import torch

from agsim.control.learning import checkpoint as ckpt
from agsim.control.learning.vla_data import H as IH, W as IW, make_dataset, make_sample, metrics, render_scene, to_batch
from agsim.control.learning.vla_model import (EE_HIGH, EE_LOW, SKILL_NAMES, ActionTokenizer, TinyVLA, VLAConfig,
                                              WordTokenizer, preprocess_image)


def test_word_tokenizer():
    tk = WordTokenizer(max_len=8)
    a = tk.encode("Pick the RIPEST apple, on the left tree!")
    assert a.shape == (8,) and a[0] == tk.w2i["pick"] and a[3] == tk.w2i["apple"]
    oov = tk.encode("grab zzyzx")
    assert oov[0] >= len(tk.VOCAB) + 2 and np.array_equal(oov, tk.encode("grab zzyzx"))   # deterministic hash
    assert tk.encode("").sum() == 0
    assert tk.encode(" ".join(["apple"] * 20)).shape == (8,)


def test_action_tokenizer_round_trip_within_half_bin():
    at = ActionTokenizer(n_bins=64)
    a = np.random.default_rng(0).uniform(EE_LOW, EE_HIGH, (5000, 7)).astype(np.float32)
    err = np.abs(at.decode(at.encode(a)) - a)
    assert np.all(err <= at.width / 2 + 1e-6)
    assert at.encode(EE_HIGH[None] * 5).max() == 63 and at.encode(EE_LOW[None] * 5).min() == 0


def test_renderer_and_labels():
    rng = np.random.default_rng(0)
    img, fr = render_scene(rng, 2, 3)
    assert img.shape == (IH, IW, 3) and img.dtype == np.uint8
    assert (fr["side"] == 1).sum() == 2 and np.all(fr["u"][fr["side"] == 1] < IW / 2 + 5)
    s = make_sample(rng, task="pick_fruit", side=-1, attr="ripest")
    assert s["skill"] == SKILL_NAMES.index("pick_fruit") and s["uv"][0] > 0.4 and "right" in s["instruction"]
    assert preprocess_image(img).shape == (1, 3, 64, 64)


def test_overfit_tiny_dataset():
    torch.manual_seed(0)
    d = make_dataset(24, seed=3)
    m = TinyVLA(VLAConfig(d=48, layers=2, heads=4, ff=96, n_bins=32))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    b = to_batch(d, m)
    for _ in range(150):
        loss, parts = m.loss(b)
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    r = metrics(m, d)
    assert r["skill_acc"] == 1.0 and r["side_acc"] == 1.0
    assert parts["ee"] < 0.3


def _shipped():
    p = ckpt.MODELS_DIR / "vla_tiny.pt"
    if not p.exists():
        pytest.skip("models/vla_tiny.pt not trained")
    ck = ckpt.load(p, "vla_tiny")
    m = TinyVLA(VLAConfig(**ck["config"]))
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def test_language_conditioning_matters():
    m = _shipped()
    val = make_dataset(300, seed=777)
    base = metrics(m, val)
    empty = metrics(m, val, instructions=[""] * 300)
    swap = [s.replace("left", "@").replace("right", "left").replace("@", "right") for s in val["instruction"]]
    swapped = metrics(m, val, instructions=swap)
    assert base["skill_acc"] > 0.95 and base["side_acc"] > 0.95
    assert empty["skill_acc"] < base["skill_acc"] - 0.5           # ablation: no instruction
    assert swapped["side_acc"] < 0.1                              # follows the (swapped) words
    pick = val["uv_mask"] > 0
    p0 = m.predict(val["image_raw"][pick], [val["instruction"][i] for i in np.nonzero(pick)[0]], val["proprio"][pick])
    p1 = m.predict(val["image_raw"][pick], [swap[i] for i in np.nonzero(pick)[0]], val["proprio"][pick])
    # target point moves to the other tree (other image half) when left/right are swapped
    assert np.mean(np.sign(p0["uv"][:, 0] - 0.5) != np.sign(p1["uv"][:, 0] - 0.5)) > 0.9
    assert base["target_px_err"] < 6.0


def test_inference_latency_under_5ms():
    m = _shipped()
    torch.set_num_threads(1)
    d = make_dataset(1, seed=1)
    x = (d["image_raw"], d["instruction"], d["proprio"])
    for _ in range(5):
        m.predict(*x)
    ts = []
    for _ in range(30):
        t = time.perf_counter(); m.predict(*x); ts.append(time.perf_counter() - t)
    assert np.median(ts) * 1e3 < 5.0
