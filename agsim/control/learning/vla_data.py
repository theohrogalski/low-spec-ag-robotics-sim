"""Synthetic vision-language-action data for the tiny VLA.

Each sample is a 96x72 RGB "camera" frame (same size as the default ImageMsg)
of two trees (left / right half of the image) with 1-4 fruits each (colour =
ripeness, green -> red; partially occluded by random leaves), a natural
language instruction, proprioception, and the expert labels:

* pick instructions ("pick the ripest apple on the left tree", "harvest the
  lowest fruit from the right tree", ...; attributes ripest/reddest,
  least ripe/greenest, highest/top, lowest/bottom, nearest/closest) select a
  unique target fruit -> skill ``pick_fruit``, side, target (u,v)/(W,H), and
  low-level ee7 chunk = 4 proportional steps of the end effector toward the
  target's 3-D position (grip +1 once within 5 cm);
* other instructions map to skills: scan_tree / pick_visible / goto (side),
  unload, recharge, return_home, hover_or_wait (ee chunk = hold, grip -1).

3-D geometry: pinhole camera (fx = fy = 80 px, cx = 48, cy = 36) looking along
world +x; pixel (u, v) at depth z -> world offset (z, -(u-cx) z/fx, -(v-cy) z/fy).
Proprio = [ee offset from camera/base (3, m), gripper closed, holding, battery].
The fruit parameter ranges mirror PickEnv / world crops (ripeness 0.3-1).
"""
from __future__ import annotations

import numpy as np

from .vla_model import EE_HIGH, EE_LOW, PROPRIO_DIM, SKILL_NAMES

W, H = 96, 72
FX = FY = 80.0
CX, CY = W / 2, H / 2
ATTRS = {
    "ripest": ("ripest", "reddest", "ripe"),
    "least": ("least ripe", "greenest", "unripe"),
    "highest": ("highest", "top"),
    "lowest": ("lowest", "bottom"),
    "nearest": ("nearest", "closest", "biggest"),
}
FRUIT_WORDS = ("apple", "fruit")
SIDE_WORDS = {+1: "left", -1: "right"}
OTHER = {
    "scan_tree": ("scan the {s} tree", "inspect the {s} tree", "survey the {s} side"),
    "pick_visible": ("harvest all visible fruit on the {s} tree", "pick every apple on the {s} side"),
    "goto": ("go to the {s} tree", "move to the {s} side"),
    "unload": ("unload the fruit at the bin", "go empty the bin", "dump fruit in the bin"),
    "recharge": ("recharge the battery", "go charge"),
    "return_home": ("return home", "go back to base"),
    "hover_or_wait": ("wait here", "hold and wait", "hover"),
}


def _ellipse(img, cx, cy, rx, ry, col, alpha=1.0):
    y, x = np.ogrid[:H, :W]
    m = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1.0
    img[m] = (1 - alpha) * img[m] + alpha * np.asarray(col, np.float32)


def render_scene(rng: np.random.Generator, n_left: int, n_right: int):
    """Returns (image uint8 (H,W,3), fruits dict with arrays u, v, z, ripe, side, r_px)."""
    img = np.zeros((H, W, 3), np.float32)
    sky = np.linspace(0, 1, H)[:, None, None]
    img[:] = (1 - sky) * np.array([150, 190, 235]) + sky * np.array([120, 160, 110])
    img[int(H * 0.8):] = np.array([90, 130, 60]) + rng.normal(0, 5, 3)
    fr = {k: [] for k in ("u", "v", "z", "ripe", "side", "r_px")}
    for side, n, cx0 in ((+1, n_left, W * 0.25), (-1, n_right, W * 0.75)):
        cx = cx0 + rng.normal(0, 3)
        img[int(H * 0.55):int(H * 0.85), int(cx - 2):int(cx + 2)] = (100, 70, 40)
        _ellipse(img, cx, H * 0.38, 20 + rng.normal(0, 2), 22 + rng.normal(0, 2),
                 np.array([40, 105, 45]) + rng.normal(0, 8, 3))
        us = []
        for _ in range(n):
            for _try in range(20):     # keep fruits apart so the target is unambiguous
                u, v = cx + rng.uniform(-15, 15), H * 0.38 + rng.uniform(-17, 17)
                if all(abs(u - a) + abs(v - b) > 9 for a, b in us):
                    break
            us.append((u, v))
            z = rng.uniform(0.8, 1.6)
            ripe = rng.uniform(0.3, 1.0)
            fr["u"].append(u); fr["v"].append(v); fr["z"].append(z); fr["ripe"].append(ripe)
            fr["side"].append(side); fr["r_px"].append(4.5 / z + 1.0)
    order = np.argsort(-np.asarray(fr["z"]))   # far first
    for i in order:
        col = (1 - fr["ripe"][i]) * np.array([110, 170, 40]) + fr["ripe"][i] * np.array([205, 25, 25])
        _ellipse(img, fr["u"][i], fr["v"][i], fr["r_px"][i], fr["r_px"][i], col)
    for _ in range(rng.integers(2, 7)):        # occluding leaves (semi-transparent)
        _ellipse(img, rng.uniform(5, W - 5), rng.uniform(10, H * 0.7), rng.uniform(2, 4), rng.uniform(1.5, 3),
                 (30, 90, 35), alpha=0.85)
    img = img * rng.uniform(0.8, 1.2) + rng.normal(0, 4, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), {k: np.asarray(v) for k, v in fr.items()}


def pixel_to_world(u, v, z):
    return np.stack([z, -(u - CX) * z / FX, -(v - CY) * z / FY], -1)


def select_target(fr: dict, attr: str, side: int) -> int:
    idx = np.nonzero(fr["side"] == side)[0]
    key = {"ripest": -fr["ripe"], "least": fr["ripe"], "highest": fr["v"], "lowest": -fr["v"],
           "nearest": fr["z"]}[attr]
    return int(idx[np.argmin(key[idx])])


def ee_chunk_toward(ee0: np.ndarray, target: np.ndarray, horizon: int) -> np.ndarray:
    out, ee = [], ee0.copy()
    for _ in range(horizon):
        d = np.clip(0.5 * (target - ee), EE_LOW[:3], EE_HIGH[:3])
        grip = 1.0 if np.linalg.norm(target - ee) < 0.05 else -1.0
        out.append(np.r_[d, 0.0, 0.0, 0.0, grip])
        ee = ee + d
    return np.asarray(out, np.float32)


def make_sample(rng: np.random.Generator, horizon: int = 4, p_pick: float = 0.6, task: str | None = None,
                side: int | None = None, attr: str | None = None, scene=None):
    """One sample dict (numpy): image_raw, instruction, proprio, ee (H,7), skill, side, uv, masks."""
    img, fr = scene if scene is not None else render_scene(rng, rng.integers(1, 5), rng.integers(1, 5))
    side = side if side is not None else int(rng.choice([1, -1]))
    ee0 = np.array([rng.uniform(0.0, 0.6), rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)])
    proprio = np.r_[ee0, 0.0, 0.0, rng.uniform(0.3, 1.0)].astype(np.float32)
    if task is None:
        task = "pick_fruit" if rng.random() < p_pick else str(rng.choice(list(OTHER)))
    uv, uv_mask, side_mask = np.zeros(2, np.float32), 0, 1
    if task == "pick_fruit":
        attr = attr or str(rng.choice(list(ATTRS)))
        word = str(rng.choice(ATTRS[attr]))
        verb = str(rng.choice(["pick", "harvest", "pick", "get"]))
        prep = str(rng.choice(["on", "from"]))
        instr = f"{verb} the {word} {rng.choice(FRUIT_WORDS)} {prep} the {SIDE_WORDS[side]} tree"
        j = select_target(fr, attr, side)
        tgt = pixel_to_world(fr["u"][j], fr["v"][j], fr["z"][j])
        ee = ee_chunk_toward(ee0, tgt, horizon)
        uv = np.array([fr["u"][j] / W, fr["v"][j] / H], np.float32)
        uv_mask = 1
    else:
        instr = str(rng.choice(OTHER[task])).format(s=SIDE_WORDS[side])
        side_mask = int("{s}" in OTHER[task][0])
        ee = np.tile(np.r_[0, 0, 0, 0, 0, 0, -1.0].astype(np.float32), (horizon, 1))
    return dict(image_raw=img, instruction=instr, proprio=proprio, ee=ee, skill=SKILL_NAMES.index(task),
                side=side, side_mask=side_mask, uv=uv, uv_mask=uv_mask)


def make_dataset(n: int, seed: int = 0, horizon: int = 4, p_pick: float = 0.6) -> dict:
    rng = np.random.default_rng(seed)
    s = [make_sample(rng, horizon, p_pick) for _ in range(n)]
    out = {k: np.stack([x[k] for x in s]) for k in s[0] if k != "instruction"}
    out["instruction"] = [x["instruction"] for x in s]
    return out


def to_batch(d: dict, model, idx=None) -> dict:
    """numpy dataset -> torch batch for TinyVLA.loss (images resized to 64x64)."""
    import torch
    from .vla_model import preprocess_image
    idx = np.arange(len(d["skill"])) if idx is None else idx
    return {"image": preprocess_image(d["image_raw"][idx], model.cfg.img_size),
            "tokens": torch.as_tensor(model.tok.batch([d["instruction"][i] for i in idx])),
            "proprio": torch.as_tensor(d["proprio"][idx]),
            "ee_bins": torch.as_tensor(model.act_tok.encode(d["ee"][idx])),
            "skill": torch.as_tensor(d["skill"][idx]), "side": torch.as_tensor(d["side"][idx]),
            "side_mask": torch.as_tensor(d["side_mask"][idx]), "uv": torch.as_tensor(d["uv"][idx]),
            "uv_mask": torch.as_tensor(d["uv_mask"][idx])}


def metrics(model, d: dict, instructions=None) -> dict:
    """Accuracy metrics; ``instructions`` overrides the text (ablations)."""
    import torch
    instr = d["instruction"] if instructions is None else instructions
    with torch.no_grad():
        p = model.predict(d["image_raw"], instr, d["proprio"])
    pick = d["uv_mask"] > 0
    uv_err = np.linalg.norm((p["uv"] - d["uv"]) * np.array([W, H]), axis=1)
    return {"skill_acc": float(np.mean(np.array([SKILL_NAMES.index(s) for s in p["skill"]]) == d["skill"])),
            "side_acc": float(np.mean((p["side"] == d["side"])[d["side_mask"] > 0])),
            "target_px_err": float(np.median(uv_err[pick])) if pick.any() else float("nan"),
            "target_hit": float(np.mean(uv_err[pick] < 5.0)) if pick.any() else float("nan"),
            "ee_mae": float(np.mean(np.abs(p["ee_chunk"][..., :3] - d["ee"][..., :3]))),
            "ee_dir_cos": float(np.mean(np.sum(p["ee_chunk"][:, 0, :3] * d["ee"][:, 0, :3], -1) /
                                        (np.linalg.norm(p["ee_chunk"][:, 0, :3], axis=-1) *
                                         np.linalg.norm(d["ee"][:, 0, :3], axis=-1) + 1e-9))[pick]))}
