"""Tiny Vision-Language-Action transformer (RT-1 / OpenVLA-style, CPU-sized).

Inputs
  image       (B,3,64,64) float in [0,1]; :func:`preprocess_image` resizes any
              (H,W,3) uint8 camera frame (e.g. ImageMsg 96x72) bilinearly.
  tokens      (B,L) int64 word ids from :class:`WordTokenizer` (0 = pad).
  proprio     (B,P) float (P = PROPRIO_DIM = 6: ee position relative to the
              robot base (3, m), gripper closed flag, holding flag, battery).
Sequence = [64 image patch tokens (8x8 px patches)] + [L text tokens] +
[1 proprio token] + [H action readout tokens] -> pre-LN transformer encoder
(d=64, 3 layers, 4 heads by default).

Outputs (two heads, both trained; brain chooses via ``mode``)
  low-level ("ee"):  per readout token h and action dim j, logits over
      ``n_bins`` uniform bins (RT-1 discretisation) of the canonical ee7 action
      [dx,dy,dz (m, world), droll,dpitch,dyaw (rad), grip (-1 open..+1 close)]
      -> action chunk (B,H,7) by bin centres (:class:`ActionTokenizer`).
  skill ("skill"):   from readout token 0: skill logits over ``SKILL_NAMES``,
      side logits {left(+1), right(-1)} and a 2-D target (u,v) in normalised
      image coordinates [0,1] (pixel / width, height) for pick_fruit, from a
      *pointing head*: softmax attention of readout token 0 over the image
      patch tokens -> expected patch centre + bounded offset (+-half a patch);
      the attention map is returned as 'point_probs' (explainability / GUI).
"""
from __future__ import annotations

import re
import zlib
from dataclasses import asdict, dataclass

import numpy as np
import torch

from . import torch_setup  # noqa: F401  (aarch64 mkldnn fix)
import torch.nn as nn
import torch.nn.functional as F

SKILL_NAMES = ["pick_fruit", "pick_visible", "scan_tree", "goto", "unload", "recharge",
               "hover_or_wait", "return_home"]
PROPRIO_DIM = 6
EE_DIM = 7
# canonical ee7 action range used for binning
EE_LOW = np.array([-0.05, -0.05, -0.05, -0.2, -0.2, -0.2, -1.0], np.float32)
EE_HIGH = -EE_LOW


class WordTokenizer:
    """Lower-case word tokenizer with a fixed in-domain vocabulary; out-of-vocab
    words are hashed (crc32, deterministic) into ``n_hash`` buckets so any
    instruction is embeddable. ids: 0 pad, 1 unk(unused), 2..V+1 vocab,
    V+2..V+1+n_hash hash buckets."""

    VOCAB = ("pick harvest the a an apple apples fruit fruits pear peach orange cherry ripest ripe "
             "least unripe greenest green red reddest highest lowest top bottom nearest closest farthest "
             "biggest largest smallest on in at of from to left right tree trees row side visible all every "
             "scan inspect look survey go move drive fly unload empty bin dump recharge charge battery "
             "return home base wait hover stay hold and then please one first next up down").split()

    def __init__(self, max_len: int = 16, n_hash: int = 64):
        self.max_len, self.n_hash = max_len, n_hash
        self.w2i = {w: i + 2 for i, w in enumerate(self.VOCAB)}
        self.vocab_size = len(self.VOCAB) + 2 + n_hash

    def words(self, text: str) -> list[str]:
        return re.findall(r"[a-z]+", text.lower())

    def encode(self, text: str) -> np.ndarray:
        ids = []
        for w in self.words(text)[: self.max_len]:
            ids.append(self.w2i.get(w, len(self.VOCAB) + 2 + zlib.crc32(w.encode()) % self.n_hash))
        out = np.zeros(self.max_len, np.int64)
        out[: len(ids)] = ids
        return out

    def batch(self, texts) -> np.ndarray:
        return np.stack([self.encode(t) for t in texts])


class ActionTokenizer:
    """Uniform per-dimension binning of continuous actions in [low, high].
    encode: bin index in [0, n_bins-1] (values outside clipped);
    decode: bin centre. Round-trip error <= bin width / 2 inside the range."""

    def __init__(self, low=EE_LOW, high=EE_HIGH, n_bins: int = 64):
        self.low, self.high = np.asarray(low, np.float32), np.asarray(high, np.float32)
        self.n_bins = n_bins
        self.width = (self.high - self.low) / n_bins

    def encode(self, a: np.ndarray) -> np.ndarray:
        a = np.clip(np.asarray(a, np.float32), self.low, self.high)
        return np.clip(np.floor((a - self.low) / self.width), 0, self.n_bins - 1).astype(np.int64)

    def decode(self, b) -> np.ndarray:
        return self.low + (np.asarray(b, np.float32) + 0.5) * self.width


def preprocess_image(img: np.ndarray, size: int = 64) -> torch.Tensor:
    """(H,W,3) uint8 or (B,H,W,3) -> (B,3,size,size) float [0,1] (bilinear resize)."""
    x = torch.as_tensor(np.asarray(img))
    if x.dim() == 3:
        x = x[None]
    x = x.permute(0, 3, 1, 2).float() / 255.0
    if x.shape[-1] != size or x.shape[-2] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return x


@dataclass
class VLAConfig:
    img_size: int = 64
    patch: int = 8
    d: int = 64
    layers: int = 3
    heads: int = 4
    ff: int = 128
    max_len: int = 16
    n_hash: int = 64
    horizon: int = 4
    n_bins: int = 64
    dropout: float = 0.0


class TinyVLA(nn.Module):
    def __init__(self, cfg: VLAConfig | None = None):
        super().__init__()
        self.cfg = c = cfg or VLAConfig()
        self.tok = WordTokenizer(c.max_len, c.n_hash)
        self.act_tok = ActionTokenizer(n_bins=c.n_bins)
        n_patch = (c.img_size // c.patch) ** 2
        self.patch = nn.Conv2d(3, c.d, c.patch, c.patch)
        self.img_pos = nn.Parameter(torch.randn(1, n_patch, c.d) * 0.02)
        self.txt = nn.Embedding(self.tok.vocab_size, c.d, padding_idx=0)
        self.txt_pos = nn.Parameter(torch.randn(1, c.max_len, c.d) * 0.02)
        self.prop = nn.Linear(PROPRIO_DIM, c.d)
        self.readout = nn.Parameter(torch.randn(1, c.horizon, c.d) * 0.02)
        self.type_emb = nn.Parameter(torch.randn(4, c.d) * 0.02)
        layer = nn.TransformerEncoderLayer(c.d, c.heads, c.ff, c.dropout, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.enc = nn.TransformerEncoder(layer, c.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(c.d)
        self.ee_head = nn.Linear(c.d, EE_DIM * c.n_bins)
        self.skill_head = nn.Linear(c.d, len(SKILL_NAMES))
        self.side_head = nn.Linear(c.d, 2)
        # pointing head: attention of readout token 0 over image patches -> expected patch centre
        self.point_q, self.point_k = nn.Linear(c.d, c.d), nn.Linear(c.d, c.d)
        self.uv_off = nn.Linear(c.d, 2)
        g = c.img_size // c.patch
        ii, jj = torch.meshgrid(torch.arange(g), torch.arange(g), indexing="ij")
        self.register_buffer("patch_uv", torch.stack([(jj.flatten() + 0.5) / g, (ii.flatten() + 0.5) / g], 1))

    def forward(self, image: torch.Tensor, tokens: torch.Tensor, proprio: torch.Tensor) -> dict:
        B = image.shape[0]
        c = self.cfg
        x_img = self.patch(image).flatten(2).transpose(1, 2) + self.img_pos + self.type_emb[0]
        x_txt = self.txt(tokens) + self.txt_pos[:, : tokens.shape[1]] + self.type_emb[1]
        x_pro = self.prop(proprio)[:, None] + self.type_emb[2]
        x_ro = self.readout.expand(B, -1, -1) + self.type_emb[3]
        seq = torch.cat([x_img, x_txt, x_pro, x_ro], 1)
        pad = torch.cat([torch.zeros(B, x_img.shape[1], dtype=torch.bool), tokens == 0,
                         torch.zeros(B, 1 + c.horizon, dtype=torch.bool)], 1)
        h = self.norm(self.enc(seq, src_key_padding_mask=pad))
        ro = h[:, -c.horizon:]
        n_img = x_img.shape[1]
        att = torch.einsum("bd,bnd->bn", self.point_q(ro[:, 0]), self.point_k(h[:, :n_img])) / c.d ** 0.5
        p_pt = att.softmax(-1)
        uv = p_pt @ self.patch_uv + (0.5 / (c.img_size // c.patch)) * torch.tanh(self.uv_off(ro[:, 0]))
        return {"ee_logits": self.ee_head(ro).view(B, c.horizon, EE_DIM, c.n_bins),
                "skill_logits": self.skill_head(ro[:, 0]),
                "side_logits": self.side_head(ro[:, 0]),
                "uv": uv.clamp(0, 1), "point_logits": att}

    # ------------------------------------------------------------------ helpers
    def inputs(self, images, instructions, proprio) -> tuple:
        img = images if torch.is_tensor(images) else preprocess_image(images, self.cfg.img_size)
        tok = torch.as_tensor(self.tok.batch([instructions] if isinstance(instructions, str) else instructions))
        pro = torch.as_tensor(np.asarray(proprio, np.float32).reshape(-1, PROPRIO_DIM))
        return img, tok, pro

    @torch.no_grad()
    def predict(self, image, instruction, proprio) -> dict:
        """Single or batched inference. Returns numpy: 'ee_chunk' (B,H,7),
        'skill' (list[str]), 'side' (B,) in {+1,-1}, 'uv' (B,2), 'skill_probs'."""
        out = self(*self.inputs(image, instruction, proprio))
        bins = out["ee_logits"].argmax(-1).numpy()
        sp = out["skill_logits"].softmax(-1).numpy()
        return {"ee_chunk": self.act_tok.decode(bins), "skill": [SKILL_NAMES[i] for i in sp.argmax(1)],
                "skill_probs": sp, "side": np.where(out["side_logits"].argmax(-1).numpy() == 0, 1, -1),
                "uv": out["uv"].numpy(), "point_probs": out["point_logits"].softmax(-1).numpy()}

    def loss(self, batch: dict) -> tuple[torch.Tensor, dict]:
        out = self(batch["image"], batch["tokens"], batch["proprio"])
        c = self.cfg
        l_ee = F.cross_entropy(out["ee_logits"].reshape(-1, c.n_bins), batch["ee_bins"].reshape(-1))
        l_sk = F.cross_entropy(out["skill_logits"], batch["skill"])
        side_t = (batch["side"] < 0).long()
        m = batch["side_mask"].float()
        l_side = (F.cross_entropy(out["side_logits"], side_t, reduction="none") * m).sum() / m.sum().clamp(min=1)
        mu = batch["uv_mask"].float()
        l_uv = ((((out["uv"] - batch["uv"]) ** 2).sum(-1)) * mu).sum() / mu.sum().clamp(min=1)
        # auxiliary pointing loss: CE of the attention map against the patch containing the target
        g = c.img_size // c.patch
        cell = (batch["uv"].clamp(0, 0.999) * g).long()
        tgt = cell[:, 1] * g + cell[:, 0]
        l_pt = (F.cross_entropy(out["point_logits"], tgt, reduction="none") * mu).sum() / mu.sum().clamp(min=1)
        loss = l_ee + l_sk + 0.5 * l_side + 20.0 * l_uv + 0.5 * l_pt
        return loss, {"ee": l_ee.item(), "skill": l_sk.item(), "side": l_side.item(), "uv": l_uv.item(),
                      "point": l_pt.item()}


def config_dict(cfg: VLAConfig) -> dict:
    return asdict(cfg)
