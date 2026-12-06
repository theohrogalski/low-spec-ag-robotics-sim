"""Pluggable VLA backends behind one interface.

    adapter.predict(image, instruction, proprio) -> np.ndarray (H, D)   native action chunk
    adapter.predict_ee7(image, instruction, proprio) -> np.ndarray (H, 7)  canonical chunk

Canonical *ee7* action (shared with the builtin TinyVLA):
``[dx, dy, dz (m), droll, dpitch, dyaw (rad), grip]`` with grip in [-1, 1],
+1 = close, -1 = open. ``frame`` says how dx,dy,dz are expressed: 'world'
(map) or 'base' (robot base_link, rotated by the estimated yaw when turned into
a Command).

Shared pieces
  ActionNormalizer   (un)normalisation with dataset stats: mean/std, min/max or
                     q01/q99 (OpenVLA/openpi style: a = 0.5 (n + 1)(q99 - q01) + q01)
  ActionMapping      native vector <-> ee7 (index map, scale, gripper
                     convention, frame); exact inverse for round-trip tests
  TemporalEnsembler  ACT-style temporal ensembling of overlapping chunks
                     (Zhao et al. 2023): w_i = exp(-m * i), i = 0 oldest
  ChunkExecutor      'receding' (execute k steps then re-query) or 'ensemble'
                     (query every tick, ensemble)

Backends (``vla_backend`` in the brain config)
  builtin       TinyVLA (agsim.control.learning.vla_model), in-process
  openvla_http  OpenVLA REST server (openvla/vla-scripts/deploy.py): POST
                {image (H,W,3) uint8 json_numpy, instruction, unnorm_key} to
                http://host:8000/act -> 7-D action [dxyz, drpy, gripper(0 close..1 open)]
  openpi        Physical Intelligence openpi policy server (pi0 / pi0-FAST):
                websocket ws://host:8000, msgpack-numpy frames; on connect the
                server sends metadata; client sends obs dict, gets {"actions": (H, D)}.
                Implemented with the standard library (RFC 6455 client +
                msgpack subset) when ``websockets``/``msgpack`` are absent.
  lerobot       Hugging Face LeRobot policy (SmolVLA, ACT, Diffusion, pi0) loaded
                in-process by repo id via a lazy import (pip install lerobot);
                observation dict {"observation.images.<cam>": (1,3,H,W) float
                [0,1], "observation.state": (1,P), "task": [instruction]} ->
                select_action -> (1, D).

Every remote/optional backend raises :class:`AdapterUnavailable` on transport /
import failure; the VLA brain catches it, warns once and falls back to the
builtin model or a safe hold command (see agsim.control.brains.vla).
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import struct
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from urllib.parse import urlparse

import numpy as np


class AdapterUnavailable(RuntimeError):
    """Backend cannot be used right now (server down, lib missing, bad reply)."""


# ====================================================================== normalisation
class ActionNormalizer:
    """Per-dimension action (un)normalisation.

    stats: {'mean','std'} -> z-score; {'q01','q99'} or {'min','max'} -> [-1,1].
    Optional 'mask' (bool per dim, False = leave dim untouched, e.g. gripper)."""

    def __init__(self, stats: dict | None = None):
        self.stats = {k: (np.asarray(v, np.float64) if k != "mask" else np.asarray(v, bool))
                      for k, v in (stats or {}).items()}
        s = self.stats
        if "mean" in s:
            self.kind = "z"
        elif "q01" in s:
            self.kind, self.lo, self.hi = "q", s["q01"], s["q99"]
        elif "min" in s:
            self.kind, self.lo, self.hi = "q", s["min"], s["max"]
        else:
            self.kind = "none"

    def _mask(self, a):
        m = self.stats.get("mask")
        return np.ones(a.shape[-1], bool) if m is None else m

    def normalize(self, a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, np.float64)
        if self.kind == "none":
            return a.copy()
        if self.kind == "z":
            n = (a - self.stats["mean"]) / np.maximum(self.stats["std"], 1e-8)
        else:
            n = 2 * (a - self.lo) / np.maximum(self.hi - self.lo, 1e-8) - 1
        return np.where(self._mask(a), n, a)

    def unnormalize(self, n: np.ndarray) -> np.ndarray:
        n = np.asarray(n, np.float64)
        if self.kind == "none":
            return n.copy()
        if self.kind == "z":
            a = n * self.stats["std"] + self.stats["mean"]
        else:
            a = 0.5 * (n + 1) * (self.hi - self.lo) + self.lo
        return np.where(self._mask(n), a, n)


@dataclass
class ActionMapping:
    """native action vector -> canonical ee7.

    gripper conventions: 'close_positive' (native in [-1,1], +1 close; openpi
    LIBERO), 'open_is_1' (native in [0,1], 1 open; OpenVLA), 'close_is_1'
    (native in [0,1], 1 close; LeRobot SO-100/ALOHA-style), 'none'."""
    xyz_idx: tuple = (0, 1, 2)
    rot_idx: tuple | None = (3, 4, 5)
    grip_idx: int | None = 6
    xyz_scale: float = 1.0
    rot_scale: float = 1.0
    gripper: str = "close_positive"
    frame: str = "base"
    max_step: float = 0.05            # clip |dxyz| per step (m), safety
    native_dim: int = 7

    def to_ee7(self, a: np.ndarray) -> np.ndarray:
        a = np.atleast_2d(np.asarray(a, np.float64))
        out = np.zeros((a.shape[0], 7))
        out[:, :3] = a[:, list(self.xyz_idx)] * self.xyz_scale
        if self.rot_idx is not None:
            out[:, 3:6] = a[:, list(self.rot_idx)] * self.rot_scale
        if self.grip_idx is not None and self.gripper != "none":
            g = a[:, self.grip_idx]
            out[:, 6] = {"close_positive": g, "open_is_1": 1 - 2 * g, "close_is_1": 2 * g - 1}[self.gripper]
        else:
            out[:, 6] = -1.0
        out[:, 6] = np.clip(out[:, 6], -1, 1)
        n = np.linalg.norm(out[:, :3], axis=1, keepdims=True)
        out[:, :3] *= np.minimum(1.0, self.max_step / np.maximum(n, 1e-12))
        return out

    def from_ee7(self, e: np.ndarray) -> np.ndarray:
        """Inverse map (for tests / dataset conversion); unclipped."""
        e = np.atleast_2d(np.asarray(e, np.float64))
        a = np.zeros((e.shape[0], self.native_dim))
        a[:, list(self.xyz_idx)] = e[:, :3] / self.xyz_scale
        if self.rot_idx is not None:
            a[:, list(self.rot_idx)] = e[:, 3:6] / self.rot_scale
        if self.grip_idx is not None and self.gripper != "none":
            g = e[:, 6]
            a[:, self.grip_idx] = {"close_positive": g, "open_is_1": (1 - g) / 2, "close_is_1": (g + 1) / 2}[self.gripper]
        return a


# ====================================================================== chunk execution
class TemporalEnsembler:
    """ACT temporal ensembling. ``add(t, chunk)`` registers a chunk predicted at
    tick t (chunk[i] is for tick t+i); ``get(t)`` returns the weighted mean of
    all predictions for tick t with w = exp(-m * i), i = 0 the oldest."""

    def __init__(self, m: float = 0.1):
        self.m = m
        self.chunks: list[tuple[int, np.ndarray]] = []

    def reset(self):
        self.chunks.clear()

    def add(self, t: int, chunk: np.ndarray) -> None:
        self.chunks.append((int(t), np.asarray(chunk, np.float64)))

    def get(self, t: int) -> np.ndarray | None:
        self.chunks = [(s, c) for s, c in self.chunks if s + len(c) > t]
        preds = [c[t - s] for s, c in self.chunks if 0 <= t - s < len(c)]
        if not preds:
            return None
        w = np.exp(-self.m * np.arange(len(preds)))
        return np.sum(w[:, None] * np.asarray(preds), 0) / w.sum()


class ChunkExecutor:
    """Decides when to query the model and which action to execute this tick.
    mode 'receding': query, execute ``exec_steps`` actions, re-query.
    mode 'ensemble': query every ``query_every`` ticks, temporally ensemble."""

    def __init__(self, mode: str = "receding", exec_steps: int = 4, query_every: int = 1, m: float = 0.1):
        self.mode, self.exec_steps, self.query_every = mode, exec_steps, query_every
        self.ens = TemporalEnsembler(m)
        self.reset()

    def reset(self):
        self.t = 0
        self.queue: list[np.ndarray] = []
        self.ens.reset()
        self.last_query = -10 ** 9

    def need_query(self) -> bool:
        if self.mode == "ensemble":
            return self.t - self.last_query >= self.query_every or self.ens.get(self.t) is None
        return len(self.queue) == 0

    def push(self, chunk: np.ndarray) -> None:
        chunk = np.atleast_2d(chunk)
        self.last_query = self.t
        if self.mode == "ensemble":
            self.ens.add(self.t, chunk)
        else:
            self.queue = list(chunk[: max(1, self.exec_steps)])

    def pop(self) -> np.ndarray | None:
        a = self.ens.get(self.t) if self.mode == "ensemble" else (self.queue.pop(0) if self.queue else None)
        self.t += 1
        return a


# ====================================================================== base adapter
class VLAAdapter:
    name = "base"

    def __init__(self, cfg: dict | None = None):
        cfg = dict(cfg or {})
        self.cfg = cfg
        self.mapping = ActionMapping(**{**self.default_mapping(), **cfg.get("mapping", {})})
        self.normalizer = ActionNormalizer(cfg.get("action_stats"))
        self.normalized_output = bool(cfg.get("normalized_output", False))
        self.last_request: dict | None = None     # for debugging / tests

    def default_mapping(self) -> dict:
        return {}

    def predict(self, image: np.ndarray, instruction: str, proprio: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict_ee7(self, image, instruction, proprio) -> np.ndarray:
        a = np.atleast_2d(self.predict(image, instruction, proprio))
        if self.normalized_output:
            a = self.normalizer.unnormalize(a)
        return self.mapping.to_ee7(a)

    def reset(self) -> None:
        pass

    def close(self) -> None:
        pass


def resize_nn(img: np.ndarray, hw: tuple[int, int] | None) -> np.ndarray:
    """Nearest-neighbour resize of (H,W,3) uint8 (no deps); None -> unchanged."""
    if hw is None:
        return np.ascontiguousarray(img)
    H, W = img.shape[:2]
    yi = (np.arange(hw[0]) * H / hw[0]).astype(int)
    xi = (np.arange(hw[1]) * W / hw[1]).astype(int)
    return np.ascontiguousarray(img[yi][:, xi])


# ---------------------------------------------------------------------- builtin
class BuiltinAdapter(VLAAdapter):
    name = "builtin"

    def __init__(self, cfg=None, model=None):
        super().__init__(cfg)
        self.model = model
        self.last_output: dict | None = None

    def default_mapping(self):
        return dict(gripper="close_positive", frame="base")

    def predict(self, image, instruction, proprio):
        out = self.model.predict(image, instruction, np.asarray(proprio, np.float32)[None])
        self.last_output = out
        return out["ee_chunk"][0]


# ---------------------------------------------------------------------- json_numpy
def json_numpy_encode(obj):
    """json_numpy wire format: ndarray -> {"__numpy__": b64, "dtype": str, "shape": list}."""
    if isinstance(obj, np.ndarray):
        a = np.ascontiguousarray(obj)
        return {"__numpy__": base64.b64encode(a.tobytes()).decode("ascii"), "dtype": a.dtype.str,
                "shape": list(a.shape)}
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(type(obj))


def json_numpy_hook(d: dict):
    if "__numpy__" in d:
        return np.frombuffer(base64.b64decode(d["__numpy__"]), dtype=np.dtype(d["dtype"])).reshape(d["shape"])
    return d


class OpenVLAHTTPAdapter(VLAAdapter):
    """OpenVLA REST client (``vla-scripts/deploy.py``: FastAPI POST /act).

    cfg: url (default http://127.0.0.1:8000/act), unnorm_key (e.g.
    'bridge_orig'), timeout_s (2.0), image_size [224, 224] or null (send raw),
    encoding 'json_numpy' | 'list'. Reply: 7-D action (json_numpy dict, plain
    list, or a JSON string of either). Default mapping: base frame, gripper
    'open_is_1' (OpenVLA: 0 = close, 1 = open)."""
    name = "openvla_http"

    def default_mapping(self):
        return dict(gripper="open_is_1", frame="base", native_dim=7)

    def __init__(self, cfg=None, opener=None):
        super().__init__(cfg)
        c = self.cfg
        self.url = c.get("url", os.environ.get("AGSIM_OPENVLA_URL", "http://127.0.0.1:8000/act"))
        self.timeout = float(c.get("timeout_s", 2.0))
        _isz = c.get("image_size", (224, 224))
        self.image_size = tuple(_isz) if _isz else None
        self.encoding = c.get("encoding", "json_numpy")
        self.unnorm_key = c.get("unnorm_key")
        self._open = opener or urllib.request.urlopen

    def build_payload(self, image, instruction, proprio) -> dict:
        img = resize_nn(np.asarray(image, np.uint8), self.image_size)
        payload = {"image": json_numpy_encode(img) if self.encoding == "json_numpy" else img.tolist(),
                   "instruction": str(instruction)}
        if self.unnorm_key:
            payload["unnorm_key"] = self.unnorm_key
        return payload

    def predict(self, image, instruction, proprio):
        payload = self.build_payload(image, instruction, proprio)
        body = json.dumps(payload).encode()
        self.last_request = {"url": self.url, "payload": payload}
        req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
        try:
            with self._open(req, timeout=self.timeout) as r:
                raw = r.read()
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise AdapterUnavailable(f"openvla_http {self.url}: {e!r}") from e
        return self.parse_reply(raw)

    @staticmethod
    def parse_reply(raw) -> np.ndarray:
        try:
            obj = json.loads(raw, object_hook=json_numpy_hook)
            if isinstance(obj, str):                    # double-encoded JSON string
                obj = json.loads(obj, object_hook=json_numpy_hook)
            if isinstance(obj, dict):
                obj = obj.get("action", obj.get("actions"))
            a = np.asarray(obj, np.float64)
        except Exception as e:
            raise AdapterUnavailable(f"openvla_http: bad reply {raw[:80]!r}: {e!r}") from e
        if a.ndim == 0 or a.shape[-1] < 7:
            raise AdapterUnavailable(f"openvla_http: expected 7-D action, got shape {a.shape}")
        return np.atleast_2d(a)


# ---------------------------------------------------------------------- msgpack (numpy) codec
try:  # pragma: no cover - optional fast path
    import msgpack as _msgpack
except ImportError:  # pragma: no cover
    _msgpack = None


def _np_to_ext(obj):
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in "VOc":
            raise TypeError(f"unsupported dtype {obj.dtype}")
        return {b"__ndarray__": True, b"data": np.ascontiguousarray(obj).tobytes(), b"dtype": obj.dtype.str,
                b"shape": list(obj.shape)}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _ext_to_np(d):
    if isinstance(d, dict):
        if d.get(b"__ndarray__") or d.get("__ndarray__"):
            g = lambda k: d.get(k.encode(), d.get(k))
            dt = g("dtype"); dt = dt.decode() if isinstance(dt, bytes) else dt
            return np.frombuffer(g("data"), dtype=np.dtype(dt)).reshape(g("shape"))
        if d.get(b"__npgeneric__") or d.get("__npgeneric__"):
            g = lambda k: d.get(k.encode(), d.get(k))
            dt = g("dtype"); dt = dt.decode() if isinstance(dt, bytes) else dt
            return np.dtype(dt).type(g("data"))
    return d


def mp_pack(obj) -> bytes:
    """msgpack with openpi's msgpack_numpy array convention (stdlib fallback)."""
    if _msgpack is not None:
        return _msgpack.packb(obj, default=_np_to_ext, use_bin_type=True)
    out = bytearray()
    _pack(obj, out)
    return bytes(out)


def mp_unpack(b: bytes):
    if _msgpack is not None:
        return _msgpack.unpackb(b, object_hook=_ext_to_np, raw=False, strict_map_key=False)
    obj, _ = _unpack(memoryview(b), 0)
    return obj


def _pack(o, out: bytearray):
    o = _np_to_ext(o) if isinstance(o, (np.ndarray, np.generic)) else o
    if o is None:
        out.append(0xC0)
    elif o is True or o is False:
        out.append(0xC3 if o else 0xC2)
    elif isinstance(o, int):
        if 0 <= o < 128:
            out.append(o)
        elif -32 <= o < 0:
            out.append(o & 0xFF)
        elif o >= 0:
            out += b"\xcf" + struct.pack(">Q", o)
        else:
            out += b"\xd3" + struct.pack(">q", o)
    elif isinstance(o, float):
        out += b"\xcb" + struct.pack(">d", o)
    elif isinstance(o, str):
        s = o.encode()
        n = len(s)
        if n < 32:
            out.append(0xA0 | n)
        elif n < 256:
            out += bytes([0xD9, n])
        elif n < 65536:
            out += b"\xda" + struct.pack(">H", n)
        else:
            out += b"\xdb" + struct.pack(">I", n)
        out += s
    elif isinstance(o, (bytes, bytearray, memoryview)):
        s = bytes(o)
        n = len(s)
        if n < 256:
            out += bytes([0xC4, n])
        elif n < 65536:
            out += b"\xc5" + struct.pack(">H", n)
        else:
            out += b"\xc6" + struct.pack(">I", n)
        out += s
    elif isinstance(o, (list, tuple)):
        n = len(o)
        out += bytes([0x90 | n]) if n < 16 else (b"\xdc" + struct.pack(">H", n) if n < 65536 else b"\xdd" + struct.pack(">I", n))
        for x in o:
            _pack(x, out)
    elif isinstance(o, dict):
        n = len(o)
        out += bytes([0x80 | n]) if n < 16 else (b"\xde" + struct.pack(">H", n) if n < 65536 else b"\xdf" + struct.pack(">I", n))
        for k, v in o.items():
            _pack(k, out)
            _pack(v, out)
    else:
        raise TypeError(f"cannot msgpack {type(o)}")


def _unpack(b: memoryview, i: int):
    t = b[i]; i += 1
    rd = lambda fmt, n: (struct.unpack(fmt, b[i:i + n])[0], i + n)
    if t <= 0x7F:
        return t, i
    if t >= 0xE0:
        return t - 256, i
    if 0xA0 <= t <= 0xBF:
        n = t & 0x1F
        return bytes(b[i:i + n]).decode(), i + n
    if 0x90 <= t <= 0x9F:
        return _unpack_arr(b, i, t & 0x0F)
    if 0x80 <= t <= 0x8F:
        return _unpack_map(b, i, t & 0x0F)
    if t == 0xC0:
        return None, i
    if t in (0xC2, 0xC3):
        return t == 0xC3, i
    if t in (0xC4, 0xC5, 0xC6):
        n, i = rd({0xC4: ">B", 0xC5: ">H", 0xC6: ">I"}[t], {0xC4: 1, 0xC5: 2, 0xC6: 4}[t])
        return bytes(b[i:i + n]), i + n
    if t in (0xD9, 0xDA, 0xDB):
        n, i = rd({0xD9: ">B", 0xDA: ">H", 0xDB: ">I"}[t], {0xD9: 1, 0xDA: 2, 0xDB: 4}[t])
        return bytes(b[i:i + n]).decode(), i + n
    fmts = {0xCA: (">f", 4), 0xCB: (">d", 8), 0xCC: (">B", 1), 0xCD: (">H", 2), 0xCE: (">I", 4), 0xCF: (">Q", 8),
            0xD0: (">b", 1), 0xD1: (">h", 2), 0xD2: (">i", 4), 0xD3: (">q", 8)}
    if t in fmts:
        return rd(*fmts[t])
    if t in (0xDC, 0xDD):
        n, i = rd(">H" if t == 0xDC else ">I", 2 if t == 0xDC else 4)
        return _unpack_arr(b, i, n)
    if t in (0xDE, 0xDF):
        n, i = rd(">H" if t == 0xDE else ">I", 2 if t == 0xDE else 4)
        return _unpack_map(b, i, n)
    raise ValueError(f"unsupported msgpack type 0x{t:02x}")


def _unpack_arr(b, i, n):
    out = []
    for _ in range(n):
        x, i = _unpack(b, i)
        out.append(x)
    return out, i


def _unpack_map(b, i, n):
    d = {}
    for _ in range(n):
        k, i = _unpack(b, i)
        v, i = _unpack(b, i)
        d[k] = v
    return _ext_to_np(d), i


# ---------------------------------------------------------------------- minimal websocket (RFC 6455)
def ws_send(sock, payload: bytes, opcode: int = 0x2, mask: bool = True) -> None:
    hdr = bytearray([0x80 | opcode])
    n = len(payload)
    mbit = 0x80 if mask else 0
    if n < 126:
        hdr.append(mbit | n)
    elif n < 65536:
        hdr.append(mbit | 126); hdr += struct.pack(">H", n)
    else:
        hdr.append(mbit | 127); hdr += struct.pack(">Q", n)
    if mask:
        key = os.urandom(4)
        arr = np.frombuffer(payload, np.uint8)
        k = np.frombuffer((key * (n // 4 + 1))[:n], np.uint8)
        payload = (arr ^ k).tobytes()
        hdr += key
    sock.sendall(bytes(hdr) + payload)


def _recv_exact(sock, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("websocket closed")
        buf += chunk
    return bytes(buf)


def ws_recv(sock) -> tuple[int, bytes]:
    """Receive one complete message (handles fragmentation, answers pings)."""
    data, op0 = bytearray(), None
    while True:
        b0, b1 = _recv_exact(sock, 2)
        fin, op = b0 & 0x80, b0 & 0x0F
        n = b1 & 0x7F
        if n == 126:
            n = struct.unpack(">H", _recv_exact(sock, 2))[0]
        elif n == 127:
            n = struct.unpack(">Q", _recv_exact(sock, 8))[0]
        key = _recv_exact(sock, 4) if b1 & 0x80 else None
        p = _recv_exact(sock, n)
        if key:
            p = (np.frombuffer(p, np.uint8) ^ np.frombuffer((key * (n // 4 + 1))[:n], np.uint8)).tobytes()
        if op == 0x9:                 # ping -> pong
            ws_send(sock, p, 0xA)
            continue
        if op == 0xA:
            continue
        if op == 0x8:
            raise ConnectionError("websocket closed by peer")
        if op != 0:
            op0 = op
        data += p
        if fin:
            return op0, bytes(data)


def ws_connect(url: str, timeout: float) -> socket.socket:
    u = urlparse(url)
    if u.scheme != "ws":
        raise AdapterUnavailable("only ws:// supported by the stdlib websocket client")
    sock = socket.create_connection((u.hostname, u.port or 80), timeout=timeout)
    return ws_client_handshake(sock, u)


def ws_client_handshake(sock, u) -> socket.socket:
    """HTTP/1.1 Upgrade handshake on an already-connected socket (u = urlparse(url))."""
    key = base64.b64encode(os.urandom(16)).decode()
    req = (f"GET {u.path or '/'} HTTP/1.1\r\nHost: {u.hostname}:{u.port or 80}\r\nUpgrade: websocket\r\n"
           f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n")
    sock.sendall(req.encode())
    resp = b""
    while not resp.endswith(b"\r\n\r\n"):
        # one byte at a time: the server may send its first frame (openpi metadata) right
        # after the 101 response; a larger recv would swallow it and the client would hang
        c = sock.recv(1)
        if not c:
            raise ConnectionError("handshake failed")
        resp += c
        if len(resp) > 16384:
            raise ConnectionError("handshake: response header too long")
    if b" 101 " not in resp.split(b"\r\n", 1)[0]:
        raise ConnectionError(f"handshake rejected: {resp[:60]!r}")
    accept = base64.b64encode(hashlib.sha1((key + _WS_GUID).encode()).digest())
    if accept not in resp:
        raise ConnectionError("handshake: bad Sec-WebSocket-Accept")
    return sock


_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def ws_accept_value(key: str) -> str:
    """Server side Sec-WebSocket-Accept for a client key (RFC 6455 sec. 4.2.2)."""
    return base64.b64encode(hashlib.sha1((key + _WS_GUID).encode()).digest()).decode()


class OpenPIAdapter(VLAAdapter):
    """openpi policy-server client (``openpi_client.WebsocketClientPolicy`` protocol).

    cfg: url (ws://127.0.0.1:8000), timeout_s (5.0), image_size [224,224],
    keys: mapping of our inputs to the server's observation keys; default is the
    LIBERO example: {'image': 'observation/image', 'wrist_image':
    'observation/wrist_image', 'state': 'observation/state', 'prompt': 'prompt'},
    state_dim (8: proprio zero-padded/truncated). Reply {'actions': (H, D)}.
    Default mapping: base frame, gripper 'close_positive', D = 7."""
    name = "openpi"

    def default_mapping(self):
        return dict(gripper="close_positive", frame="base", native_dim=7)

    def __init__(self, cfg=None, connect=None):
        super().__init__(cfg)
        c = self.cfg
        self._connect_fn = connect or ws_connect     # (url, timeout) -> connected, upgraded socket
        self.url = c.get("url", os.environ.get("AGSIM_OPENPI_URL", "ws://127.0.0.1:8000"))
        self.timeout = float(c.get("timeout_s", 5.0))
        _isz = c.get("image_size", (224, 224))
        self.image_size = tuple(_isz) if _isz else None
        self.keys = {"image": "observation/image", "wrist_image": "observation/wrist_image",
                     "state": "observation/state", "prompt": "prompt", **c.get("keys", {})}
        self.state_dim = int(c.get("state_dim", 8))
        self.sock = None
        self.metadata: dict = {}

    def _connect(self):
        try:
            self.sock = self._connect_fn(self.url, self.timeout)
            op, meta = ws_recv(self.sock)
            self.metadata = mp_unpack(meta) if op == 0x2 else {}
        except (OSError, ConnectionError, ValueError) as e:
            self.close()
            raise AdapterUnavailable(f"openpi {self.url}: {e!r}") from e

    def build_obs(self, image, instruction, proprio) -> dict:
        img = resize_nn(np.asarray(image, np.uint8), self.image_size)
        st = np.zeros(self.state_dim, np.float32)
        p = np.asarray(proprio, np.float32).ravel()[: self.state_dim]
        st[: p.size] = p
        obs = {self.keys["image"]: img, self.keys["state"]: st, self.keys["prompt"]: str(instruction)}
        if self.keys.get("wrist_image"):
            obs[self.keys["wrist_image"]] = img
        return obs

    def predict(self, image, instruction, proprio):
        if self.sock is None:
            self._connect()
        obs = self.build_obs(image, instruction, proprio)
        self.last_request = obs
        try:
            ws_send(self.sock, mp_pack(obs))
            op, data = ws_recv(self.sock)
        except (OSError, ConnectionError) as e:
            self.close()
            raise AdapterUnavailable(f"openpi {self.url}: {e!r}") from e
        if op == 0x1:   # text frame = server-side error traceback
            raise AdapterUnavailable(f"openpi server error: {data[:200]!r}")
        try:
            out = mp_unpack(data)
            a = np.asarray(out["actions"], np.float64)
        except Exception as e:
            raise AdapterUnavailable(f"openpi: bad reply: {e!r}") from e
        return np.atleast_2d(a)

    def close(self):
        if self.sock is not None:
            try:
                ws_send(self.sock, b"", 0x8)
                self.sock.close()
            except OSError:
                pass
        self.sock = None


# ---------------------------------------------------------------------- LeRobot
class LeRobotAdapter(VLAAdapter):
    """In-process Hugging Face LeRobot policy.

    cfg: repo_id (e.g. 'lerobot/smolvla_base'), policy_type ('smolvla' | 'act' |
    'diffusion' | 'pi0'; default inferred from repo id), camera_key
    ('observation.images.front'), state_key ('observation.state'), state_dim,
    image_size [H, W] or null, device (default agsim.gpu.device()).
    Requires ``pip install lerobot`` (optional extra 'vla-local'); weights are
    downloaded by LeRobot on first use (never in tests: pass ``policy=``).
    LeRobot keeps its own action queue, so ``predict`` returns a 1-step chunk;
    default mapping: base frame, gripper 'close_is_1', D = 7."""
    name = "lerobot"

    def default_mapping(self):
        return dict(gripper="close_is_1", frame="base", native_dim=7)

    def __init__(self, cfg=None, policy=None):
        super().__init__(cfg)
        c = self.cfg
        self.camera_key = c.get("camera_key", "observation.images.front")
        self.state_key = c.get("state_key", "observation.state")
        self.state_dim = int(c.get("state_dim", 6))
        self.image_size = tuple(c["image_size"]) if c.get("image_size") else None
        self.policy = policy if policy is not None else self._load()

    def _load(self):
        repo = self.cfg.get("repo_id")
        if not repo:
            raise AdapterUnavailable("lerobot: cfg.repo_id required")
        ptype = self.cfg.get("policy_type") or next(
            (k for k in ("smolvla", "pi0", "act", "diffusion") if k in repo.lower()), "act")
        try:
            try:
                from lerobot.policies.factory import get_policy_class          # lerobot >= 0.3
            except ImportError:
                from lerobot.common.policies.factory import get_policy_class   # older layout
        except ImportError as e:
            raise AdapterUnavailable("lerobot not installed: pip install 'agsim[vla-local]' (lerobot)") from e
        try:
            from agsim.gpu import device
            pol = get_policy_class(ptype).from_pretrained(repo)
            pol.to(device()).eval()
            return pol
        except Exception as e:
            raise AdapterUnavailable(f"lerobot: failed to load {repo!r}: {e!r}") from e

    def build_obs(self, image, instruction, proprio) -> dict:
        import torch
        from agsim.gpu import device
        img = resize_nn(np.asarray(image, np.uint8), self.image_size)
        st = np.zeros(self.state_dim, np.float32)
        p = np.asarray(proprio, np.float32).ravel()[: self.state_dim]
        st[: p.size] = p
        dev = device()
        return {self.camera_key: torch.as_tensor(img).permute(2, 0, 1)[None].float().div(255).to(dev),
                self.state_key: torch.as_tensor(st)[None].to(dev),
                "task": [str(instruction)]}

    def predict(self, image, instruction, proprio):
        import torch
        obs = self.build_obs(image, instruction, proprio)
        self.last_request = obs
        try:
            with torch.no_grad():
                a = self.policy.select_action(obs)
        except Exception as e:
            raise AdapterUnavailable(f"lerobot select_action failed: {e!r}") from e
        return np.atleast_2d(a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a))

    def reset(self):
        if hasattr(self.policy, "reset"):
            self.policy.reset()


BACKENDS = {"builtin": BuiltinAdapter, "openvla_http": OpenVLAHTTPAdapter, "openpi": OpenPIAdapter,
            "lerobot": LeRobotAdapter}


def ExternalVLAAdapter(cfg: dict | None = None):
    """Back-compat factory: remote foundation-model VLA over the network.
    cfg['protocol'] in {'openvla_http' (default), 'openpi'}."""
    cfg = dict(cfg or {})
    return BACKENDS[cfg.pop("protocol", "openvla_http")](cfg)
