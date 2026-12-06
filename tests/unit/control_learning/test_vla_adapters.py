"""VLA backends without network access: fake OpenVLA REST opener, fake openpi
websocket server on a socketpair, fake LeRobot policy. Checks request payloads,
wire codecs, action normalisation, action mapping round trips, ensembling."""
import io
import json
import socket
import threading
import types
import urllib.error
from urllib.parse import urlparse

import numpy as np
import pytest

from agsim.control.learning import vla_adapters as va


IMG = (np.arange(72 * 96 * 3) % 251).astype(np.uint8).reshape(72, 96, 3)
PRO = np.array([0.4, 0.1, 0.6, 0.0, 0.0, 0.9], np.float32)


# ------------------------------------------------------------------ shared pieces
@pytest.mark.parametrize("stats", [
    {"mean": [0.1, -0.2, 0.0], "std": [0.5, 2.0, 1.0]},
    {"q01": [-0.05, -0.1, 0.0], "q99": [0.05, 0.1, 1.0]},
    {"min": [-1, -2, 0], "max": [1, 2, 1], "mask": [True, True, False]},
])
def test_normalizer_round_trip(stats):
    n = va.ActionNormalizer(stats)
    a = np.random.default_rng(0).normal(size=(20, 3))
    np.testing.assert_allclose(n.unnormalize(n.normalize(a)), a, atol=1e-12)


def test_normalizer_q99_convention():
    n = va.ActionNormalizer({"q01": [-2.0], "q99": [6.0]})
    np.testing.assert_allclose(n.unnormalize(np.array([[-1.0], [0.0], [1.0]]))[:, 0], [-2, 2, 6])


@pytest.mark.parametrize("grip", ["close_positive", "open_is_1", "close_is_1"])
def test_mapping_round_trip(grip):
    m = va.ActionMapping(gripper=grip, xyz_scale=0.5, rot_scale=2.0, max_step=10.0)
    e = np.random.default_rng(1).uniform(-1, 1, (16, 7)) * [0.02, 0.02, 0.02, 0.1, 0.1, 0.1, 1]
    np.testing.assert_allclose(m.to_ee7(m.from_ee7(e)), e, atol=1e-12)


def test_mapping_gripper_semantics_and_clip():
    assert va.ActionMapping(gripper="open_is_1").to_ee7(np.r_[np.zeros(6), 1.0])[0, 6] == -1   # open
    assert va.ActionMapping(gripper="open_is_1").to_ee7(np.r_[np.zeros(6), 0.0])[0, 6] == 1    # close
    assert va.ActionMapping(gripper="close_is_1").to_ee7(np.r_[np.zeros(6), 1.0])[0, 6] == 1
    big = va.ActionMapping(max_step=0.05).to_ee7(np.r_[1.0, 0, 0, 0, 0, 0, 0])
    assert np.linalg.norm(big[0, :3]) == pytest.approx(0.05)


def test_temporal_ensembler_oracle():
    e = va.TemporalEnsembler(m=0.5)
    e.add(0, np.array([[0.0], [10.0], [20.0]]))     # predicts ticks 0,1,2
    e.add(1, np.array([[12.0], [22.0], [32.0]]))    # predicts ticks 1,2,3
    assert e.get(0)[0] == 0.0
    w = np.exp(-0.5 * np.arange(2))
    assert e.get(1)[0] == pytest.approx((w[0] * 10 + w[1] * 12) / w.sum())
    assert e.get(3)[0] == 32.0
    assert e.get(9) is None


def test_chunk_executor_receding_and_ensemble():
    ex = va.ChunkExecutor("receding", exec_steps=2)
    assert ex.need_query()
    ex.push(np.arange(8).reshape(4, 2))
    assert ex.pop()[0] == 0 and not ex.need_query()
    assert ex.pop()[0] == 2 and ex.need_query()
    ex = va.ChunkExecutor("ensemble", query_every=2)
    ex.push(np.ones((4, 1)))
    ex.pop()
    assert not ex.need_query()
    ex.pop()
    assert ex.need_query()


def test_json_numpy_and_msgpack_codecs(monkeypatch):
    a = np.random.default_rng(0).normal(size=(3, 4)).astype(np.float32)
    enc = json.dumps({"x": va.json_numpy_encode(a)})
    np.testing.assert_array_equal(json.loads(enc, object_hook=va.json_numpy_hook)["x"], a)
    monkeypatch.setattr(va, "_msgpack", None)          # force the stdlib implementation
    obj = {"prompt": "pick the apple", "n": -5, "big": 2 ** 40, "f": 1.5, "flag": True, "none": None,
           "img": IMG[:4, :4], "state": np.arange(8, dtype=np.float32), "lst": [1, "a", b"b"] * 7,
           "long": "x" * 300}
    back = va.mp_unpack(va.mp_pack(obj))
    assert back["prompt"] == "pick the apple" and back["n"] == -5 and back["big"] == 2 ** 40
    assert back["flag"] is True and back["none"] is None and back["lst"] == obj["lst"]
    np.testing.assert_array_equal(back["img"], IMG[:4, :4])
    assert back["img"].dtype == np.uint8 and back["long"] == "x" * 300


# ------------------------------------------------------------------ OpenVLA REST
class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_openvla_payload_and_action_mapping():
    seen = {}
    action = np.array([0.01, -0.02, 0.005, 0.1, 0.0, -0.1, 0.0])       # gripper 0 => close

    def opener(req, timeout):
        seen["url"], seen["timeout"] = req.full_url, timeout
        seen["body"] = json.loads(req.data, object_hook=va.json_numpy_hook)
        return _Resp(json.dumps(va.json_numpy_encode(action)).encode())

    ad = va.OpenVLAHTTPAdapter({"url": "http://vla.local:8000/act", "unnorm_key": "bridge_orig"}, opener=opener)
    e7 = ad.predict_ee7(IMG, "pick the ripest apple", PRO)
    assert seen["url"] == "http://vla.local:8000/act"
    assert seen["body"]["instruction"] == "pick the ripest apple" and seen["body"]["unnorm_key"] == "bridge_orig"
    img = seen["body"]["image"]
    assert img.shape == (224, 224, 3) and img.dtype == np.uint8
    np.testing.assert_allclose(e7[0, :6], action[:6])
    assert e7[0, 6] == 1.0                                               # OpenVLA 0 = close -> +1
    # round trip through the inverse mapping
    np.testing.assert_allclose(ad.mapping.from_ee7(e7)[0], action, atol=1e-12)


def test_openvla_reply_variants_and_failure():
    a = [0.0] * 6 + [1.0]
    for raw in (json.dumps(a), json.dumps(json.dumps(a)), json.dumps({"action": a})):
        np.testing.assert_allclose(va.OpenVLAHTTPAdapter.parse_reply(raw)[0], a)
    with pytest.raises(va.AdapterUnavailable):
        va.OpenVLAHTTPAdapter.parse_reply(b"<html>oops")

    def down(req, timeout):
        raise urllib.error.URLError("connection refused")
    with pytest.raises(va.AdapterUnavailable):
        va.OpenVLAHTTPAdapter({}, opener=down).predict(IMG, "x", PRO)


# ------------------------------------------------------------------ openpi websocket
def _fake_openpi_server(sock, received, chunk):
    f = sock.makefile("rb")
    lines = []
    while True:
        ln = f.readline()
        if ln in (b"\r\n", b""):
            break
        lines.append(ln.decode().strip())
    key = next(x.split(":", 1)[1].strip() for x in lines if x.lower().startswith("sec-websocket-key"))
    received["handshake"] = lines[0]
    sock.sendall(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                  f"Sec-WebSocket-Accept: {va.ws_accept_value(key)}\r\n\r\n").encode())
    va.ws_send(sock, va.mp_pack({"policy": "pi0_fast_libero"}), mask=False)       # metadata
    op, data = va.ws_recv(sock)
    received["obs"] = va.mp_unpack(data)
    big = va.mp_pack({"actions": chunk})
    half = len(big) // 2                                                           # fragmented reply
    sock.sendall(bytes([0x02, 126]) + half.to_bytes(2, "big") + big[:half])
    rest = big[half:]
    sock.sendall(bytes([0x80, 126]) + len(rest).to_bytes(2, "big") + rest)


def test_openpi_protocol_with_fake_server():
    cli, srv = socket.socketpair()
    received = {}
    chunk = np.random.default_rng(0).uniform(-1, 1, (10, 7)).astype(np.float32)
    th = threading.Thread(target=_fake_openpi_server, args=(srv, received, chunk), daemon=True)
    th.start()
    ad = va.OpenPIAdapter({"url": "ws://pi.local:8000"},
                          connect=lambda url, t: va.ws_client_handshake(cli, urlparse(url)))
    out = ad.predict(IMG, "pick the ripest apple on the left tree", PRO)
    th.join(5)
    assert received["handshake"].startswith("GET / HTTP/1.1")
    assert ad.metadata == {"policy": "pi0_fast_libero"}
    obs = received["obs"]
    assert obs["prompt"] == "pick the ripest apple on the left tree"
    assert obs["observation/image"].shape == (224, 224, 3) and obs["observation/image"].dtype == np.uint8
    np.testing.assert_allclose(obs["observation/state"][:6], PRO)
    assert obs["observation/state"].shape == (8,)
    np.testing.assert_allclose(out, chunk, atol=1e-7)
    e7 = ad.mapping.to_ee7(out)
    assert e7.shape == (10, 7) and np.all(np.linalg.norm(e7[:, :3], axis=1) <= 0.05 + 1e-9)
    ad.close()
    srv.close()


def test_ws_handshake_keeps_frame_sent_with_101():
    """Server sends the 101 response and its first frame in one segment (race that used to
    hang the client: the handshake read swallowed the metadata frame)."""
    cli, srv = socket.socketpair()

    def server():
        req = b""
        while b"\r\n\r\n" not in req:
            req += srv.recv(1024)
        key = next(ln.split(b":", 1)[1].strip().decode() for ln in req.split(b"\r\n")
                   if ln.lower().startswith(b"sec-websocket-key"))
        meta = io.BytesIO()
        frame_sock = types.SimpleNamespace(sendall=meta.write)
        va.ws_send(frame_sock, va.mp_pack({"policy": "x"}), mask=False)
        srv.sendall(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                     f"Sec-WebSocket-Accept: {va.ws_accept_value(key)}\r\n\r\n").encode() + meta.getvalue())
    th = threading.Thread(target=server, daemon=True)
    th.start()
    cli.settimeout(5.0)
    va.ws_client_handshake(cli, urlparse("ws://pi.local:8000"))
    op, data = va.ws_recv(cli)
    assert va.mp_unpack(data) == {"policy": "x"}
    th.join(5)
    cli.close(); srv.close()


def test_openpi_unreachable_raises_unavailable():
    def refuse(url, t):
        raise ConnectionRefusedError("no server")
    with pytest.raises(va.AdapterUnavailable):
        va.OpenPIAdapter({}, connect=refuse).predict(IMG, "x", PRO)


# ------------------------------------------------------------------ LeRobot
class FakeLeRobotPolicy:
    def __init__(self):
        self.calls, self.n_reset = [], 0

    def select_action(self, batch):
        import torch
        self.calls.append(batch)
        return torch.tensor([[0.02, 0.0, -0.01, 0.0, 0.0, 0.0, 1.0]])

    def reset(self):
        self.n_reset += 1


def test_lerobot_obs_dict_and_mapping():
    pol = FakeLeRobotPolicy()
    ad = va.LeRobotAdapter({"camera_key": "observation.images.top", "state_dim": 6}, policy=pol)
    e7 = ad.predict_ee7(IMG, "pick the apple", PRO)
    b = pol.calls[0]
    assert set(b) == {"observation.images.top", "observation.state", "task"}
    assert tuple(b["observation.images.top"].shape) == (1, 3, 72, 96)
    assert float(b["observation.images.top"].max()) <= 1.0
    np.testing.assert_allclose(b["observation.state"].numpy()[0], PRO)
    assert b["task"] == ["pick the apple"]
    np.testing.assert_allclose(e7[0], [0.02, 0.0, -0.01, 0, 0, 0, 1.0], atol=1e-6)
    ad.reset()
    assert pol.n_reset == 1


def test_lerobot_missing_is_graceful():
    with pytest.raises(va.AdapterUnavailable):
        va.LeRobotAdapter({"repo_id": "lerobot/smolvla_base"})      # lerobot not installed / no download
    with pytest.raises(va.AdapterUnavailable):
        va.LeRobotAdapter({})
