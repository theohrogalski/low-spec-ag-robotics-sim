"""Diffusion policy: schedule properties, forward-noising statistics vs theory,
tiny overfit, DDIM determinism, dataset format, shipped checkpoint imitation
quality (held-out MSE, closed-loop success vs expert)."""
import numpy as np
import pytest
import torch

from agsim.control.learning import checkpoint as ckpt
from agsim.control.learning.datasets import chunk_indices, load_dataset, save_npz, split_episodes
from agsim.control.learning.diffusion import (ChunkPolicy, DiffusionConfig, DiffusionPolicy, NoiseSchedule,
                                              action_mse, train_diffusion)
from agsim.control.learning.expert import ScriptedExpert, collect_demos
from agsim.control.learning.pick_env import evaluate


@pytest.mark.parametrize("kind", ["linear", "cosine"])
@pytest.mark.parametrize("T", [10, 50, 1000])
def test_schedule_properties(kind, T):
    s = NoiseSchedule(T, kind)
    ab = s.alphas_cumprod.double()
    assert torch.all(ab[1:] < ab[:-1])                    # strictly decreasing
    assert 0 < ab[-1] < 0.05 and 0.9 < ab[0] < 1          # ~pure noise at T, ~clean at 1
    assert torch.all((s.betas > 0) & (s.betas < 1))
    np.testing.assert_allclose(ab.numpy(), np.cumprod(1 - s.betas.double().numpy()), rtol=1e-4)  # float32 storage


def test_forward_noising_matches_theory():
    s = NoiseSchedule(50, "cosine")
    g = torch.Generator().manual_seed(0)
    n = 200000
    x0 = torch.full((n, 1), 0.7)
    for t in (0, 10, 25, 49):
        xt = s.q_sample(x0, torch.full((n,), t), torch.randn(n, 1, generator=g))
        ab = float(s.alphas_cumprod[t])
        m, v = float(xt.mean()), float(xt.var())
        assert m == pytest.approx(np.sqrt(ab) * 0.7, abs=5 * np.sqrt((1 - ab) / n) + 1e-6)
        assert v == pytest.approx(1 - ab, rel=0.02, abs=1e-5)


def test_overfit_two_modes_and_ddim_determinism():
    """Two observations -> two distinct constant action chunks: the policy must
    reproduce both (sanity of training + conditioning + DDIM)."""
    torch.manual_seed(0)
    n, H = 400, 4
    obs = np.zeros((n, 3), np.float32)
    obs[n // 2:, 0] = 1.0
    act = np.where(obs[:, :1] > 0.5, np.array([0.8, -0.5]), np.array([-0.6, 0.4])).astype(np.float32)
    d = {"obs_x": obs, "action": act, "episode_id": np.arange(n) // 10, "t": np.zeros(n)}
    cfg = DiffusionConfig(horizon=H, T=20, infer_steps=5, hidden=64, n_blocks=2, lr=3e-3, batch=128)
    pol, hist = train_diffusion(d, cfg, epochs=120, verbose=False)
    o = torch.tensor([[0.0, 0, 0], [1.0, 0, 0]])
    out = pol.sample(o, generator=torch.Generator().manual_seed(1))
    np.testing.assert_allclose(out[0].numpy(), np.tile([-0.6, 0.4], (H, 1)), atol=0.1)
    np.testing.assert_allclose(out[1].numpy(), np.tile([0.8, -0.5], (H, 1)), atol=0.1)
    out2 = pol.sample(o, generator=torch.Generator().manual_seed(1))
    assert torch.equal(out, out2)
    ddpm = pol.sample(o, method="ddpm", generator=torch.Generator().manual_seed(2))
    np.testing.assert_allclose(ddpm[1].numpy(), np.tile([0.8, -0.5], (H, 1)), atol=0.15)


def test_chunk_indices_and_recorder_format(tmp_path):
    ep = np.array([0, 0, 0, 1, 1, 2])
    np.testing.assert_array_equal(chunk_indices(ep, 3),
                                  [[0, 1, 2], [1, 2, 2], [2, 2, 2], [3, 4, 4], [4, 4, 4], [5, 5, 5]])
    d = collect_demos(4, n_envs=4, seed=0)
    save_npz(tmp_path / "dataset" / "a.npz", d, {"src": "test"})
    save_npz(tmp_path / "dataset" / "b.npz", d)
    L = load_dataset(tmp_path)                       # run dir -> dataset/*.npz
    assert len(L["action"]) == 2 * len(d["action"])
    assert len(np.unique(L["episode_id"])) == 8      # ids made unique across files
    tr, va = split_episodes(L, 0.25)
    assert not set(tr["episode_id"]) & set(va["episode_id"])
    with pytest.raises(KeyError):
        np.savez(tmp_path / "bad.npz", action=d["action"])
        load_dataset(tmp_path / "bad.npz")


def test_shipped_checkpoint_imitation():
    from agsim.control.learning.pick_controller import load_diffusion_policy
    if not (ckpt.MODELS_DIR / "diffusion_pick.pt").exists():
        pytest.skip("models/diffusion_pick.pt not trained")
    cp, pol, ok = load_diffusion_policy("diffusion_pick.pt")
    assert ok and ckpt.n_params(pol) < 300000
    held = collect_demos(40, n_envs=20, seed=999)        # fresh held-out demos (unseen seed)
    mse = action_mse(pol, held)
    assert mse < 0.06 and mse < 0.5 * float(held["action"].var(0).mean())
    exp = evaluate(ScriptedExpert(), 100, seed=21)
    dif = evaluate(ChunkPolicy(pol), 100, seed=21)
    assert dif["success"] > 0.75 and dif["success"] > exp["success"] - 0.2
