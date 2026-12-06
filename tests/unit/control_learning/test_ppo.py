"""PPO: oracle convergence (bandit optimum, discounted-LQR Riccati gain), GAE vs a
slow reference, running-norm statistics, and the shipped pick checkpoint."""
import os

import numpy as np
import pytest
import torch

from agsim.control.learning import checkpoint as ckpt
from agsim.control.learning.pick_env import ACT_DIM, evaluate
from agsim.control.learning.ppo import PPO, PPOConfig, RunningNorm, gae
from agsim.control.learning.sanity_envs import BanditEnv, LQREnv


def test_bandit_converges_to_optimum():
    env = BanditEnv(64, target=(0.4, -0.3))
    p = PPO(env, PPOConfig(n_steps=8, minibatch=256, epochs=4, hidden=(), norm_obs=False, lr=1e-2,
                           ent_coef=0, init_log_std=-1, target_kl=0))
    p.train(total_steps=64 * 8 * 50, verbose=False)
    np.testing.assert_allclose(p.ac.act(np.ones((1, 1), np.float32))[0], [0.4, -0.3], atol=0.05)


def test_lqr_gain_matches_riccati():
    env = LQREnv(64, gamma=0.9)
    K = env.optimal_gain()
    assert K == pytest.approx(0.5884, abs=1e-3)       # closed form for A=B=Q=R=1, gamma=0.9
    p = PPO(env, PPOConfig(n_steps=32, minibatch=512, epochs=6, hidden=(), norm_obs=False, lr=3e-3, gamma=0.9,
                           lam=1.0, ent_coef=0, init_log_std=-1.0, target_kl=0))
    p.train(total_steps=64 * 32 * 80, verbose=False)
    xs = np.linspace(-0.5, 0.5, 5, dtype=np.float32)[:, None]
    u = p.ac.act(xs)[:, 0] * env.u_scale
    gain = -np.polyfit(xs[:, 0], u, 1)[0]
    assert gain == pytest.approx(K, rel=0.10)


def test_gae_matches_reference():
    rng = np.random.default_rng(0)
    T, N, g, lam = 20, 3, 0.95, 0.9
    r, v = rng.normal(size=(T, N)), rng.normal(size=(T, N))
    d = (rng.random((T, N)) < 0.15).astype(float)
    lv = rng.normal(size=N)
    adv, ret = gae(r, v, d, lv, g, lam)
    ref = np.zeros((T, N))
    for n in range(N):                    # slow reference: explicit sum of discounted TD errors
        for t in range(T):
            acc, w = 0.0, 1.0
            for k in range(t, T):
                nv = lv[n] if k == T - 1 else v[k + 1, n]
                delta = r[k, n] + g * nv * (1 - d[k, n]) - v[k, n]
                acc += w * delta
                if d[k, n]:
                    break
                w *= g * lam
            ref[t, n] = acc
    np.testing.assert_allclose(adv, ref, atol=1e-10)
    np.testing.assert_allclose(ret, adv + v)
    # lam = 1 -> Monte-Carlo returns minus value
    adv1, ret1 = gae(r, v, np.zeros((T, N)), np.zeros(N), g, 1.0)
    mc = np.array([[sum(g ** (k - t) * r[k, n] for k in range(t, T)) for n in range(N)] for t in range(T)])
    np.testing.assert_allclose(ret1, mc, atol=1e-10)


def test_running_norm_matches_numpy():
    x = np.random.default_rng(1).normal(3.0, 2.0, (1000, 4)).astype(np.float32)
    rn = RunningNorm(4)
    for c in np.array_split(x, 7):
        rn.update(torch.as_tensor(c))
    np.testing.assert_allclose(rn.mean.numpy(), x.mean(0), rtol=1e-4)
    np.testing.assert_allclose(rn.var.numpy(), x.var(0), rtol=1e-3)


def test_shipped_checkpoint_beats_random():
    from agsim.control.learning.pick_controller import load_ppo_policy
    path = ckpt.MODELS_DIR / "ppo_pick.pt"
    if not path.exists():
        pytest.skip("models/ppo_pick.pt not trained")
    fn, ac, ok = load_ppo_policy(str(path))
    assert ok
    assert ckpt.n_params(ac) < 20000
    rng = np.random.default_rng(0)
    rnd = evaluate(lambda o: rng.uniform(-1, 1, (o.shape[0], ACT_DIM)), 100, seed=11)
    ppo = evaluate(fn, 100, seed=11)
    assert ppo["success"] > 0.8 and ppo["success"] > rnd["success"] + 0.6
    assert (ckpt.MODELS_DIR / "ppo_pick_curve.csv").exists()
