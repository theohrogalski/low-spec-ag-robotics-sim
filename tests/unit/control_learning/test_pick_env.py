"""PickEnv: API, determinism, physics oracles (pendulum period, detach criterion vs
world model, optimal pull angle), expert/random baselines, knock-off trade-off."""
import types

import numpy as np
import pytest

from agsim.control.learning.expert import ScriptedExpert, collect_demos
from agsim.control.learning.pick_env import (ACT_DIM, OBS_DIM, PickEnv, evaluate, make_obs,
                                             required_force)


def test_api_shapes_and_autoreset():
    env = PickEnv(8, seed=0)
    o = env.reset(0)
    assert o.shape == (8, OBS_DIM) and o.dtype == np.float32
    for _ in range(100):
        o, r, d, info = env.step(np.random.uniform(-1, 1, (8, ACT_DIM)))
        assert o.shape == (8, OBS_DIM) and r.shape == (8,) and d.shape == (8,)
        assert np.all(np.isfinite(o)) and np.all(np.isfinite(r))
        if d.any():
            assert info["final_obs"].shape == (8, OBS_DIM)
    assert (env.t <= env.T).all()


def test_determinism_under_seed():
    def run(seed):
        env = PickEnv(4, seed=seed)
        o = env.reset(seed)
        rng = np.random.default_rng(1)
        out = []
        for _ in range(30):
            o, r, d, _ = env.step(rng.uniform(-1, 1, (4, ACT_DIM)))
            out.append(r.copy())
        return np.array(out)
    assert np.array_equal(run(3), run(3))
    assert not np.array_equal(run(3), run(4))


def test_detach_criterion_matches_world_model():
    try:
        from agsim.world.orchard.env import detach_threshold_force
    except ImportError:
        pytest.skip("world model not available")
    a = np.linspace(0, np.pi * 0.999, 200)
    for F, b in ((20.0, 0.5), (8.0, 0.7), (35.0, 0.4)):
        np.testing.assert_allclose(required_force(F, b, np.cos(a)), detach_threshold_force(a, F, b), rtol=1e-9)


def test_detach_criterion_properties():
    F, b = 20.0, 0.5
    assert required_force(F, b, 1.0) == pytest.approx(F)               # axial pull
    assert required_force(F, b, 0.0) == pytest.approx(b * F)           # pure bending
    assert np.isinf(required_force(F, b, -1.0))                       # pushing into the branch
    th = np.linspace(0, np.pi / 2, 10001)
    k = np.argmin(required_force(F, b, np.cos(th)))
    assert th[k] == pytest.approx(np.arctan(1 / b), abs=1e-3)          # analytic optimum


def test_pendulum_period_matches_small_angle_theory():
    env = PickEnv(1, cfg=dict(wind_std=0.0, zeta=0.0, n_substeps=40, p_branch=0.0), seed=0)
    env.reset(0)
    env.ee[:] = [-2.0, 0, 0]                 # far away: no contact / leaves
    env.leaf_r[:] = 0
    env.phi[:] = [0.05, 0.0]
    env.dphi[:] = 0
    L = env.L[0]
    xs = []
    for _ in range(40):                      # 4 s; do not terminate (far check uses dist>0.8 -> reset!)
        h = 0.1 / 40
        w2 = 9.81 / L
        for _ in range(40):
            env.dphi += h * (-w2 * env.phi)
            env.phi += h * env.dphi
        xs.append(env.phi[0, 0])
    xs = np.array(xs)
    s = np.sign(xs)
    idx = np.nonzero(s[1:] != s[:-1])[0]
    t_cross = (idx + xs[idx] / (xs[idx] - xs[idx + 1])) * 0.1
    period = 2 * np.mean(np.diff(t_cross))
    assert period == pytest.approx(2 * np.pi * np.sqrt(L / 9.81), rel=0.02)


def test_env_pendulum_step_matches_theory():
    """Same oracle through env.step (zero actions, ee parked far but < 0.8 m)."""
    env = PickEnv(1, cfg=dict(wind_std=0.0, zeta=0.0, n_substeps=40, p_branch=0.0, horizon=1000), seed=1)
    env.reset(1)
    env.leaf_r[:] = 0
    env.nb_alive[:] = False
    env.ee[:] = env.fruit_pos() + np.array([-0.5, 0, 0])
    env.phi[:] = [0.04, 0.0]
    env.dphi[:] = 0
    xs = []
    for _ in range(40):
        env.step(np.zeros((1, ACT_DIM)))
        xs.append(env.phi[0, 0])
    xs = np.array(xs)
    s = np.sign(xs)
    idx = np.nonzero(s[1:] != s[:-1])[0]
    t_cross = (idx + xs[idx] / (xs[idx] - xs[idx + 1])) * 0.1
    assert 2 * np.mean(np.diff(t_cross)) == pytest.approx(2 * np.pi * np.sqrt(env.L[0] / 9.81), rel=0.03)


def test_expert_beats_random():
    rng = np.random.default_rng(0)
    rnd = evaluate(lambda o: rng.uniform(-1, 1, (o.shape[0], ACT_DIM)), 150, seed=5)
    exp = evaluate(ScriptedExpert(), 150, seed=5)
    assert rnd["success"] < 0.1
    # knocked = neighbours knocked off per episode (snap-back model; the expert's minimal-force
    # ramp still knocks ~0.15-0.25 in dense clusters, constant 28 N knocks much more - see below)
    assert exp["success"] > 0.9 and exp["knocked"] < 0.35


def test_excess_force_knocks_neighbours():
    """Snap-back model: constant high pull (28 N, below the 30 N slip limit) knocks off
    more cluster neighbours than the expert's minimal-force ramp."""
    class Constant(ScriptedExpert):
        def __call__(self, obs):
            a = super().__call__(obs)
            g = obs[:, 18] > 0.5
            a[g, 4] = 2 * 28.0 / 50.0 - 1
            return a
    cfg = dict(p_neighbours=(0.0, 0.0, 0.0, 1.0), p_branch=0.0)
    ramp = evaluate(ScriptedExpert(), 200, seed=2, cfg=cfg)
    hard = evaluate(Constant(), 200, seed=2, cfg=cfg)
    assert hard["knocked"] > ramp["knocked"] + 0.2


def test_fruit_population_from_world_fieldlike():
    n = 50
    ff = types.SimpleNamespace(stem_len=np.full(n, 0.03), radius=np.full(n, 0.04), ripeness=np.full(n, 0.9),
                               detach_force=np.full(n, 11.0), bend_factor=np.full(n, 0.5))
    env = PickEnv(6, seed=0)
    env.set_fruit_population(ff)
    env.reset(0)
    assert np.allclose(env.f_ax, 11.0) and np.allclose(env.L, 0.07) and np.allclose(env.bend, 0.5)


def test_make_obs_layout_and_demo_format():
    o = make_obs(np.ones(3), np.zeros(3), [0, 0, -1], np.zeros(3), 0.0, 0.0, np.zeros(3), 0, 1.0, 25.0,
                 0.8, 0.1, 0.5, 0.0)
    assert o.shape == (1, OBS_DIM) and o[0, 18] == 1.0 and o[0, 19] == pytest.approx(0.5)
    d = collect_demos(5, n_envs=4, seed=0)
    assert set(d) == {"obs_state", "action", "episode_id", "t"}
    assert d["obs_state"].shape[1] == OBS_DIM and d["action"].shape[1] == ACT_DIM
    assert len(np.unique(d["episode_id"])) == 5
