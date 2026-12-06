import numpy as np
import pytest

from agsim.core.rng import RNGHub
from agsim.world.orchard import OrchardEnv


def make_env(seed=7, **kw):
    cfg = dict(rows=2, trees_per_row=4, architecture="standard", raycaster="numpy",
               wind={"mean_speed": 0.0, "gust_std": 0.0})
    cfg.update(kw)
    return OrchardEnv(cfg, RNGHub(seed))


@pytest.fixture
def env():
    return make_env()


def isolated_fruits(env, n=None):
    """Singleton (non-cluster) fruit with no neighbour within 3 radii."""
    f = env.fruits
    out = []
    for i in np.nonzero(f.cluster_id < 0)[0]:
        near = env.fruits_near(f.pos[i], 3 * f.radius[i] + 0.05)
        if near.size == 1:
            out.append(int(i))
        if n and len(out) >= n:
            break
    return out
