import numpy as np
from scipy import stats

from agsim.coordination.comm import CommModel


def test_range_and_latency():
    c = CommModel({"range": 10.0, "latency": 0.2})
    assert c.send(0.0, "a", "b", [0, 0, 0], [5, 0, 0], "hi")
    assert not c.send(0.0, "a", "c", [0, 0, 0], [11, 0, 0], "far")
    assert c.deliver(0.1) == []
    assert c.deliver(0.2) == [("b", "a", "hi")]
    assert c.stats()["dropped"] == 1


def test_unlimited_range():
    c = CommModel({"range": 0})
    assert c.in_range([0, 0, 0], [1e6, 0, 0])


def test_drop_rate_statistics():
    p = 0.3
    c = CommModel({"drop_prob": p}, np.random.default_rng(1))
    n = 5000
    ok = sum(c.send(0.0, "a", "b", [0, 0, 0], [1, 0, 0], i) for i in range(n))
    # two-sided binomial test at 1e-3
    assert stats.binomtest(n - ok, n, p).pvalue > 1e-3


def test_adjacency_components():
    c = CommModel({"range": 5.0})
    P = np.array([[0, 0, 0], [4, 0, 0], [8, 0, 0], [100, 0, 0]], float)
    A = c.adjacency(P)
    assert A[0, 1] and A[1, 2] and not A[0, 2] and not A[2, 3]
    assert (A == A.T).all() and not A.diagonal().any()
    assert c.components(A) == [[0, 1, 2], [3]]


def test_deterministic_under_seed():
    def run(seed):
        c = CommModel({"drop_prob": 0.5}, np.random.default_rng(seed))
        return [c.send(0, "a", "b", [0, 0, 0], [0, 0, 0], i) for i in range(100)]
    assert run(3) == run(3) and run(3) != run(4)
