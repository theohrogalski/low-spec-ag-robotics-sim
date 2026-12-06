"""Black-box coordination oracles (independent auditor).

Allocators (agsim/coordination/allocators.py module docstring + runtime.md §3):
* ``hungarian``: lexicographic optimum (max #feasible pairs, then min cost),
  slots expand rows -> must equal the auditor's brute-force enumeration.
* ``greedy``: "repeatedly take the globally cheapest remaining feasible pair"
  -> must equal the auditor's own greedy reference; cost >= optimum; maximal.
* ``auction``: conflict-free and feasible; with ideal comm "converged, 0
  conflicts and full assignment"; cost >= optimum.
* inf / NaN cost = infeasible (never assigned); each task at most once.

Belief (agsim/coordination/belief.py docstring + runtime.md §2):
* static-target KF with q_pos = 0 and identical R is the running mean ->
  per-axis error std sigma/sqrt(n), trace(P) = 3 sigma^2 / n;
* one-to-one association per frame keeps two neighbouring fruit as 2 tracks;
* CANDIDATE -> CONFIRMED when n_obs >= min_obs.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy import stats

from agsim.coordination.base import BeliefStatus
from agsim.coordination.belief import BeliefManager
from agsim.core.registry import build
from agsim.core.types import Task
from agsim.sensors.msgs import Detection, DetectionsMsg, Header

pytestmark = pytest.mark.verification


# ------------------------------------------------------------------ allocators
def make_instance(rng, R, T, p_inf=0.0, slots=None, nan=False):
    C = rng.uniform(1.0, 100.0, (R, T))
    if p_inf:
        mask = rng.random((R, T)) < p_inf
        C[mask] = np.nan if nan else np.inf
    robots = [{"id": f"r{i}", "pos": np.array([i * 2.0, 0.0, 0.0]),
               **({"slots": int(slots[i])} if slots is not None else {})} for i in range(R)]
    tasks = [Task(id=100 + j, kind="harvest_fruit") for j in range(T)]
    ridx = {r["id"]: i for i, r in enumerate(robots)}
    tidx = {t.id: j for j, t in enumerate(tasks)}

    def cost_fn(r, t):
        return float(C[ridx[r["id"]], tidx[t.id]])

    return robots, tasks, cost_fn, C, ridx, tidx


def brute_force(C, slots):
    """Enumerate every task -> robot-or-none map; lexicographic (max pairs, min cost)."""
    R, T = C.shape
    best = (-1, np.inf)
    for assign in itertools.product(range(-1, R), repeat=T):
        cnt = np.zeros(R, int)
        cost, ok, pairs = 0.0, True, 0
        for j, i in enumerate(assign):
            if i < 0:
                continue
            c = C[i, j]
            if not np.isfinite(c):
                ok = False
                break
            cnt[i] += 1
            if cnt[i] > slots[i]:
                ok = False
                break
            cost += c
            pairs += 1
        if not ok:
            continue
        if pairs > best[0] or (pairs == best[0] and cost < best[1] - 1e-12):
            best = (pairs, cost)
    return best


def summarize(out, robots, C, ridx, tidx, slots):
    seen = set()
    pairs, cost = 0, 0.0
    assert set(out) == {r["id"] for r in robots}, "every robot must be in the result"
    for rid, tl in out.items():
        assert len(tl) <= slots[ridx[rid]], "slots exceeded"
        for t in tl:
            assert t.id not in seen, "task assigned twice"
            seen.add(t.id)
            c = C[ridx[rid], tidx[t.id]]
            assert np.isfinite(c), "infeasible pair assigned"
            pairs += 1
            cost += c
    return pairs, cost


def greedy_reference(C, slots):
    R, T = C.shape
    cand = sorted((C[i, j], i, j) for i in range(R) for j in range(T) if np.isfinite(C[i, j]))
    cnt = np.zeros(R, int)
    used = set()
    pairs, cost, chosen = 0, 0.0, set()
    for c, i, j in cand:
        if cnt[i] < slots[i] and j not in used:
            cnt[i] += 1
            used.add(j)
            pairs += 1
            cost += c
            chosen.add((i, j))
    return pairs, cost, chosen


INSTANCES = [(R, T, p) for R in (1, 2, 3, 4) for T in (1, 3, 5) for p in (0.0, 0.3)]


@pytest.mark.parametrize("R,T,p_inf", INSTANCES)
def test_hungarian_equals_bruteforce(R, T, p_inf):
    rng = np.random.default_rng(1000 + 31 * R + 7 * T + int(p_inf * 10))
    alloc = build("allocator", {"type": "hungarian"})
    for rep in range(4):
        robots, tasks, cf, C, ridx, tidx = make_instance(rng, R, T, p_inf, nan=(rep % 2 == 1))
        slots = [1] * R
        got = summarize(alloc.assign(robots, tasks, cf), robots, C, ridx, tidx, slots)
        exp = brute_force(C, slots)
        assert got[0] == exp[0]
        assert got[1] == pytest.approx(exp[1], abs=1e-9)


@pytest.mark.parametrize("seed", range(8))
def test_hungarian_with_slots_equals_bruteforce(seed):
    rng = np.random.default_rng(seed)
    R, T = int(rng.integers(1, 4)), int(rng.integers(2, 6))
    slots = rng.integers(0, 3, R)
    robots, tasks, cf, C, ridx, tidx = make_instance(rng, R, T, 0.2, slots=slots)
    alloc = build("allocator", {"type": "hungarian"})
    got = summarize(alloc.assign(robots, tasks, cf), robots, C, ridx, tidx, slots)
    exp = brute_force(C, slots)
    assert got[0] == exp[0]
    assert got[1] == pytest.approx(exp[1], abs=1e-9)


@pytest.mark.parametrize("R,T,p_inf", INSTANCES)
def test_greedy_matches_reference_and_bounds(R, T, p_inf):
    rng = np.random.default_rng(2000 + 31 * R + 7 * T + int(p_inf * 10))
    alloc = build("allocator", {"type": "greedy"})
    for rep in range(4):
        robots, tasks, cf, C, ridx, tidx = make_instance(rng, R, T, p_inf)
        slots = [1] * R
        out = alloc.assign(robots, tasks, cf)
        got = summarize(out, robots, C, ridx, tidx, slots)
        ref = greedy_reference(C, slots)
        assert got[0] == ref[0]
        assert got[1] == pytest.approx(ref[1], abs=1e-9)
        exp = brute_force(C, slots)
        if p_inf == 0.0:
            assert got[0] == min(R, T)
            assert got[1] >= exp[1] - 1e-9


@pytest.mark.parametrize("R,T,p_inf", INSTANCES)
def test_auction_feasible_conflict_free_and_not_better_than_optimum(R, T, p_inf):
    rng = np.random.default_rng(3000 + 31 * R + 7 * T + int(p_inf * 10))
    alloc = build("allocator", {"type": "auction"})
    for rep in range(3):
        robots, tasks, cf, C, ridx, tidx = make_instance(rng, R, T, p_inf)
        slots = [1] * R
        got = summarize(alloc.assign(robots, tasks, cf), robots, C, ridx, tidx, slots)
        exp = brute_force(C, slots)
        if p_inf == 0.0:
            assert got[0] == min(R, T), "ideal comm: full assignment"
            assert got[1] >= exp[1] - 1e-9
        assert got[0] <= exp[0]
        st = getattr(alloc, "last_stats", {}) or {}
        if "conflicts" in st:
            assert st["conflicts"] == 0


def test_all_infeasible_assigns_nothing():
    rng = np.random.default_rng(0)
    for name in ("greedy", "hungarian", "auction"):
        robots, tasks, cf, C, ridx, tidx = make_instance(rng, 3, 4, 1.0)
        out = build("allocator", {"type": name}).assign(robots, tasks, cf)
        assert all(len(v) == 0 for v in out.values()), name


def test_empty_inputs():
    for name in ("greedy", "hungarian", "auction"):
        a = build("allocator", {"type": name})
        assert a.assign([], [], lambda r, t: 1.0) in ({}, dict())
        out = a.assign([{"id": "a", "pos": np.zeros(3)}], [], lambda r, t: 1.0)
        assert out == {"a": []}


# ------------------------------------------------------------------ belief
def _msg(t, positions, ids, sigma, cam):
    dets = [Detection(fruit_id=int(i), bbox=(0, 0, 10, 10), score=0.9, position=np.array(p, float),
                      position_cov=np.eye(3) * sigma ** 2, visibility=1.0, ripeness_est=0.8)
            for p, i in zip(positions, ids)]
    return DetectionsMsg(header=Header(t, "map"), detections=dets, camera_pose=np.array(cam, float))


def _fruit_grid(K, spacing):
    n = int(np.ceil(np.sqrt(K)))
    g = np.array([(2.0, spacing * (k % n), 1.0 + spacing * (k // n)) for k in range(K)])
    return g


def test_belief_K_fruit_K_tracks_rmse_matches_sigma_over_sqrt_n():
    K, n, sigma = 60, 10, 0.01
    truth = _fruit_grid(K, 0.25)
    cam = [0.5, truth[:, 1].mean(), truth[:, 2].mean(), 0, 0, 0]  # looking +x at the fruit
    bm = BeliefManager({"min_obs": 2})
    rng = np.random.default_rng(7)
    for k in range(n):
        z = truth + rng.normal(0, sigma, truth.shape)
        bm.ingest(_msg(0.2 * k, z, np.arange(K), sigma, cam), robot_id="r0", t=0.2 * k)
    bm.maintain(0.2 * n)
    conf = bm.confirmed_mask()
    assert conf.sum() == K, conf.sum()
    gt = np.asarray(bm.gt_id)[conf]
    assert sorted(gt.tolist()) == list(range(K)), "one confirmed track per fruit, correct gt majority"
    est = np.asarray(bm.est_pos)[conf]
    err = est - truth[gt]
    # sum |e|^2 / (sigma^2/n) ~ chi2(3K)
    stat = float((err ** 2).sum() / (sigma ** 2 / n))
    lo, hi = stats.chi2.ppf([0.0005, 0.9995], 3 * K)
    assert lo < stat < hi, (stat, lo, hi)
    # reported covariance: trace(P) = 3 sigma^2 / n (running mean)
    tr = np.trace(np.asarray(bm.cov)[conf], axis1=1, axis2=2)
    assert np.allclose(tr, 3 * sigma ** 2 / n, rtol=1e-6)
    m = bm.detection_metrics(K)
    assert m["precision"] == pytest.approx(1.0) and m["recall"] == pytest.approx(1.0)


def test_belief_running_mean_exact():
    """q_pos = 0, identical R: the estimate is exactly the sample mean."""
    bm = BeliefManager({"min_obs": 2})
    rng = np.random.default_rng(3)
    p0 = np.array([2.0, 0.0, 1.5])
    zs = p0 + rng.normal(0, 0.01, (7, 3))
    for k, z in enumerate(zs):
        bm.ingest(_msg(k * 0.2, [z], [5], 0.01, [0.5, 0, 1.5, 0, 0, 0]), robot_id="r0", t=k * 0.2)
    assert bm.m == 1
    assert np.allclose(np.asarray(bm.est_pos)[0], zs.mean(0), atol=1e-12)
    assert int(np.asarray(bm.n_obs)[0]) == 7


def test_belief_neighbours_in_same_frame_stay_separate():
    a, b = np.array([2.0, 0.0, 1.5]), np.array([2.0, 0.06, 1.5])   # 6 cm apart (< gate_dist 8 cm)
    for assoc in ("hungarian", "nn"):
        bm = BeliefManager({"min_obs": 2, "association": assoc})
        rng = np.random.default_rng(1)
        for k in range(6):
            z = np.array([a, b]) + rng.normal(0, 0.005, (2, 3))
            bm.ingest(_msg(k * 0.2, z, [0, 1], 0.005, [0.5, 0, 1.5, 0, 0, 0]), robot_id="r0", t=k * 0.2)
        assert bm.confirmed_mask().sum() == 2, assoc
        assert sorted(np.asarray(bm.gt_id)[bm.confirmed_mask()].tolist()) == [0, 1]


def test_belief_candidate_until_min_obs():
    bm = BeliefManager({"min_obs": 3})
    p = [np.array([2.0, 0.0, 1.5])]
    st = []
    for k in range(4):
        bm.ingest(_msg(k * 0.2, p, [0], 0.01, [0.5, 0, 1.5, 0, 0, 0]), robot_id="r0", t=k * 0.2)
        st.append(int(np.asarray(bm.status)[0]))
    assert st[:2] == [BeliefStatus.CANDIDATE] * 2
    assert st[2] == BeliefStatus.CONFIRMED


def test_belief_events_lifecycle():
    bm = BeliefManager({"min_obs": 2})
    pts = [np.array([2.0, 0.0, 1.5]), np.array([2.0, 0.5, 1.5])]
    for k in range(3):
        bm.ingest(_msg(k * 0.2, pts, [0, 1], 0.01, [0.5, 0, 1.5, 0, 0, 0]), robot_id="r0", t=k * 0.2)
    bm.apply_event({"kind": "fruit_picked", "data": {"belief_id": 0}})
    bm.apply_event({"kind": "pick_failed", "data": {"belief_id": 1}})
    s = np.asarray(bm.status)
    assert s[0] == BeliefStatus.PICKED
    assert s[1] == BeliefStatus.FAILED
    assert int(np.asarray(bm.attempts)[1]) == 1
    # PICKED tracks never associate: a new detection at the same place starts a new track
    m_before = bm.m
    bm.ingest(_msg(1.0, [pts[0]], [0], 0.01, [0.5, 0, 1.5, 0, 0, 0]), robot_id="r0", t=1.0)
    assert bm.m == m_before + 1
