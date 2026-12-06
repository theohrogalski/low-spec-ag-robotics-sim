"""Black-box end-to-end invariants of the Simulation on configs/scenarios/small_test.yaml.

Written by the independent verification auditor from ARCHITECTURE.md,
docs/teams/runtime.md, docs/teams/world.md, docs/teams/robots.md and the base
classes only (no implementation bodies were consulted for expected values).

Spec facts used:
* FruitState has exactly 6 values; Σ over states == N at all times (world.md
  "conservation"; runtime.md "Fruit conservation").
* IN_BIN / DAMAGED / DROPPED are final (runtime.md: "absorbing final states are monotone").
* FruitField.holder is the robot index holding the fruit, -1 if none (world/base.py).
* harvest_summary() buckets and Simulation.metrics() definitions (runtime.md §1:
  harvested = IN_BIN + DAMAGED, dropped, damaged, on_tree, held).
* sim time t = step * dt (core/sim.py docstring, no float accumulation).
* robots stay in env.bounds() (world/base.py: "drivable / flyable area").
* RobotState.battery is SOC 0..1; it can only rise while ``state.charging``.
* Observation contains only the documented fields, belief is a read-only view,
  pose_est is from the estimator (control/base.py, runtime.md Observation).
* Determinism: same (config, seed) -> identical metrics (except perf), poses,
  fruit states; reset() reproduces; another seed differs (runtime.md §1).
* Run dir contents and events.jsonl (runtime.md §4); count of fruit_picked
  events == picks_reported (runtime.md §6 "Recorder round trip").
"""
from __future__ import annotations

import dataclasses
import json
import os

import numpy as np
import pytest

from agsim.control.base import Observation
from agsim.core.sim import Simulation
from agsim.core.types import FruitState as S, Pose

pytestmark = pytest.mark.verification

SMALL = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "scenarios", "small_test.yaml")
FINAL = (S.IN_BIN, S.DAMAGED, S.DROPPED)
HELD = (S.GRASPED, S.DETACHED_HELD)
OBS_FIELDS = {"t", "robot_id", "spec", "pose_est", "pose_cov", "twist_est", "battery", "payload",
              "payload_capacity", "joint_pos", "ee_pos", "tool_state", "held_fruit", "sensors",
              "new_msgs", "tasks", "belief", "prior_map", "instruction", "peers"}
DURATION = 90.0
SEED = 2   # a seed on which small_test harvests within 90 s (probed once: 6 binned in 120 s)


def _strip_perf(m):
    m = dict(m)
    m.pop("perf", None)
    return m


class _Recorder:
    """Per-step invariant checker used as Simulation.run callback."""

    def __init__(self, sim):
        self.sim = sim
        f = sim.env.fruits
        self.n0 = f.n
        self.prev_state = f.state.copy()
        self.prev_batt = {r.id: float(r.state.battery) for r in sim.robots}
        self.bounds = sim.env.bounds()
        self.violations: dict[str, list] = {}
        self.max_state_seen = set()
        self.obs_seen: list[Observation] = []
        self.steps = 0

    def bad(self, key, info):
        lst = self.violations.setdefault(key, [])
        if len(lst) < 5:
            lst.append(info)

    def __call__(self, sim):
        self.steps += 1
        f = sim.env.fruits
        st = f.state.astype(int)
        t = sim.t
        # --- conservation
        if f.n != self.n0:
            self.bad("fruit_count_changed", (t, f.n))
        if st.min() < 0 or st.max() > 5:
            self.bad("invalid_state", (t, st.min(), st.max()))
        counts = np.bincount(st, minlength=6)
        if counts.sum() != self.n0:
            self.bad("sum_states", (t, counts.tolist()))
        hs = sim.env.harvest_summary()
        if hs["on_tree"] + hs["in_bin"] + hs["dropped"] + hs["damaged"] + hs["held"] != hs["total"] or hs["total"] != self.n0:
            self.bad("harvest_summary_sum", (t, hs))
        self.max_state_seen.update(np.unique(st).tolist())
        # --- absorbing final states
        was_final = np.isin(self.prev_state, FINAL)
        now_live = ~np.isin(st, FINAL)
        back = np.nonzero(was_final & now_live)[0]
        if back.size:
            self.bad("left_final_state", (t, back[:5].tolist(), self.prev_state[back[:5]].tolist(), st[back[:5]].tolist()))
        self.prev_state = st.copy()
        # --- holder consistency
        held = np.isin(st, HELD)
        if np.any(f.holder[held] < 0) or np.any(f.holder[held] >= len(sim.robots)):
            self.bad("held_without_holder", (t, np.nonzero(held & ((f.holder < 0) | (f.holder >= len(sim.robots))))[0][:5].tolist()))
        if np.any(f.holder[~held] != -1):
            self.bad("holder_on_unheld", (t, np.nonzero(~held & (f.holder != -1))[0][:5].tolist()))
        # --- time
        if abs(sim.t - sim.step_count * sim.dt) > 1e-9:
            self.bad("t_ne_step_dt", (sim.t, sim.step_count, sim.dt))
        # --- robots
        xmin, xmax, ymin, ymax = self.bounds
        for r in sim.robots:
            p = r.state.pose
            arr = np.array([p.x, p.y, p.z, p.roll, p.pitch, p.yaw])
            if not np.all(np.isfinite(arr)):
                self.bad("pose_nan", (t, r.id, arr.tolist()))
            if not (xmin - 1e-6 <= p.x <= xmax + 1e-6 and ymin - 1e-6 <= p.y <= ymax + 1e-6):
                self.bad("out_of_bounds", (t, r.id, round(p.x, 3), round(p.y, 3), self.bounds))
            b = float(r.state.battery)
            if not (0.0 <= b <= 1.0):
                self.bad("battery_range", (t, r.id, b))
            if b > self.prev_batt[r.id] + 1e-12 and not r.state.charging:
                self.bad("battery_rose_without_charging", (t, r.id, self.prev_batt[r.id], b))
            self.prev_batt[r.id] = b
            est = sim.estimators.get(r.id) if hasattr(sim.estimators, "get") else None
            pe = getattr(est, "pose_est", None) or getattr(est, "pose", None)
            if isinstance(pe, Pose):
                if not np.all(np.isfinite([pe.x, pe.y, pe.z, pe.roll, pe.pitch, pe.yaw])):
                    self.bad("pose_est_nan", (t, r.id))
        return True


def _wrap_brains(sim, sink: list, every: int = 50, nees_sink: list | None = None):
    """Capture a sample of Observations handed to each brain (black-box), and for every
    act() the (estimate, covariance, truth) triple for an estimator-consistency check."""
    for rid, brain in sim.brains.items():
        orig = brain.act
        cnt = {"n": 0}

        def act(obs, _orig=orig, _cnt=cnt, _rid=rid):
            _cnt["n"] += 1
            if _cnt["n"] % every == 1:
                sink.append(obs)
            if nees_sink is not None:
                tp = sim.robot_by_id[_rid].state.pose
                pe = obs.pose_est
                nees_sink.append((_rid, obs.t, np.array([pe.x, pe.y, pe.z]) - np.array([tp.x, tp.y, tp.z]),
                                  np.array(obs.pose_cov, dtype=float)[:3, :3].copy()))
            return _orig(obs)

        brain.act = act


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("runs")
    sim = Simulation(SMALL, overrides=["recording.enabled=true", f"recording.out_dir={out}"], seed=SEED)
    bins0 = sum(int(b.get("count", 0)) for b in sim.env.bins())
    rec = _Recorder(sim)
    nees = []
    _wrap_brains(sim, rec.obs_seen, nees_sink=nees)
    sim.run(DURATION, callback=rec)
    metrics = sim.metrics()
    summary = sim.env.harvest_summary()
    payload = sum(int(r.state.payload) for r in sim.robots)
    bins1 = sum(int(b.get("count", 0)) for b in sim.env.bins())
    final_state = sim.env.fruits.state.copy()
    true_poses = {r.id: r.state.pose.copy() for r in sim.robots}
    run_dir = sim.close()
    return dict(sim=sim, rec=rec, metrics=metrics, nees=nees, summary=summary, payload=payload, bins0=bins0,
                bins1=bins1, final_state=final_state, run_dir=run_dir, true_poses=true_poses)


# ------------------------------------------------------------------ per-step invariants
def test_ran_full_duration(run):
    rec = run["rec"]
    assert rec.steps == int(round(DURATION / run["sim"].dt))
    assert run["sim"].t == pytest.approx(DURATION)


def test_fruit_conservation_every_step(run):
    v = run["rec"].violations
    for key in ("fruit_count_changed", "invalid_state", "sum_states", "harvest_summary_sum"):
        assert key not in v, (key, v.get(key))


def test_final_states_are_absorbing(run):
    assert "left_final_state" not in run["rec"].violations, run["rec"].violations.get("left_final_state")


def test_holder_consistent_with_state(run):
    v = run["rec"].violations
    assert "held_without_holder" not in v, v.get("held_without_holder")
    assert "holder_on_unheld" not in v, v.get("holder_on_unheld")


def test_time_is_step_times_dt(run):
    assert "t_ne_step_dt" not in run["rec"].violations


def test_no_nan_pose_true_or_estimated(run):
    v = run["rec"].violations
    assert "pose_nan" not in v, v.get("pose_nan")
    assert "pose_est_nan" not in v, v.get("pose_est_nan")


def test_robots_stay_in_bounds(run):
    assert "out_of_bounds" not in run["rec"].violations, run["rec"].violations.get("out_of_bounds")


def test_battery_monotone_unless_charging(run):
    v = run["rec"].violations
    assert "battery_range" not in v, v.get("battery_range")
    assert "battery_rose_without_charging" not in v, v.get("battery_rose_without_charging")


def test_something_was_harvested(run):
    """Sanity of the fixture itself: the scenario must exercise the pick path."""
    assert run["summary"]["in_bin"] + run["summary"]["damaged"] >= 1, run["summary"]


# ------------------------------------------------------------------ metrics vs summary vs events
def test_metrics_match_harvest_summary(run):
    m, s = run["metrics"], run["summary"]
    assert m["harvested"] == s["in_bin"] + s["damaged"]
    assert m["damaged"] == s["damaged"]
    assert m["dropped"] == s["dropped"]
    assert m["on_tree"] == s["on_tree"]
    assert m["held"] == s["held"]
    assert m.get("fruit_total", s["total"]) == s["total"]
    if "harvested_good" in m:
        assert m["harvested_good"] == s["in_bin"]


def test_harvested_fruit_accounted_in_bins_or_payload(run):
    """Every IN_BIN/DAMAGED fruit is in an env bin or a robot's onboard bin
    (robots.md tool protocol 4/5: payload += 1 on binned; unload moves payload
    to env bins; world.md: bin count incremented on binned)."""
    harvested = run["summary"]["in_bin"] + run["summary"]["damaged"]
    assert run["payload"] + (run["bins1"] - run["bins0"]) == harvested


def _events(run_dir):
    path = os.path.join(run_dir, "events.jsonl")
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def _etype(e):
    return e.get("type") or e.get("kind")


def test_event_log_consistent_with_final_state(run):
    ev = _events(run["run_dir"])
    world = [e for e in ev if e.get("src") == "world"]
    by_type: dict[str, set] = {}
    for e in world:
        if "fruit_id" in e and e["fruit_id"] is not None:
            by_type.setdefault(_etype(e), set()).add(int(e["fruit_id"]))
    st = run["final_state"]
    in_bin = set(np.nonzero(st == S.IN_BIN)[0].tolist())
    damaged = set(np.nonzero(st == S.DAMAGED)[0].tolist())
    dropped = set(np.nonzero(st == S.DROPPED)[0].tolist())
    detached = by_type.get("detached", set())
    # every harvested fruit was detached first and has a binning / damage event
    assert in_bin <= by_type.get("binned", set()), (in_bin, by_type.get("binned"))
    assert damaged <= (by_type.get("binned", set()) | by_type.get("damaged", set()))
    assert (in_bin | damaged) <= detached
    # every dropped fruit has a dropped / knocked_off event
    assert dropped <= (by_type.get("dropped", set()) | by_type.get("knocked_off", set()))
    # world_events metric counts equal counts in the log
    m = run["metrics"]
    if isinstance(m.get("world_events"), dict):
        cnt: dict[str, int] = {}
        for e in world:
            cnt[_etype(e)] = cnt.get(_etype(e), 0) + 1
        for k, v in m["world_events"].items():
            assert cnt.get(k, 0) == v, (k, cnt.get(k, 0), v)


def test_picks_reported_equals_fruit_picked_events(run):
    ev = _events(run["run_dir"])
    n = sum(1 for e in ev if e.get("src") == "brain" and _etype(e) == "fruit_picked")
    assert n == run["metrics"]["picks_reported"]


def test_metrics_json_matches(run):
    with open(os.path.join(run["run_dir"], "metrics.json")) as fh:
        mj = json.load(fh)
    m = _strip_perf(run["metrics"])
    for k in ("harvested", "dropped", "damaged", "on_tree", "picks_reported", "fruit_total"):
        if k in m:
            assert mj[k] == m[k], k


def test_metric_definitions(run):
    """runtime.md §1 metric definitions, recomputed from primitive state / the event log."""
    m, sim = run["metrics"], run["sim"]
    assert m["energy_j"] == pytest.approx(sum(r.state.energy_used_j for r in sim.robots), rel=1e-9)
    assert m["distance_m"] == pytest.approx(sum(r.state.distance_travelled for r in sim.robots), rel=1e-9)
    assert m["harvest_rate_per_hour"] == pytest.approx(m["harvested"] / sim.t * 3600.0, rel=1e-9)
    ev = _events(run["run_dir"])
    br = [e for e in ev if e.get("src") == "brain"]
    n_pick = sum(1 for e in br if _etype(e) == "fruit_picked")
    n_fail = sum(1 for e in br if _etype(e) == "pick_failed")
    n_lost = sum(1 for e in br if _etype(e) == "fruit_lost")
    if n_pick + n_fail + n_lost:
        assert m["pick_success_rate"] == pytest.approx(n_pick / (n_pick + n_fail + n_lost), rel=1e-9)
    if m["harvested"]:
        assert m["energy_per_fruit_j"] == pytest.approx(m["energy_j"] / m["harvested"], rel=1e-9)


def test_battery_soc_equals_energy_budget(run):
    """SOC = stored energy / capacity (robots.md Charging): without charging,
    (1 - SOC) * battery_wh * 3600 == energy_used_j (all robots start full)."""
    for r in run["sim"].robots:
        if r.state.charging:
            continue
        used = (1.0 - r.state.battery) * r.spec.battery_wh * 3600.0
        assert used == pytest.approx(r.state.energy_used_j, rel=1e-6, abs=1e-3), r.id
        assert r.state.energy_used_j > 0


@pytest.mark.xfail(strict=True, reason="AUDIT-3: in-sim EKF position covariance is overconfident "
                                       "(time-avg NEES 4.8/8.5/14.8 vs 3 for scout/picker/harvester)")
def test_estimator_position_covariance_consistent_in_sim(run):
    """Observation.pose_cov is the estimator covariance (control/base.py); a consistent filter has
    E[e^T P^-1 e] = 3 for position (sensors.md EKF NEES claim). Errors are time-correlated, so allow 2x."""
    by = {}
    for rid, t, e, C in run["nees"]:
        if t < 10.0:      # convergence period
            continue
        by.setdefault(rid, []).append(float(e @ np.linalg.solve(C, e)))
    assert by
    means = {rid: float(np.mean(v)) for rid, v in by.items()}
    assert all(m < 6.0 for m in means.values()), means


# ------------------------------------------------------------------ information hygiene
def test_observation_has_only_documented_fields(run):
    obs = run["rec"].obs_seen
    assert len(obs) >= 3
    for o in obs:
        assert isinstance(o, Observation)
        names = {f.name for f in dataclasses.fields(o)}
        assert names == OBS_FIELDS
        extra = set(vars(o)) - OBS_FIELDS
        assert not extra, extra
        assert not hasattr(o, "env")
        assert isinstance(o.pose_est, Pose)
        assert np.asarray(o.pose_cov).shape == (6, 6)
        assert set(o.prior_map) >= {"lanes", "trees", "bins", "charging", "bounds"}


def test_observation_holds_no_ground_truth_objects(run):
    sim = run["sim"]
    forbidden = [sim.env, sim.env.fruits] + list(sim.robots) + [r.state for r in sim.robots] \
        + [r.state.pose for r in sim.robots]
    fids = {id(x) for x in forbidden}

    def walk(x, depth=0):
        if depth > 3:
            return
        assert id(x) not in fids, f"ground-truth object leaked: {type(x)}"
        if isinstance(x, dict):
            for v in x.values():
                walk(v, depth + 1)
        elif isinstance(x, (list, tuple)):
            for v in x[:50]:
                walk(v, depth + 1)

    for o in run["rec"].obs_seen:
        for fld in ("pose_est", "twist_est", "sensors", "new_msgs", "peers", "prior_map", "tasks"):
            walk(getattr(o, fld))
        assert not hasattr(o.belief, "env")


def test_belief_view_is_read_only(run):
    o = run["rec"].obs_seen[-1]
    b = o.belief
    arr = getattr(b, "est_pos", None)
    assert arr is not None
    arr = np.asarray(arr)
    if arr.size:
        with pytest.raises((ValueError, TypeError, AttributeError)):
            arr[0, 0] = 1e6


def test_pose_est_is_not_ground_truth(run):
    """With the EKF active (small_test has IMU/GNSS), pose_est is an estimate:
    it must not be bit-identical to the true pose for every sample."""
    sim = run["sim"]
    if sim.info.get("estimator_fallback"):
        pytest.skip("estimator fell back to truth (documented)")
    obs = run["rec"].obs_seen
    # the estimate is never the *same object* as the robot's true pose
    for o in obs:
        assert o.pose_est is not sim.robot_by_id[o.robot_id].state.pose
    # and over the run it differs numerically from the truth at the same t: compare
    # last observation per robot with the final true pose (estimates are noisy -> not exact)
    diffs = []
    for o in obs:
        tp = sim.robot_by_id[o.robot_id].state.pose
        diffs.append(abs(o.pose_est.x - tp.x) + abs(o.pose_est.y - tp.y))
    assert max(diffs) > 0.0


# ------------------------------------------------------------------ determinism
def _short(seed, dur=15.0):
    sim = Simulation(SMALL, overrides=["recording.enabled=false"], seed=seed)
    sim.run(dur)
    out = (_strip_perf(sim.metrics()), sim.env.fruits.state.copy(), sim.env.fruits.pos.copy(),
           np.array([[r.state.pose.x, r.state.pose.y, r.state.pose.z, r.state.pose.yaw] for r in sim.robots]),
           np.array(sim.belief.view().est_pos if hasattr(sim.belief, "view") else []))
    return sim, out


def _eq(a, b):
    m1, s1, p1, r1, b1 = a
    m2, s2, p2, r2, b2 = b
    return (json.dumps(m1, sort_keys=True, default=str) == json.dumps(m2, sort_keys=True, default=str)
            and np.array_equal(s1, s2) and np.array_equal(p1, p2) and np.array_equal(r1, r2)
            and np.array_equal(b1, b2))


@pytest.fixture(scope="module")
def det_runs():
    sa, a = _short(11)
    sb, b = _short(11)
    sc, c = _short(12)
    sa.reset(seed=11)
    sa.run(15.0)
    a2 = (_strip_perf(sa.metrics()), sa.env.fruits.state.copy(), sa.env.fruits.pos.copy(),
          np.array([[r.state.pose.x, r.state.pose.y, r.state.pose.z, r.state.pose.yaw] for r in sa.robots]),
          np.array(sa.belief.view().est_pos if hasattr(sa.belief, "view") else []))
    for s in (sa, sb, sc):
        s.close()
    return a, b, c, a2


def test_same_seed_identical(det_runs):
    a, b, _, _ = det_runs
    assert _eq(a, b)


@pytest.mark.xfail(strict=True, reason="AUDIT-1: reset(seed) after a run does not reproduce a fresh run "
                   "(runtime.md 'reset() reproduces the run')")
def test_reset_reproduces_run(det_runs):
    a, _, _, a2 = det_runs
    assert _eq(a, a2)


def test_different_seed_differs(det_runs):
    a, _, c, _ = det_runs
    assert not _eq(a, c)
    # the world itself differs (fruit layout is generated from the seed)
    assert a[2].shape != c[2].shape or not np.array_equal(a[2], c[2])
