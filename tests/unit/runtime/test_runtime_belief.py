"""FruitBelief manager verification against synthetic detections with known noise."""
import numpy as np
import pytest

from agsim.control.base import BrainEvent
from agsim.coordination.base import BeliefStatus as BS
from agsim.coordination.belief import BeliefManager
from agsim.sensors.msgs import Detection, DetectionsMsg, Header


def _msg(t, positions, gt, sigma, rng, cov_sigma=None, p_det=1.0):
    cs = sigma if cov_sigma is None else cov_sigma
    dets = []
    for p, g in zip(positions, gt):
        if rng.random() <= p_det:
            dets.append(Detection(int(g), (0, 0, 1, 1), 0.9, p + rng.normal(0, sigma, 3),
                                  np.eye(3) * cs ** 2, 1.0, 0.7))
    return DetectionsMsg(Header(t, "cam"), dets, np.zeros(6))


def _grid_fruit(n, spacing=0.3):
    k = int(np.ceil(n ** (1 / 3)))
    g = np.stack(np.meshgrid(*[np.arange(k)] * 3, indexing="ij"), -1).reshape(-1, 3)[:n]
    return g * spacing + np.array([0, 0, 1.0])


def test_rmse_matches_sigma_over_sqrt_n():
    """Static KF with q=0 is the sample mean: per-axis error std sigma/sqrt(n),
    so 3-D RMSE = sigma*sqrt(3/n). Check within a 99% chi-square interval."""
    rng = np.random.default_rng(0)
    sigma, n_obs, N = 0.01, 10, 400
    true = _grid_fruit(N)
    b = BeliefManager({"min_obs": 2, "miss_model": False})
    for k in range(n_obs):
        b.ingest(_msg(k * 0.1, true, range(N), sigma, rng), "r0")
    assert b.m == N and (b.n_obs == n_obs).all()
    err = b.position_errors(true)
    rmse = np.sqrt(np.mean(err ** 2))
    expected = sigma * np.sqrt(3 / n_obs)
    from scipy.stats import chi2
    dof = 3 * N
    lo, hi = expected * np.sqrt(chi2.ppf(0.005, dof) / dof), expected * np.sqrt(chi2.ppf(0.995, dof) / dof)
    assert lo < rmse < hi, (rmse, expected)
    # reported covariance matches: trace(P) ~ 3 sigma^2/n
    assert np.allclose(np.trace(b.cov, axis1=1, axis2=2), 3 * sigma ** 2 / n_obs, rtol=1e-6)


def test_no_duplicates_well_separated_and_pr():
    rng = np.random.default_rng(1)
    true = _grid_fruit(300, spacing=0.25)
    b = BeliefManager({"min_obs": 2, "gate_dist": 0.08, "miss_model": False})
    for k in range(6):
        b.ingest(_msg(k * 0.2, true, range(300), 0.015, rng, p_det=0.7), "r%d" % (k % 3))
    m = b.detection_metrics(300)
    assert m["duplicates"] == 0 and m["false_positive"] == 0
    assert m["precision"] == 1.0 and m["recall"] > 0.97
    assert b.m == 300                        # no spurious extra tracks


@pytest.mark.parametrize("assoc", ["hungarian", "nn"])
def test_cluster_neighbours_in_same_frame_not_merged(assoc):
    """Two fruit 6 cm apart (inside each other's gate) seen in one frame stay two tracks."""
    rng = np.random.default_rng(2)
    true = np.array([[0, 0, 1.5], [0.06, 0, 1.5]])
    b = BeliefManager({"min_obs": 2, "association": assoc, "miss_model": False})
    for k in range(8):
        b.ingest(_msg(k * 0.1, true, [0, 1], 0.005, rng), "r0")
    assert b.m == 2 and sorted(b.gt_id.tolist()) == [0, 1]
    assert (b.status == BS.CONFIRMED).all()


def test_false_positive_rejection_and_precision():
    rng = np.random.default_rng(3)
    true = _grid_fruit(64, spacing=0.4)
    b = BeliefManager({"min_obs": 3, "candidate_timeout": 2.0, "miss_model": False})
    t = 0.0
    for k in range(30):
        t = k * 0.2
        msg = _msg(t, true, range(64), 0.01, rng, p_det=0.8)
        for _ in range(3):                    # clutter: random FPs, never repeated
            msg.detections.append(Detection(-1, (0, 0, 1, 1), 0.4, rng.uniform(-5, 5, 3) + [10, 0, 0],
                                            np.eye(3) * 1e-4, 0.0, 0.5))
        b.ingest(msg, "r0")
        b.maintain(t)
    b.maintain(t + 3.0)
    m = b.detection_metrics(64)
    assert m["precision"] == 1.0 and m["recall"] == 1.0
    assert m["rejected"] >= 85                # ~90 clutter tracks die as candidates
    assert (b.status[b.gt_id < 0] == BS.REJECTED).all()


def test_miss_model_rejects_phantom_in_view():
    b = BeliefManager({"min_obs": 1, "miss_evidence": 0.5, "reject_evidence": -1.0,
                       "view_range": 3.0, "view_fov_deg": 90})
    det = Detection(-1, (0, 0, 1, 1), 0.5, np.array([1.0, 0, 1]), np.eye(3) * 1e-4, 0, 0.5)
    cam = np.array([0, 0, 1.0, 0, 0, 0])      # looking along +x
    b.ingest(DetectionsMsg(Header(0, "c"), [det], cam))
    assert b.status[0] == BS.CONFIRMED
    for k in range(5):
        b.ingest(DetectionsMsg(Header(k + 1, "c"), [], cam))
    b.maintain(6)
    assert b.status[0] == BS.REJECTED
    # behind the camera: no evidence decay
    b2 = BeliefManager({"min_obs": 1})
    b2.ingest(DetectionsMsg(Header(0, "c"), [det], cam))
    for k in range(5):
        b2.ingest(DetectionsMsg(Header(k + 1, "c"), [], np.array([2.0, 0, 1, 0, 0, 0])))
    assert b2.evidence[0] == pytest.approx(1.0)


def test_lifecycle_events_and_readonly_view():
    rng = np.random.default_rng(4)
    true = _grid_fruit(3)
    b = BeliefManager({"min_obs": 2, "miss_model": False})
    for k in range(2):
        b.ingest(_msg(k, true, range(3), 0.01, rng), "r0")
    b.apply_event(BrainEvent(2, "r0", "fruit_picked", 1, {"belief_id": 0}))
    b.apply_event(BrainEvent(2, "r0", "pick_failed", 1, {"belief_id": 1}))
    b.apply_event(BrainEvent(2, "r0", "fruit_lost", 1, {"belief_ids": [2]}))
    assert b.status.tolist() == [BS.PICKED, BS.FAILED, BS.PICKED]
    assert b.attempts[1] == 1 and b.lost[2] and not b.lost[0]
    v = b.view()
    with pytest.raises(ValueError):
        v.status[0] = 0
    with pytest.raises(ValueError):
        v.est_pos[0, 0] = 1.0
    assert v is b.view()                      # cached while unchanged
    b.mark([1], BS.CONFIRMED)
    assert b.view() is not v and b.view().status[1] == BS.CONFIRMED
    # picked tracks never re-associate
    n = b.m
    b.ingest(_msg(5, true[:1], [0], 0.001, rng), "r0")
    assert b.m == n + 1


def test_grows_beyond_initial_capacity():
    rng = np.random.default_rng(5)
    true = _grid_fruit(50, spacing=0.5)
    b = BeliefManager({"initial_capacity": 4, "miss_model": False})
    b.ingest(_msg(0, true, range(50), 0.001, rng))
    b.ingest(_msg(1, true, range(50), 0.001, rng))
    assert b.m == 50 and (b.n_obs == 2).all()


def test_tree_labelling():
    b = BeliefManager({"min_obs": 1})
    b.set_trees([{"id": 7, "pos": (0, 0, 0)}, {"id": 9, "pos": (5, 0, 0)}])
    det = Detection(3, (0, 0, 1, 1), 0.9, np.array([4.6, 0.2, 1.0]), np.eye(3) * 1e-4, 1, 1)
    b.ingest(DetectionsMsg(Header(0, "c"), [det]))
    assert b.tree_id[0] == 9


def _det(p, score, sigma=0.01, gt=0):
    return Detection(gt, (0, 0, 1, 1), score, np.asarray(p, float), np.eye(3) * sigma ** 2, 1.0, 0.7)


def test_confirm_score_keeps_foliage_false_positives_unconfirmed():
    """Regression B18 (2026-12-06): persistent foliage FPs (score ~0.3-0.7) were
    confirmed after 3 sightings -> detection precision 0.2. confirm_score gates on the
    running mean detector score."""
    b = BeliefManager({"min_obs": 3, "miss_model": False, "confirm_score": 0.65})
    for k in range(6):
        b.ingest(DetectionsMsg(Header(0.1 * k, "cam"), [_det((0, 0, 1), 0.5, gt=-1), _det((1, 0, 1), 0.85)],
                               np.zeros(6)), "r0")
    assert b.m == 2
    assert b.status[0] == BS.CANDIDATE and b.status[1] == BS.CONFIRMED


def test_merge_dist_fuses_duplicate_tracks():
    """Regression B18: two tracks 4 cm apart (occlusion depth bias / pose error) are one
    fruit (real centres are >= ~1 diameter apart); fruit 9 cm apart stay separate."""
    b = BeliefManager({"min_obs": 1, "miss_model": False, "gate_dist": 0.02, "gate_chi2": 1.0,
                       "merge_dist": 0.05})
    for k in range(3):
        b.ingest(DetectionsMsg(Header(0.1 * k, "cam"), [_det((0, 0, 1), 0.9, 0.002, 0),
                                                         _det((0.09, 0, 1), 0.9, 0.002, 1)], np.zeros(6)), "r0")
    b.ingest(DetectionsMsg(Header(1.0, "cam"), [_det((0.04, 0, 1), 0.9, 0.002, 0)], np.zeros(6)), "r0")
    b.ingest(DetectionsMsg(Header(1.1, "cam"), [_det((0.035, 0, 1), 0.9, 0.002, 0)], np.zeros(6)), "r0")
    b.maintain(1.2)                                   # merge pass runs with maintenance (1 Hz)
    live = np.isin(b.status, [BS.CANDIDATE, BS.CONFIRMED])
    assert live.sum() == 2 and b.n_merged >= 1


def test_poorly_localised_detections_do_not_seed_tracks():
    """Regression B20: under float RTK a drone's detections share a ~0.3 m pose bias and
    mapped every fruit a second time. With the pose covariance propagated into
    position_cov, max_new_sigma stops them seeding tracks; they still update tracks."""
    b = BeliefManager({"min_obs": 1, "miss_model": False, "max_new_sigma": 0.15})
    b.ingest(DetectionsMsg(Header(0.0, "cam"), [_det((0, 0, 1), 0.9, 0.3)], np.zeros(6)), "r0")
    assert b.m == 0
    b.ingest(DetectionsMsg(Header(0.1, "cam"), [_det((0, 0, 1), 0.9, 0.01)], np.zeros(6)), "r0")
    b.ingest(DetectionsMsg(Header(0.2, "cam"), [_det((0.05, 0, 1), 0.9, 0.3)], np.zeros(6)), "r0")
    assert b.m == 1 and b.n_obs[0] == 2
