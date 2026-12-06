"""Fleet-shared fruit belief map (multi-robot detection fusion).  OWNER: runtime.

``BeliefManager`` fuses ``DetectionsMsg`` from every robot into a single set of
fruit *tracks* (static targets):

1. **Gating** – a detection z (world position, covariance R) may associate
   with track i (estimate x_i, covariance P_i) iff
   ``|z - x_i| <= gate_dist``  OR  ``d_M^2 = (z-x_i)^T (P_i+R)^-1 (z-x_i) <= gate_chi2``,
   and in any case ``|z - x_i| <= gate_max``. Tracks with status PICKED or
   REJECTED never associate.
2. **Association** – within one message (one camera frame) each detection
   associates to at most one track and each track to at most one detection:
   ``association: hungarian`` (default; scipy ``linear_sum_assignment`` on
   the gated d_M^2 cost matrix) or ``nn`` (greedy global nearest neighbour).
   This one-to-one constraint is what prevents two neighbouring fruits of a
   cluster seen in the same frame from collapsing into one track.
3. **Update** – static-target Kalman filter:
   ``P <- P + q_pos*I``; ``K = P (P+R)^-1``; ``x <- x + K (z-x)``;
   ``P <- (I-K) P``. With q_pos = 0 and identical R this is the running mean,
   so the estimation error std is sigma/sqrt(n) per axis.
4. **Lifecycle** – a new track is CANDIDATE; it becomes CONFIRMED when
   ``n_obs >= min_obs`` and ``evidence > 0``. Evidence is a log-odds-like
   score: ``+hit_evidence`` per associated detection, ``-miss_evidence`` each
   time the track lies inside a reporting camera's view cone
   (``view_fov_deg`` full angle, ``view_range`` m, camera +x axis = viewing
   direction of ``DetectionsMsg.camera_pose``) but was not detected.
   False-positive rejection: CANDIDATEs older than ``candidate_timeout`` s
   since last seen, and CANDIDATE/CONFIRMED tracks with evidence below
   ``reject_evidence``, become REJECTED.
5. **Brain events** (``apply_event``) drive the rest of the lifecycle:
   ``fruit_picked`` -> PICKED; ``fruit_lost`` -> PICKED + ``lost`` flag
   (fruit fell / was knocked off; not to be revisited); ``task_failed`` /
   ``pick_failed`` carrying ``belief_id`` -> FAILED, ``attempts += 1``.
   Event ``data`` may carry ``belief_id`` (int) or ``belief_ids`` (list).
   Coordinators use ``mark(ids, status)`` for ASSIGNED / re-open.

The manager duck-types ``agsim.coordination.base.FruitBelief`` (same array
attributes, length ``m``) so coordinators can read it directly; brains get
``view()`` – a read-only ``FruitBelief`` snapshot (arrays not writeable).

``score`` is the running mean detector confidence; ``evidence`` is the
log-odds score above; ``gt_id`` is the majority ground-truth id of associated
detections (-1 = false positive) and is used for METRICS ONLY.

Units: metres, seconds, world frame ``map``.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from agsim.coordination.base import BeliefStatus, FruitBelief

try:
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial import cKDTree
except ImportError:  # pragma: no cover
    linear_sum_assignment = None
    cKDTree = None

_ACTIVE_ASSOC = (BeliefStatus.CANDIDATE, BeliefStatus.CONFIRMED, BeliefStatus.ASSIGNED,
                 BeliefStatus.FAILED)
_MERGEABLE = (BeliefStatus.CANDIDATE, BeliefStatus.CONFIRMED, BeliefStatus.ASSIGNED)
CONFIRMED_LIKE = (BeliefStatus.CONFIRMED, BeliefStatus.ASSIGNED, BeliefStatus.PICKED,
                  BeliefStatus.FAILED)
_BIG = 1e12


class FruitBeliefView(FruitBelief):
    """Read-only snapshot handed to brains (arrays are non-writeable views).

    Extra attributes: ``evidence`` (M,), ``first_seen`` (M,), ``lost`` (M,) bool.
    """

    def confirmed_ids(self) -> np.ndarray:
        """Ids of tracks that are CONFIRMED or ASSIGNED (i.e. pickable targets)."""
        s = self.status
        return np.nonzero((s == BeliefStatus.CONFIRMED) | (s == BeliefStatus.ASSIGNED))[0]

    def query(self, p, radius: float, statuses=None) -> np.ndarray:
        """Track ids within ``radius`` m of point p (optionally filtered by status)."""
        if self.m == 0:
            return np.zeros(0, np.int64)
        d2 = np.sum((self.est_pos - np.asarray(p, float)[:3]) ** 2, axis=1)
        mask = d2 <= radius * radius
        if statuses is not None:
            mask &= np.isin(self.status, list(statuses))
        return np.nonzero(mask)[0]

    def ids_on_tree(self, tree_id: int, statuses=(BeliefStatus.CONFIRMED,
                                                  BeliefStatus.ASSIGNED)) -> np.ndarray:
        mask = self.tree_id == tree_id
        if statuses is not None:
            mask &= np.isin(self.status, list(statuses))
        return np.nonzero(mask)[0]


class BeliefManager:
    """Owns the fleet fruit belief. See module docstring for the model.

    cfg keys (defaults): gate_dist 0.08, gate_chi2 11.34 (chi2_3 99%),
    gate_max 3*gate_dist, min_obs 2, association 'hungarian'|'nn',
    default_sigma 0.02 (m, used when a detection has no valid covariance),
    q_pos 0.0 (m^2 process noise added per update; fruit sway),
    cov_scale 1.0 and min_sigma 0.0 (m): detection covariance calibration
    R <- cov_scale*R, smallest eigenvalue floored at min_sigma^2 (use when the
    detector's reported covariance is optimistic),
    hit_evidence 1.0, miss_evidence 0.1, reject_evidence -1.0,
    candidate_timeout 30.0 s, miss_model True, view_fov_deg 60, view_range 2.5,
    min_score 0.0 (detections below are ignored), initial_capacity 1024,
    confirm_score 0.0 (a CANDIDATE is confirmed only once its running mean detector
    score reaches this: foliage false positives score ~0.3-0.7, real fruit ~0.75-0.95),
    max_new_sigma 0.0 (m; > 0: detections whose largest position std exceeds this
    never create tracks, only update them),
    merge_dist 0.0 (m; > 0 merges a track into an older one whose centre is closer
    than this: two real fruit centres can not be closer than ~one fruit diameter, so
    such pairs are duplicates from occlusion depth bias / pose error).
    """

    def __init__(self, cfg: dict | None = None):
        cfg = dict(cfg or {})
        self.cfg = cfg
        self.gate_dist = float(cfg.get("gate_dist", 0.08))
        self.gate_chi2 = float(cfg.get("gate_chi2", 11.34))
        self.gate_max = float(cfg.get("gate_max", 3.0 * self.gate_dist))
        self.min_obs = int(cfg.get("min_obs", 2))
        self.association = str(cfg.get("association", "hungarian"))
        self.default_sigma = float(cfg.get("default_sigma", 0.02))
        self.q_pos = float(cfg.get("q_pos", 0.0))
        self.cov_scale = float(cfg.get("cov_scale", 1.0))
        self.min_sigma = float(cfg.get("min_sigma", 0.0))
        self.hit_evidence = float(cfg.get("hit_evidence", 1.0))
        self.miss_evidence = float(cfg.get("miss_evidence", 0.1))
        self.reject_evidence = float(cfg.get("reject_evidence", -1.0))
        self.candidate_timeout = float(cfg.get("candidate_timeout", 30.0))
        self.miss_model = bool(cfg.get("miss_model", True))
        self.view_cos = float(np.cos(np.radians(float(cfg.get("view_fov_deg", 60.0)) / 2)))
        self.view_range = float(cfg.get("view_range", 2.5))
        self.min_score = float(cfg.get("min_score", 0.0))
        self.confirm_score = float(cfg.get("confirm_score", 0.0))
        self.max_new_sigma = float(cfg.get("max_new_sigma", 0.0))
        self.merge_dist = float(cfg.get("merge_dist", 0.0))
        self.n_merged = 0
        self._cap0 = int(cfg.get("initial_capacity", 1024))
        self._trees_xy = None
        self._tree_ids = None
        self._kd = None
        self.reset()

    # ------------------------------------------------------------ storage
    def reset(self) -> None:
        c = self._cap0
        self._m = 0
        self._est_pos = np.zeros((c, 3))
        self._cov = np.zeros((c, 3, 3))
        self._n_obs = np.zeros(c, np.int32)
        self._last_seen = np.zeros(c)
        self._first_seen = np.zeros(c)
        self._status = np.zeros(c, np.int8)
        self._ripeness = np.zeros(c)
        self._score = np.zeros(c)
        self._tree_id = np.full(c, -1, np.int32)
        self._gt_id = np.full(c, -1, np.int32)
        self._attempts = np.zeros(c, np.int32)
        self._best_vis = np.zeros(c)
        self._evidence = np.zeros(c)
        self._lost = np.zeros(c, bool)
        self._votes: list[dict] = []
        self._grid: dict[tuple, list[int]] = defaultdict(list)
        self._cell_of: list[tuple] = []
        self.version = 0
        self._view = None
        self._view_version = -1
        self.n_detections = 0
        self.n_messages = 0

    def _grow(self) -> None:
        def g(a, fill=0):
            new = np.full((a.shape[0] * 2,) + a.shape[1:], fill, a.dtype)
            new[: a.shape[0]] = a
            return new
        self._est_pos = g(self._est_pos)
        self._cov = g(self._cov)
        self._n_obs = g(self._n_obs)
        self._last_seen = g(self._last_seen)
        self._first_seen = g(self._first_seen)
        self._status = g(self._status)
        self._ripeness = g(self._ripeness)
        self._score = g(self._score)
        self._tree_id = g(self._tree_id, -1)
        self._gt_id = g(self._gt_id, -1)
        self._attempts = g(self._attempts)
        self._best_vis = g(self._best_vis)
        self._evidence = g(self._evidence)
        self._lost = g(self._lost)

    # FruitBelief-compatible attributes (writable slices; coordinators only)
    m = property(lambda s: s._m)
    est_pos = property(lambda s: s._est_pos[: s._m])
    cov = property(lambda s: s._cov[: s._m])
    n_obs = property(lambda s: s._n_obs[: s._m])
    last_seen = property(lambda s: s._last_seen[: s._m])
    first_seen = property(lambda s: s._first_seen[: s._m])
    status = property(lambda s: s._status[: s._m])
    ripeness = property(lambda s: s._ripeness[: s._m])
    score = property(lambda s: s._score[: s._m])
    tree_id = property(lambda s: s._tree_id[: s._m])
    gt_id = property(lambda s: s._gt_id[: s._m])
    attempts = property(lambda s: s._attempts[: s._m])
    best_visibility = property(lambda s: s._best_vis[: s._m])
    evidence = property(lambda s: s._evidence[: s._m])
    lost = property(lambda s: s._lost[: s._m])

    def view(self) -> FruitBeliefView:
        """Read-only FruitBelief snapshot (cached until the belief changes)."""
        if self._view is not None and self._view_version == self.version:
            return self._view

        def ro(a):
            v = a[: self._m]
            v.flags.writeable = False
            return v
        v = FruitBeliefView(ro(self._est_pos), ro(self._cov), ro(self._n_obs),
                            ro(self._last_seen), ro(self._status), ro(self._ripeness),
                            ro(self._score), ro(self._tree_id), ro(self._gt_id),
                            ro(self._attempts), ro(self._best_vis))
        v.evidence = ro(self._evidence)
        v.first_seen = ro(self._first_seen)
        v.lost = ro(self._lost)
        self._view, self._view_version = v, self.version
        return v

    # ------------------------------------------------------------ trees
    def set_trees(self, trees: list[dict]) -> None:
        """Static tree list from env.trees(); used to label tracks with tree_id."""
        if not trees:
            self._kd = None
            return
        xy = np.array([[t["pos"][0], t["pos"][1]] for t in trees], float)
        self._trees_xy = xy
        self._tree_ids = np.array([int(t["id"]) for t in trees])
        self._kd = cKDTree(xy) if cKDTree is not None else None

    def _nearest_tree(self, p) -> int:
        if self._trees_xy is None:
            return -1
        if self._kd is not None:
            _, i = self._kd.query(p[:2])
        else:
            i = int(np.argmin(np.sum((self._trees_xy - p[:2]) ** 2, axis=1)))
        return int(self._tree_ids[i])

    # ------------------------------------------------------------ grid
    def _cell(self, p) -> tuple:
        h = self.gate_max
        return (int(np.floor(p[0] / h)), int(np.floor(p[1] / h)), int(np.floor(p[2] / h)))

    def _neighbours(self, p, k: int = 1) -> list[int]:
        cx, cy, cz = self._cell(p)
        out = []
        grid = self._grid
        rng = range(-k, k + 1)
        for dx in rng:
            for dy in rng:
                for dz in rng:
                    lst = grid.get((cx + dx, cy + dy, cz + dz))
                    if lst:
                        out.extend(lst)
        return out

    def _move(self, i: int) -> None:
        c = self._cell(self._est_pos[i])
        old = self._cell_of[i]
        if c != old:
            self._grid[old].remove(i)
            self._grid[c].append(i)
            self._cell_of[i] = c

    # ------------------------------------------------------------ fusion
    def _det_covs(self, dets) -> np.ndarray:
        """(k,3,3) calibrated detection covariances (see ``_det_cov``), batched."""
        R = np.empty((len(dets), 3, 3))
        default = np.eye(3) * self.default_sigma ** 2
        for j, d in enumerate(dets):
            c = getattr(d, "position_cov", None)
            if c is not None:
                c = np.asarray(c, float)
                if c.shape == (3, 3) and np.isfinite(c).all() and (np.diag(c) > 0).all():
                    R[j] = c * self.cov_scale
                    continue
            R[j] = default
        if self.min_sigma > 0:
            lo = np.linalg.eigvalsh(R)[:, 0]
            add = np.maximum(self.min_sigma ** 2 - lo, 0.0)
            R += add[:, None, None] * np.eye(3)
        return R

    def _det_cov(self, d) -> np.ndarray:
        """Detection covariance, calibrated: cov_scale * R, eigenvalues floored at min_sigma^2."""
        R = getattr(d, "position_cov", None)
        if R is not None:
            R = np.asarray(R, float)
            if not (R.shape == (3, 3) and np.all(np.isfinite(R)) and np.all(np.diag(R) > 0)):
                R = None
        if R is None:
            R = np.eye(3) * self.default_sigma ** 2
        elif self.cov_scale != 1.0:
            R = R * self.cov_scale
        if self.min_sigma > 0:
            lo = float(np.linalg.eigvalsh(R)[0])
            if lo < self.min_sigma ** 2:
                R = R + np.eye(3) * (self.min_sigma ** 2 - lo)
        return R

    def _new_track(self, z, R, d, t) -> int:
        if self._m >= self._est_pos.shape[0]:
            self._grow()
        i = self._m
        self._m += 1
        self._est_pos[i] = z
        self._cov[i] = R
        self._n_obs[i] = 1
        self._last_seen[i] = t
        self._first_seen[i] = t
        self._status[i] = BeliefStatus.CANDIDATE
        self._ripeness[i] = float(getattr(d, "ripeness_est", 0.0))
        self._score[i] = float(getattr(d, "score", 1.0))
        self._tree_id[i] = self._nearest_tree(z)
        g = int(getattr(d, "fruit_id", -1))
        self._votes.append({g: 1})
        self._gt_id[i] = g
        self._attempts[i] = 0
        self._best_vis[i] = float(getattr(d, "visibility", 0.0))
        self._evidence[i] = self.hit_evidence
        self._lost[i] = False
        c = self._cell(z)
        self._grid[c].append(i)
        self._cell_of.append(c)
        if self.min_obs <= 1:
            self._status[i] = BeliefStatus.CONFIRMED
        return i

    def _update_track(self, i, z, R, d, t) -> None:
        P = self._cov[i]
        if self.q_pos > 0:
            P = P + np.eye(3) * self.q_pos
        S = P + R
        K = P @ np.linalg.inv(S)
        self._est_pos[i] = self._est_pos[i] + K @ (z - self._est_pos[i])
        P = (np.eye(3) - K) @ P
        self._cov[i] = 0.5 * (P + P.T)
        n = self._n_obs[i] + 1
        self._n_obs[i] = n
        self._last_seen[i] = t
        self._ripeness[i] += (float(getattr(d, "ripeness_est", 0.0)) - self._ripeness[i]) / n
        self._score[i] += (float(getattr(d, "score", 1.0)) - self._score[i]) / n
        self._best_vis[i] = max(self._best_vis[i], float(getattr(d, "visibility", 0.0)))
        self._evidence[i] += self.hit_evidence
        g = int(getattr(d, "fruit_id", -1))
        v = self._votes[i]
        v[g] = v.get(g, 0) + 1
        if v[g] > v.get(int(self._gt_id[i]), 0):
            self._gt_id[i] = g
        if (self._status[i] == BeliefStatus.CANDIDATE and n >= self.min_obs
                and self._evidence[i] > 0 and self._score[i] >= self.confirm_score):
            self._status[i] = BeliefStatus.CONFIRMED
        self._move(i)

    def _update_tracks(self, I, Zs, Rs, dets, t) -> None:
        """Batched ``_update_track`` for distinct tracks I (one association per track per
        message, guaranteed by the assignment), vectorised KF algebra."""
        I = np.asarray(I, np.int64)
        P = self._cov[I]
        if self.q_pos > 0:
            P = P + np.eye(3) * self.q_pos
        S = P + Rs
        K = np.linalg.solve(S, P).transpose(0, 2, 1)          # P S^-1 (P, S symmetric)
        dz = Zs - self._est_pos[I]
        self._est_pos[I] = self._est_pos[I] + np.einsum("nij,nj->ni", K, dz)
        P = P - K @ P
        self._cov[I] = 0.5 * (P + P.transpose(0, 2, 1))
        n = self._n_obs[I] + 1
        self._n_obs[I] = n
        self._last_seen[I] = t
        rip = np.array([float(getattr(d, "ripeness_est", 0.0)) for d in dets])
        sc = np.array([float(getattr(d, "score", 1.0)) for d in dets])
        vis = np.array([float(getattr(d, "visibility", 0.0)) for d in dets])
        self._ripeness[I] += (rip - self._ripeness[I]) / n
        self._score[I] += (sc - self._score[I]) / n
        self._best_vis[I] = np.maximum(self._best_vis[I], vis)
        self._evidence[I] += self.hit_evidence
        st = self._status
        for i, d in zip(I.tolist(), dets):
            g = int(getattr(d, "fruit_id", -1))
            v = self._votes[i]
            v[g] = v.get(g, 0) + 1
            if v[g] > v.get(int(self._gt_id[i]), 0):
                self._gt_id[i] = g
            if (st[i] == BeliefStatus.CANDIDATE and self._n_obs[i] >= self.min_obs
                    and self._evidence[i] > 0 and self._score[i] >= self.confirm_score):
                st[i] = BeliefStatus.CONFIRMED
            self._move(i)

    def merge_duplicates(self) -> int:
        """Fuse active tracks whose centres are closer than merge_dist (KD-tree pass,
        run from maintain()). The younger track is absorbed and becomes REJECTED."""
        if self.merge_dist <= 0 or cKDTree is None or self._m < 2:
            return 0
        act = np.nonzero(np.isin(self._status[: self._m], _MERGEABLE))[0]
        if act.size < 2:
            return 0
        pairs = cKDTree(self._est_pos[act]).query_pairs(self.merge_dist, output_type="ndarray")
        n0 = self.n_merged
        for a, b in pairs:
            self._merge_pair(int(act[a]), int(act[b]))
        if self.n_merged != n0:
            self.version += 1
        return self.n_merged - n0

    def _merge_pair(self, i: int, j: int) -> None:
        if self._status[i] not in _MERGEABLE or self._status[j] not in _MERGEABLE:
            return
        keep, drop = (j, i) if j < i else (i, j)
        if self._status[drop] not in (BeliefStatus.CANDIDATE, BeliefStatus.CONFIRMED):
            return                      # never drop a track a robot is working on
        # information-form fusion of the two estimates
        Pk, Pd = self._cov[keep], self._cov[drop]
        S = Pk + Pd
        K = Pk @ np.linalg.inv(S)
        self._est_pos[keep] = self._est_pos[keep] + K @ (self._est_pos[drop] - self._est_pos[keep])
        P = (np.eye(3) - K) @ Pk
        self._cov[keep] = 0.5 * (P + P.T)
        nk, nd = int(self._n_obs[keep]), int(self._n_obs[drop])
        self._score[keep] = (self._score[keep] * nk + self._score[drop] * nd) / max(nk + nd, 1)
        self._n_obs[keep] = nk + nd
        self._evidence[keep] += max(self._evidence[drop], 0.0)
        self._last_seen[keep] = max(self._last_seen[keep], self._last_seen[drop])
        self._best_vis[keep] = max(self._best_vis[keep], self._best_vis[drop])
        for g, c in self._votes[drop].items():
            self._votes[keep][g] = self._votes[keep].get(g, 0) + c
        v = self._votes[keep]
        self._gt_id[keep] = max(v, key=v.get)
        if (self._status[keep] == BeliefStatus.CANDIDATE and self._n_obs[keep] >= self.min_obs
                and self._evidence[keep] > 0 and self._score[keep] >= self.confirm_score):
            self._status[keep] = BeliefStatus.CONFIRMED
        self._status[drop] = BeliefStatus.REJECTED
        self._move(keep)
        self.n_merged += 1

    def ingest(self, msg, robot_id: str | None = None, t: float | None = None) -> dict:
        """Fuse one DetectionsMsg. Returns {'matched','new','missed'} counts."""
        t = float(msg.header.stamp if t is None else t)
        dets = [d for d in msg.detections if float(getattr(d, "score", 1.0)) >= self.min_score
                and d.position is not None and np.all(np.isfinite(d.position))]
        self.n_messages += 1
        self.n_detections += len(dets)
        k = len(dets)
        matched_tracks: list[int] = []
        n_new = 0
        if k:
            Z = np.array([np.asarray(d.position, float)[:3] for d in dets])
            Rs = self._det_covs(dets)
            J, I = [], []
            for j in range(k):
                for i in self._neighbours(Z[j]):
                    if self._status[i] in _ACTIVE_ASSOC:
                        J.append(j)
                        I.append(i)
            pairs: list[tuple[int, int]] = []
            if J:
                J = np.asarray(J)
                I = np.asarray(I)
                dz = Z[J] - self._est_pos[I]
                e2 = np.einsum("ij,ij->i", dz, dz)
                keep = e2 <= self.gate_max ** 2
                J, I, dz, e2 = J[keep], I[keep], dz[keep], e2[keep]
                if J.size:
                    S = self._cov[I] + Rs[J]
                    dm2 = np.einsum("ij,ij->i", dz, np.linalg.solve(S, dz[..., None])[..., 0])
                    ok = (dm2 <= self.gate_chi2) | (e2 <= self.gate_dist ** 2)
                    J, I, dm2 = J[ok], I[ok], dm2[ok]
                if J.size:
                    tracks, col = np.unique(I, return_inverse=True)
                    C = np.full((k, tracks.size), np.inf)
                    C[J, col] = dm2
                    pairs = self._associate(C, tracks)
            used = set()
            if pairs:
                jj = [j for j, _ in pairs]
                ii = [i for _, i in pairs]
                self._update_tracks(ii, Z[jj], Rs[jj], [dets[j] for j in jj], t)
                used.update(jj)
                matched_tracks.extend(ii)
            if self.max_new_sigma > 0:
                # poorly localised detections (camera pose uncertain, e.g. float RTK under
                # the canopy; pose covariance is propagated into position_cov) may refine
                # existing tracks but must not seed new ones: their error is a bias shared by
                # the whole frame, so they would map every fruit a second time, offset.
                loc_ok = np.linalg.eigvalsh(Rs)[:, -1] <= self.max_new_sigma ** 2
            else:
                loc_ok = np.ones(k, bool)
            for j in range(k):
                if j not in used and loc_ok[j]:
                    self._new_track(Z[j], Rs[j], dets[j], t)
                    n_new += 1
        n_missed = 0
        if self.miss_model and self._m:
            seen = matched_tracks + list(range(self._m - n_new, self._m))
            n_missed = self._apply_misses(msg, seen)
        self.version += 1
        return {"matched": len(matched_tracks), "new": n_new, "missed": n_missed}

    def _associate(self, C: np.ndarray, tracks: np.ndarray) -> list[tuple[int, int]]:
        finite = np.isfinite(C)
        if not finite.any():
            return []
        if self.association == "nn" or linear_sum_assignment is None:
            out, used_j, used_i = [], set(), set()
            order = np.argsort(C, axis=None, kind="stable")
            for flat in order:
                j, c = divmod(int(flat), C.shape[1])
                if not finite[j, c]:
                    break
                if j in used_j or c in used_i:
                    continue
                used_j.add(j)
                used_i.add(c)
                out.append((j, int(tracks[c])))
            return out
        Cb = np.where(finite, C, _BIG)
        rows, cols = linear_sum_assignment(Cb)
        return [(int(j), int(tracks[c])) for j, c in zip(rows, cols) if finite[j, c]]

    def _apply_misses(self, msg, matched: list[int]) -> int:
        cp = getattr(msg, "camera_pose", None)
        if cp is None:
            return 0
        cp = np.asarray(cp, float)
        if cp.shape[0] < 6 or not np.any(cp):
            return 0
        m = self._m
        d = self._est_pos[:m] - cp[:3]
        dist2 = np.einsum("ij,ij->i", d, d)
        st = self._status[:m]
        mask = (dist2 <= self.view_range ** 2) & (dist2 > 1e-12) & (
            (st == BeliefStatus.CANDIDATE) | (st == BeliefStatus.CONFIRMED))
        if not mask.any():
            return 0
        r, p, y = cp[3], cp[4], cp[5]
        fwd = np.array([np.cos(y) * np.cos(p), np.sin(y) * np.cos(p), -np.sin(p)])
        idx = np.nonzero(mask)[0]
        cosang = (d[idx] @ fwd) / np.sqrt(dist2[idx])
        idx = idx[cosang >= self.view_cos]
        if matched:
            idx = idx[~np.isin(idx, matched)]
        self._evidence[idx] -= self.miss_evidence
        return int(idx.size)

    # ------------------------------------------------------------ maintenance
    def maintain(self, t: float) -> int:
        """Reject stale candidates / low-evidence tracks. Returns # newly rejected."""
        m = self._m
        if not m:
            return 0
        st = self._status[:m]
        cand = st == BeliefStatus.CANDIDATE
        stale = cand & (t - self._last_seen[:m] > self.candidate_timeout)
        weak = ((cand | (st == BeliefStatus.CONFIRMED))
                & (self._evidence[:m] < self.reject_evidence))
        rej = stale | weak
        n = int(rej.sum())
        self.merge_duplicates()
        if n:
            st[rej] = BeliefStatus.REJECTED
            self.version += 1
        return n

    def mark(self, ids, status: int) -> None:
        ids = np.asarray(list(ids) if not np.isscalar(ids) else [ids], np.int64)
        ids = ids[(ids >= 0) & (ids < self._m)]
        if ids.size:
            self._status[ids] = status
            self.version += 1

    def apply_event(self, ev) -> None:
        """Update lifecycle from a BrainEvent (or dict with 'kind'/'type' and data)."""
        if isinstance(ev, dict):
            kind = ev.get("kind", ev.get("type"))
            data = ev.get("data", ev)
        else:
            kind, data = ev.kind, ev.data
        ids = []
        if data:
            if "belief_id" in data and data["belief_id"] is not None:
                ids.append(int(data["belief_id"]))
            ids.extend(int(i) for i in data.get("belief_ids", []) or [])
        ids = [i for i in ids if 0 <= i < self._m]
        if not ids:
            return
        if kind == "fruit_picked":
            self.mark(ids, BeliefStatus.PICKED)
        elif kind == "fruit_lost":
            self.mark(ids, BeliefStatus.PICKED)
            self._lost[ids] = True
        elif kind in ("task_failed", "pick_failed"):
            for i in ids:   # one attempt per failure episode (pick_failed + task_failed count once)
                if self._status[i] not in (BeliefStatus.PICKED, BeliefStatus.FAILED):
                    self._status[i] = BeliefStatus.FAILED
                    self._attempts[i] += 1
            self.version += 1

    # ------------------------------------------------------------ metrics
    def confirmed_mask(self) -> np.ndarray:
        return np.isin(self._status[: self._m], CONFIRMED_LIKE)

    def detection_metrics(self, n_true: int, eligible: np.ndarray | None = None) -> dict:
        """Precision / recall of confirmed tracks vs ground truth.

        TP = distinct real fruit ids among confirmed tracks; FP = confirmed
        tracks with gt_id -1 plus duplicates (extra tracks on an already-
        counted fruit). precision = TP / n_confirmed; recall = TP / n_true
        (``eligible`` bool mask over fruit ids restricts the denominator,
        e.g. to ripe fruit)."""
        cm = self.confirmed_mask()
        gt = self._gt_id[: self._m][cm]
        n_conf = int(cm.sum())
        real = gt[gt >= 0]
        uniq = np.unique(real)
        if eligible is not None:
            eligible = np.asarray(eligible, bool)
            denom = int(eligible.sum())
            tp_r = int(eligible[uniq].sum()) if uniq.size else 0
        else:
            denom, tp_r = int(n_true), int(uniq.size)
        tp = int(uniq.size)
        dup = int(real.size - uniq.size)
        fp = int((gt < 0).sum()) + dup
        return {
            "tracks": self._m,
            "confirmed": n_conf,
            "true_positive": tp,
            "false_positive": fp,
            "duplicates": dup,
            "rejected": int((self._status[: self._m] == BeliefStatus.REJECTED).sum()),
            "precision": tp / n_conf if n_conf else 0.0,
            "recall": tp_r / denom if denom else 0.0,
        }

    def position_errors(self, true_pos: np.ndarray) -> np.ndarray:
        """Euclidean error of every confirmed track with a real gt id (m)."""
        cm = self.confirmed_mask()
        gt = self._gt_id[: self._m]
        sel = cm & (gt >= 0)
        if not sel.any():
            return np.zeros(0)
        return np.linalg.norm(self._est_pos[: self._m][sel] - true_pos[gt[sel]], axis=1)
