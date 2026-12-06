"""Coordinator: task generation, capability/height matching, retries, unload/recharge, comm."""
import numpy as np
import pytest

from agsim.core.types import Pose
from agsim.coordination.base import BeliefStatus as BS
from agsim.coordination.belief import BeliefManager
from agsim.coordination.coordinator import DecentralizedCoordinator, MarketCoordinator
from agsim.control.base import BrainEvent
from agsim.sensors.msgs import Detection, DetectionsMsg, Header

TREES = [{"id": i, "pos": (i * 1.5, r * 3.6, 0.0), "height": 3.0, "canopy_radius": 0.6}
         for r in range(2) for i in range(4)]
for k, t in enumerate(TREES):
    t["id"] = k
LANES = [{"id": 0, "p0": (-0.5, -1.8), "p1": (5, -1.8)}, {"id": 1, "p0": (-0.5, 1.8), "p1": (5, 1.8)},
         {"id": 2, "p0": (-0.5, 5.4), "p1": (5, 5.4)}]
PRIOR = {"trees": TREES, "lanes": LANES, "bins": [{"id": 0, "pos": (-6, 1.8, 0)}],
         "charging": [{"id": 0, "pos": (-6, -2, 0)}], "bounds": (-12, 20, -6, 10)}

ROBOTS = [
    {"id": "drone", "kind": "drone", "capabilities": frozenset({"fly", "harvest"}), "max_speed": 2.0},
    {"id": "ground", "kind": "small_4w", "capabilities": frozenset({"harvest"}), "max_speed": 1.0,
     "max_pick_z": 2.2},
    {"id": "scout", "kind": "drone", "capabilities": frozenset({"fly", "scout"}), "max_speed": 3.0},
]


def status(pos=None, **kw):
    out = {}
    for r in ROBOTS:
        p = (pos or {}).get(r["id"], (-3.0, 1.8, 0.0))
        out[r["id"]] = {"pose": Pose(*p), "battery": 1.0, "payload": 0, "payload_capacity": 20,
                        "kind": r["kind"], "capabilities": r["capabilities"], "max_speed": r["max_speed"],
                        "max_pick_z": r.get("max_pick_z", 6.0), **kw.get(r["id"], {})}
    return out


def belief_with(points):
    b = BeliefManager({"min_obs": 1, "miss_model": False})
    b.set_trees(TREES)
    dets = [Detection(i, (0, 0, 1, 1), 0.9, np.asarray(p, float), np.eye(3) * 1e-4, 1, 1)
            for i, p in enumerate(points)]
    b.ingest(DetectionsMsg(Header(0, "c"), dets))
    return b


def coord(cls=MarketCoordinator, **cfg):
    c = cls({"allocator": "hungarian", "queue_len": 1, **cfg})
    c.reset(PRIOR, ROBOTS)
    return c


def test_scout_tasks_per_tree_side_go_to_scout():
    c = coord()
    scouts = [t for t in c.tasks.values() if t.kind == "scout_tree"]
    assert len(scouts) == 2 * len(TREES)
    q = c.update(0.0, BeliefManager({}), status(), [])
    assert q["scout"] and q["scout"][0].kind == "scout_tree"
    # targets in the lanes, half a row spacing off the tree, at 0.6 * height
    t = q["scout"][0]
    tree = TREES[t.tree_id]
    assert abs(abs(t.target[1] - tree["pos"][1]) - 1.8) < 1e-6 and t.target[2] == pytest.approx(1.8)


def test_height_preference_drone_high_ground_low():
    b = belief_with([[0.3, 0.3, 3.0], [1.8, 0.3, 0.9]])     # high fruit on tree 0, low on tree 1
    c = coord(scout=False)
    q = c.update(0.0, b, status(), [])
    assert q["drone"][0].meta["band"] == "high" and q["ground"][0].meta["band"] == "low"
    assert (b.status == BS.ASSIGNED).all()


def test_ground_cannot_take_fruit_above_reach():
    b = belief_with([[0.3, 0.3, 3.0]])
    c = coord(scout=False)
    rs = status()
    task = next(t for t in c.tasks.values()) if c.tasks else None
    c._generate_harvest(b)
    task = next(t for t in c.tasks.values() if t.kind.startswith("harvest"))
    r_ground = {"id": "ground", "capabilities": rs["ground"]["capabilities"], "end_pos": np.zeros(3),
                "max_pick_z": 2.2, "max_speed": 1.0}
    r_scout = {"id": "scout", "capabilities": rs["scout"]["capabilities"], "end_pos": np.zeros(3)}
    assert np.isinf(c.cost(r_ground, task)) and np.isinf(c.cost(r_scout, task))


def test_lane_aware_distance():
    c = coord()
    # same lane: straight; different lane: around the row end
    assert c._lane_dist(np.array([1.0, 1.8]), np.array([4.0, 1.8])) == pytest.approx(3.0)
    d = c._lane_dist(np.array([2.0, 1.8]), np.array([2.0, -1.8]))
    assert d > 3.6 + 2 * 2.0


def test_failure_retry_with_other_robot_then_give_up():
    b = belief_with([[0.3, 0.3, 1.5]])
    c = coord(scout=False, max_attempts=2, height_split=10.0)
    q = c.update(0.0, b, status(), [])
    first = "ground" if q["ground"] else "drone"
    other = "drone" if first == "ground" else "ground"
    tid = q[first][0].id
    ev = [BrainEvent(1.0, first, "pick_failed", tid, {"belief_id": 0}),
          BrainEvent(1.0, first, "task_failed", tid, {"belief_id": 0, "reason": "blocked"})]
    for e in ev:
        b.apply_event(e)
    q = c.update(1.0, b, status(), ev)
    assert b.attempts[0] == 1 and not q[first] and q[other] and q[other][0].fruit_ids == [0]
    tid2 = q[other][0].id
    ev = [BrainEvent(2.0, other, "pick_failed", tid2, {"belief_id": 0}),
          BrainEvent(2.0, other, "task_failed", tid2, {"belief_id": 0})]
    for e in ev:
        b.apply_event(e)
    q = c.update(2.0, b, status(), ev)
    assert b.status[0] == BS.FAILED and not q["drone"] and not q["ground"]
    assert c.stats["failed"]["harvest_tree_side"] == 2


def test_task_done_and_auto_complete():
    b = belief_with([[0.3, 0.3, 1.5], [0.4, 0.35, 1.6]])
    c = coord(scout=False, height_split=10.0)
    q = c.update(0.0, b, status(), [])
    rid = "ground" if q["ground"] else "drone"
    b.apply_event(BrainEvent(1, rid, "fruit_picked", -1, {"belief_ids": [0, 1]}))
    q = c.update(1.0, b, status(), [])
    assert not q[rid] and c.stats["done"]["harvest_tree_side"] == 1


def test_unload_and_recharge_preempt():
    b = belief_with([[0.3, 0.3, 1.5]])
    c = coord(scout=False, height_split=10.0, recharge_soc=0.2, unload_frac=0.9)
    c.update(0.0, b, status(), [])
    q = c.update(1.0, b, status(ground={"payload": 19}, drone={"battery": 0.1}), [])
    assert q["ground"][0].kind == "unload" and q["ground"][0].meta["bin_id"] == 0
    assert q["drone"][0].kind == "recharge" and q["drone"][0].meta["station_id"] == 0
    # robot-specific tasks never given to others; done when condition clears
    q = c.update(2.0, b, status(ground={"payload": 0}, drone={"battery": 0.99}), [])
    assert all(t.kind not in ("unload", "recharge") for v in q.values() for t in v)


def test_market_base_station_out_of_range_gets_no_tasks():
    c = coord(comm={"range": 5.0, "base_pos": [-6, 1.8, 0]})
    q = c.update(0.0, BeliefManager({}), status(pos={"scout": (100, 100, 5)}), [])
    assert q["scout"] == []
    q = c.update(1.0, BeliefManager({}), status(pos={"scout": (-5, 1.8, 0)}), [])
    assert q["scout"]


def test_decentralized_duplicate_claims_when_disconnected_then_resolved():
    robots = [{"id": "s1", "kind": "drone", "capabilities": frozenset({"fly", "scout"}), "max_speed": 3},
              {"id": "s2", "kind": "drone", "capabilities": frozenset({"fly", "scout"}), "max_speed": 3}]
    c = DecentralizedCoordinator({"queue_len": 1, "comm": {"range": 5.0},
                                  "scout_offset": 1.8})
    c.reset({"trees": TREES[:1], "lanes": LANES, "bins": [], "charging": [], "bounds": None}, robots)
    far = {"s1": {"pose": Pose(0, 1.8, 2), "capabilities": robots[0]["capabilities"], "kind": "drone",
                  "max_speed": 3, "battery": 1},
           "s2": {"pose": Pose(0, 50, 2), "capabilities": robots[1]["capabilities"], "kind": "drone",
                  "max_speed": 3, "battery": 1}}
    q = c.update(0.0, BeliefManager({}), far, [])
    assert q["s1"][0].id == q["s2"][0].id and c.stats["duplicate_claims"] == 1
    near = dict(far)
    near["s2"] = dict(far["s2"], pose=Pose(1, 1.8, 2))
    q = c.update(5.0, BeliefManager({}), near, [])
    ids = [t.id for v in q.values() for t in v]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("alloc", ["greedy", "hungarian", "auction"])
def test_all_allocators_plug_in(alloc):
    b = belief_with([[0.3, 0.3, 3.0], [1.8, 0.3, 0.9], [3.3, 3.9, 1.0]])
    c = coord(allocator=alloc, queue_len=2)
    q = c.update(0.0, b, status(), [])
    ids = [t.id for v in q.values() for t in v]
    assert len(ids) == len(set(ids)) and all(len(v) <= 2 for v in q.values())
    assert all(t.kind == "scout_tree" for t in q["scout"])
