"""Tool / pick protocol: approach -> grasp -> detach -> release via env.interact,
payload & bin semantics (ground onboard bin, drone carries to env bin), unload."""
import numpy as np

from agsim.core.types import FruitState, Twist
from agsim.robots import make_robot
from agsim.robots.base import Command
from tests.unit.robots.mockenv import MockEnv

DT = 0.01


def ticks(robots, env, n):
    for _ in range(n):
        for r in robots:
            r.step(DT, env)


def setup_ground(name="small_4w_arm", n_fruit=1, **kw):
    env = MockEnv(n_fruit=n_fruit, **kw)
    r = make_robot(name, "h", 0)
    arm = r.arms[0]
    p = r.state.pose.transform_point(arm.shoulder_local + np.array([0.3, 0.5, 0.3]))
    env.fruits.pos[:] = p
    env.fruits.anchor[:] = p + np.array([0, 0, 0.04])
    return r, env, p


def pick(r, env, fid, p, pull_force=30.0, n=300):
    r.apply_command(Command(ee_target=p, tool="close", target_fruit=fid))
    ticks([r], env, n)
    r.apply_command(Command(ee_target=p, tool="pull", target_fruit=fid, pull_force=pull_force))
    ticks([r], env, 5)


def test_full_pick_sequence_ground():
    r, env, p = setup_ground()
    r.apply_command(Command(ee_target=p, tool="close", target_fruit=0))
    ticks([r], env, 300)
    phases = [c[0] for c in env.calls]
    assert phases[0] == "approach" and "grasp" in phases
    assert r.state.tool_state == "closed" and r.state.held_fruit == 0
    assert np.linalg.norm(r.state.ee_pos - p) < 0.03
    r.apply_command(Command(ee_target=p, tool="pull", target_fruit=0, pull_force=30.0))
    ticks([r], env, 3)
    assert r.state.tool_state == "holding" and env.fruits.state[0] == FruitState.DETACHED_HELD
    # held fruit follows the tcp
    r.apply_command(Command(ee_target=p + np.array([0, -0.3, 0.2]), tool=None, target_fruit=0))
    ticks([r], env, 200)
    np.testing.assert_allclose(env.fruits.pos[0], r.state.ee_pos, atol=1e-12)
    r.apply_command(Command(tool="release", target_fruit=0))
    ticks([r], env, 3)
    assert env.calls[-1] == ("release", 0, True)
    assert env.fruits.state[0] == FruitState.IN_BIN
    assert r.state.payload == 1 and r.state.held_fruit == -1 and r.state.tool_state == "open"
    assert r.state.last_tool_status == "binned"
    seq = [c[0] for c in env.calls]
    # phases appear in protocol order
    assert seq.index("approach") < seq.index("grasp") < seq.index("detach") < seq.index("release")


def test_weak_pull_does_not_detach():
    r, env, p = setup_ground()
    pick(r, env, 0, p, pull_force=5.0)
    assert r.state.tool_state == "closed" and env.fruits.state[0] == FruitState.GRASPED


def test_full_onboard_bin_drops():
    r, env, p = setup_ground()
    r.state.payload = r.state.payload_capacity
    pick(r, env, 0, p)
    r.apply_command(Command(tool="release", target_fruit=0))
    ticks([r], env, 1)
    assert env.calls[-1] == ("release", 0, False) and env.fruits.state[0] == FruitState.DROPPED
    assert r.state.payload == r.state.payload_capacity


def test_no_grasp_when_far():
    r, env, p = setup_ground()
    r.apply_command(Command(ee_target=p + np.array([0, 0, 2.0]), tool="close", target_fruit=0))
    ticks([r], env, 300)
    assert r.state.tool_state == "open" and all(c[0] == "approach" for c in env.calls)


def test_drone_carries_fruit_to_env_bin():
    bin_ = {"id": 7, "pos": (6.0, 0.0, 0.0), "capacity": 500, "count": 0}
    env = MockEnv(n_fruit=2, bins=[bin_])
    r = make_robot("drone_picker", "d", 0, {"pose": (0, 0, 2.0, 0, 0, 0)})
    for fid in (0, 1):
        r.apply_command(Command())
        ticks([r], env, 50)
        tgt = r.state.ee_pos + np.array([0.15, 0.0, 0.05])
        env.fruits.pos[fid] = tgt
        env.fruits.anchor[fid] = tgt + np.array([0, 0, 0.04])
        pick(r, env, fid, tgt, n=200)
        assert r.state.tool_state == "holding" and r.state.payload == 0   # drones carry, no storage
        if fid == 0:                                         # release away from any bin -> dropped
            r.apply_command(Command(tool="release", target_fruit=fid))
            ticks([r], env, 1)
            assert env.calls[-1] == ("release", 0, False) and env.fruits.state[0] == FruitState.DROPPED
        else:                                                # fly over the bin, then release
            r.apply_command(Command(twist=Twist(vx=1.5)))
            while r.state.pose.x < 6.0:
                r.step(DT, env)
            r.apply_command(Command(tool="release", target_fruit=fid))
            ticks([r], env, 1)
            assert env.calls[-1] == ("release", 1, True) and env.fruits.state[1] == FruitState.IN_BIN
        assert r.state.held_fruit == -1


def test_unload_to_bin_and_cart():
    env = MockEnv(bins=[{"id": 3, "pos": (2.0, 0.0, 0.0), "capacity": 100, "count": 0}])
    r = make_robot("small_4w_arm", "h", 0)
    r.state.payload = 12
    r.apply_command(Command(tool="release"))
    ticks([r], env, 2)
    assert r.state.payload == 0
    ev = [e for e in env.events if e["type"] == "unload"]
    assert len(ev) == 1 and ev[0]["n"] == 12 and ev[0]["bin_id"] == 3
    # to a transport cart when no bin in range
    env2 = MockEnv()
    h = make_robot("tank_arm", "t", 0)
    c = make_robot("transport_cart", "c", 1, {"pose": (0, 2.0, 0, 0, 0, 0)})
    ticks([h, c], env2, 1)
    h.state.payload = 30
    h.apply_command(Command(tool="release"))
    ticks([h, c], env2, 1)
    assert h.state.payload == 0 and c.state.payload == 30
    # out of range: nothing happens
    far = make_robot("small_4w_arm", "f", 2, {"pose": (50, 50, 0, 0, 0, 0)})
    far.state.payload = 5
    far.apply_command(Command(tool="release"))
    ticks([far], env2, 1)
    assert far.state.payload == 5 and far.state.last_tool_status == "no_bin_in_range"


def test_multi_arm_platform_arm_selection():
    env = MockEnv(n_fruit=1)
    r = make_robot("large_4w_platform", "p", 0)
    q0 = r.state.joint_pos.copy()
    arm1 = r.arms[1]
    tgt = r.state.pose.transform_point(arm1.shoulder_local + np.array([0.3, -0.6, 1.0]))
    r.apply_command(Command(arm=1, ee_target=tgt))
    ticks([r], env, 400)
    np.testing.assert_array_equal(r.state.joint_pos[r.arm_slices[0]], q0[r.arm_slices[0]])  # arm0 holds
    assert np.linalg.norm(r.ee_world(1) - tgt) < 0.005
    np.testing.assert_allclose(r.state.ee_pos, r.ee_world(1))


def test_estop_freezes_arm_and_base():
    r, env, p = setup_ground()
    r.apply_command(Command(twist=Twist(vx=1.0), ee_target=p, stop=True))
    q0 = r.state.joint_pos.copy()
    ticks([r], env, 50)
    np.testing.assert_array_equal(r.state.joint_pos, q0)
    assert r.state.pose.x == 0.0


def test_last_pick_published_on_state():
    r, env, p = setup_ground()
    assert r.state.last_pick is None
    pick(r, env, 0, p)
    lp = r.state.last_pick
    assert lp["phase"] == "detach" and lp["fruit_id"] == 0 and lp["status"] == "detached" and lp["ok"]
    assert set(lp) >= {"t", "applied_force", "bruise_added", "blocked_by", "knocked_off", "detail"}


def test_charging_at_station():
    st = {"id": 0, "pos": (0.3, 0.0, 0.0), "radius": 1.0, "kinds": ["small_4w", "drone"], "power_w": 800.0}
    env = MockEnv(stations=[st])
    r = make_robot("small_4w_arm", "h", 0)
    cap = 3600.0 * r.spec.battery_wh
    r._stored_j = 0.5 * cap
    r.apply_command(Command(stop=True))
    ticks([r], env, 100)                                   # 1 s
    P_in = min(800.0, r.spec.battery_wh) * 0.9 - r.power_w
    assert r.state.charging
    assert abs(r.state.battery - (0.5 + P_in * 1.0 / cap)) < 1e-9
    assert any(e["type"] == "charging_started" for e in env.events)
    # moving -> no charging; wrong kind -> no charging
    r.apply_command(Command(twist=Twist(vx=0.5)))
    ticks([r], env, 20)
    assert not r.state.charging
    t = make_robot("tank_arm", "t", 1, {"pose": (0.3, 0, 0, 0, 0, 0)})
    t._stored_j = 0.5 * 3600 * t.spec.battery_wh
    ticks([t], env, 10)
    assert not t.state.charging and t.state.battery < 0.5
    # drone: only when landed, battery never exceeds 1
    d = make_robot("drone_scout", "d", 2, {"pose": (0.3, 0, 0.0, 0, 0, 0)})
    ticks([d], MockEnv(stations=[st]), 300)
    assert d.landed and d.state.charging and d.state.battery == 1.0


def test_unknown_fruit_identity_still_interacts():
    """Regression B1 (2026-12-06): brains only know a belief track, not the world's
    fruit id, and send target_fruit=-1. The robot used to return early and never call
    env.interact, so nothing was ever harvested. Now 'close' grasps the fruit at the tcp."""
    r, env, p = setup_ground()
    r.apply_command(Command(ee_target=p, tool="close", target_fruit=-1))
    ticks([r], env, 300)
    assert ("grasp", 0, False) in env.calls
    assert r.state.held_fruit == 0
    r.apply_command(Command(ee_target=p, tool="pull", target_fruit=-1, pull_force=30.0))
    ticks([r], env, 3)
    assert env.fruits.state[0] == FruitState.DETACHED_HELD


def test_failed_grasp_is_one_attempt():
    """Regression B8: a missed grasp used to leave the tool 'open' and re-roll the grasp
    probability every tick until it succeeded. One close = one attempt."""
    from agsim.world.base import PickOutcome
    r, env, p = setup_ground()
    real = env.interact

    def always_miss(req):                           # e.g. the grasp-probability roll failed
        if req.phase == "grasp":
            env.calls.append((req.phase, req.fruit_id, req.at_bin))
            return PickOutcome(False, "missed")
        return real(req)
    env.interact = always_miss
    r.apply_command(Command(ee_target=p, tool="close", target_fruit=0))
    ticks([r], env, 300)
    assert sum(c[0] == "grasp" for c in env.calls) == 1
    assert r.state.tool_state == "closed" and r.state.held_fruit == -1
