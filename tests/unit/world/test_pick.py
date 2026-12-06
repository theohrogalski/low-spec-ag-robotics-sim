"""Pick physics: detachment boundary vs analytic model, obstruction, reach,
slip, deflection, clusters / knock-off, grasp statistics, bruising, release,
fruit-count conservation through every state transition."""
import numpy as np
import pytest

from agsim.core.types import FruitState as S
from agsim.world.base import PickRequest
from agsim.world.orchard import detach_threshold_force

from .conftest import isolated_fruits, make_env


def req(i, phase, ee, **kw):
    return PickRequest(robot_id="r0", robot_index=0, fruit_id=int(i), phase=phase,
                       ee_pos=np.asarray(ee, float), **kw)


def grasp(env, i, grip=80.0, tool="gripper"):
    out = env.interact(req(i, "grasp", env.fruits.pos[i], grip_force=grip, tool=tool))
    assert out.ok and out.status == "grasped", out
    return out


def counts_ok(env):
    s = env.harvest_summary()
    assert s["on_tree"] + s["in_bin"] + s["dropped"] + s["damaged"] + s["held"] == s["total"]
    assert set(np.unique(env.fruits.state)) <= {0, 1, 2, 3, 4, 5}


def test_detach_boundary_matches_analytic_model():
    """Sweep pull angle (0..170 deg from the stem axis) and force: detaches iff
    F >= F*(angle) = 1/(cos/F_req + sin/(bend F_req))."""
    env = make_env(rows=2, trees_per_row=6)
    fruits = isolated_fruits(env)
    assert len(fruits) >= 40
    angles = np.deg2rad(np.arange(0, 171, 10))
    k = 0
    checked = 0
    for a in angles:
        for scale in (0.95, 1.05):
            i = fruits[k % len(fruits)]; k += 1
            f = env.fruits
            if f.state[i] != S.ON_TREE:
                continue
            axis = env.stem_axis(i)                     # (0,0,-1) at rest
            perp = np.array([1.0, 0.0, 0.0])
            pd = np.cos(a) * axis + np.sin(a) * perp
            Fstar = float(detach_threshold_force(a, f.detach_force[i], f.bend_factor[i]))
            assert abs(env.required_pull_force(i, pd) - Fstar) < 1e-9 * Fstar
            grasp(env, i, grip=200.0)                    # hold 400 N >> F
            out = env.interact(req(i, "detach", f.pos[i], pull_dir=pd, pull_force=scale * Fstar,
                                   grip_force=200.0))
            if scale > 1:
                assert out.status == "detached", (np.rad2deg(a), out)
                assert f.state[i] == S.DETACHED_HELD
            else:
                assert out.status == "grasped" and not out.ok, (np.rad2deg(a), out)
                assert f.state[i] == S.GRASPED
            checked += 1
    assert checked >= 30
    # bending needs less force than axial (bend_factor < 1); pushing never detaches
    i = fruits[0]
    assert detach_threshold_force(np.pi / 2, 20.0, 0.5) < detach_threshold_force(0.0, 20.0, 0.5)
    assert np.isinf(detach_threshold_force(np.pi, 20.0, 0.5))


def test_twist_reduces_required_pull():
    env = make_env()
    i, j = isolated_fruits(env, 2)
    f = env.fruits
    for fid in (i, j):
        grasp(env, fid, grip=200.0)
    F = 0.8 * f.detach_force[i]
    o1 = env.interact(req(i, "detach", f.pos[i], pull_dir=env.stem_axis(i), pull_force=F, grip_force=200.0))
    assert o1.status == "grasped"
    tq = 0.5 * env.twist_arm[j] * f.detach_force[j]
    o2 = env.interact(req(j, "detach", f.pos[j], pull_dir=env.stem_axis(j),
                          pull_force=0.8 * f.detach_force[j], twist_torque=tq, grip_force=200.0))
    assert o2.status == "detached"


def test_insufficient_force_deflects_branch_quasistatically():
    env = make_env()
    i = isolated_fruits(env, 1)[0]
    f = env.fruits
    grasp(env, i, grip=200.0)
    b = env._node_of[i]; ka = env.nodes["k"][b] / env._phi[i] ** 2
    F = 0.5 * f.detach_force[i]
    pd = env.stem_axis(i)
    p0 = env._anchor_rest[i].copy()
    out = env.interact(req(i, "detach", f.pos[i], pull_dir=pd, pull_force=F, grip_force=200.0))
    assert out.status == "grasped" and not out.ok
    defl = np.linalg.norm(f.anchor[i] - p0)
    assert abs(defl - F / ka) < 1e-9 + 1e-6 * F / ka
    # reported equilibrium fruit position moved along the pull with the branch
    assert (out.fruit_pos - (p0 + env._L[i] * pd)) @ pd > 0.5 * F / ka
    # branch springs back after release
    env.interact(req(i, "release", f.pos[i]))
    assert f.state[i] == S.ON_TREE
    for _ in range(400):
        env.step(0.01)
    assert np.linalg.norm(f.anchor[i] - p0) < 0.2 * defl


def test_slip_when_load_exceeds_grip():
    env = make_env()
    i = isolated_fruits(env, 1)[0]
    f = env.fruits
    grasp(env, i, grip=4.0)                  # hold = 2.0 * 4 N = 8 N
    out = env.interact(req(i, "detach", f.pos[i], pull_dir=env.stem_axis(i),
                           pull_force=3 * f.detach_force[i], grip_force=4.0))
    assert out.status == "slipped" and f.state[i] == S.ON_TREE and f.holder[i] == -1
    assert env._awake[i] == 1
    assert any(e["type"] == "slipped" for e in env.events)


def test_suction_hold_limit():
    env = make_env(crop="citrus")            # high separation force ~75 N
    f = env.fruits
    i = isolated_fruits(env, 1)[0]
    f.detach_force[i] = 70.0
    grasp(env, i, tool="suction")
    out = env.interact(req(i, "detach", f.pos[i], pull_dir=env.stem_axis(i), pull_force=100.0,
                           tool="suction"))
    assert out.status == "slipped"


def test_rigid_branch_blocks_and_twigs_only_disturb():
    env = make_env()
    f = env.fruits
    lay = env.layout
    i = isolated_fruits(env, 1)[0]
    # path straight through the trunk of the fruit's tree
    trunk = np.nonzero((lay.cap_owner == f.tree_id[i]) & (lay.cap_kind == 0))[0][0]
    mid = 0.5 * (lay.cap_p0[trunk] + lay.cap_p1[trunk])
    p = f.pos[i]
    start = mid + (mid - p) / np.linalg.norm(mid - p) * 0.5
    path = np.vstack([start, mid, p])
    out = env.interact(req(i, "approach", start, approach_path=path))
    assert out.status == "blocked" and lay.cap_rigid[out.blocked_by]
    assert any(e["type"] == "blocked" for e in env.events)
    # a clear path from the outside (short, from the open side) is not blocked, or blocked only by rigid
    ok = 0
    for j in isolated_fruits(env, 40):
        d = np.array([0.0, np.sign(f.pos[j, 1] - env.trees()[f.tree_id[j]]["pos"][1]) or 1.0, 0.0])
        path = np.vstack([f.pos[j] + 0.3 * d, f.pos[j]])
        o = env.interact(PickRequest("r1", 1, j, "approach", path[0], approach_path=path))
        assert o.status in ("moving", "contact", "blocked")
        if o.status == "blocked":
            assert lay.cap_rigid[o.blocked_by]
        else:
            ok += 1
    assert ok > 10


def test_out_of_reach():
    env = make_env()
    i = isolated_fruits(env, 1)[0]
    p = env.fruits.pos[i]
    path = np.vstack([p + [0, 1.5, 0], p + [0, 0.6, 0]])
    out = env.interact(req(i, "approach", path[0], approach_path=path))
    assert out.status == "out_of_reach"


def test_grasp_success_degrades_with_error_and_motion():
    env = make_env(rows=2, trees_per_row=8)
    f = env.fruits
    fr = isolated_fruits(env)[:120]
    n = len(fr) // 3
    res = []
    for g, ids in enumerate((fr[:n], fr[n:2 * n], fr[2 * n:3 * n])):
        succ = 0
        for i in ids:
            r = f.radius[i]
            ee = f.pos[i] + ([0, 0, 0], [r * 1.0, 0, 0], [0, 0, 0])[g]
            vel = ([0, 0, 0], [0, 0, 0], [0.5, 0, 0])[g]
            o = env.interact(PickRequest("r0", 0, i, "grasp", np.array(ee), ee_vel=np.array(vel, float)))
            succ += o.status == "grasped"
        res.append(succ / len(ids))
    print(f"\nGRASP success: centred/still {res[0]:.2f}, 1r offset {res[1]:.2f}, 0.5 m/s rel {res[2]:.2f}")
    assert res[0] > 0.95 and res[1] < 0.8 and res[2] < 0.6, res


def test_cluster_neighbours_knocked_off_statistics():
    """Knock-off probability grows with the detachment jerk (load)."""
    def run(load_scale):
        env = make_env(rows=2, trees_per_row=6, cluster_prob=0.9)
        f = env.fruits
        knocked = 0
        tried = 0
        seen = set()
        for i in range(f.n):
            c = f.cluster_id[i]
            if c < 0 or c in seen or f.state[i] != S.ON_TREE:
                continue
            seen.add(c)
            env.interact(req(i, "grasp", f.pos[i], grip_force=500.0))
            if f.state[i] != S.GRASPED:
                continue
            fstar = env.required_pull_force(i, env.stem_axis(i))
            out = env.interact(req(i, "detach", f.pos[i], pull_dir=env.stem_axis(i),
                                   pull_force=fstar * load_scale, grip_force=500.0))
            assert out.status == "detached"
            knocked += len(out.knocked_off)
            tried += 1
            for j in out.knocked_off:
                assert f.state[j] == S.DROPPED
            counts_ok(env)
        return knocked / tried
    lo, hi = run(1.01), run(3.0)
    print(f"\nKNOCK-OFF per detached cluster fruit: load 1.01xF* {lo:.2f}, 3xF* {hi:.2f}")
    assert 0.0 < lo < hi, (lo, hi)


def test_release_bin_damage_and_drop_with_count_conservation():
    env = make_env()
    f = env.fruits
    a, b_, c = isolated_fruits(env, 3)
    bins = env.bins()
    for i in (a, b_, c):
        grasp(env, i, grip=200.0)
        env.interact(req(i, "detach", f.pos[i], pull_dir=env.stem_axis(i), pull_force=500.0, grip_force=200.0))
        assert f.state[i] == S.DETACHED_HELD
        counts_ok(env)
    top = np.array(bins[0]["pos"])
    # gentle release just above the fruit in the bin -> IN_BIN
    o = env.interact(req(a, "release", top + [0, 0, -0.45], at_bin=True))
    assert o.status == "binned" and f.state[a] == S.IN_BIN and bins[0]["count"] == 1
    # 1.5 m drop into the bin -> DAMAGED
    o = env.interact(req(b_, "release", top + [0, 0, 1.5], at_bin=True))
    assert f.state[b_] == S.DAMAGED and f.bruise[b_] >= env.damage_threshold
    # release away from a bin -> DROPPED, falls to the ground and bruises
    o = env.interact(req(c, "release", f.pos[c]))
    assert o.status == "dropped" and f.state[c] == S.DROPPED
    for _ in range(200):
        env.step(0.01)
    assert abs(f.pos[c, 2] - f.radius[c] - env.terrain_height(f.pos[c, 0], f.pos[c, 1])) < 1e-6
    assert f.bruise[c] > 0.5
    counts_ok(env)
    types = [e["type"] for e in env.events]
    for t in ("grasped", "detached", "binned", "damaged", "dropped", "ground_impact"):
        assert t in types
    for e in env.events:
        assert {"t", "type", "fruit_id", "robot_id"} <= set(e)


def test_random_campaign_conserves_fruit_count():
    env = make_env(rows=2, trees_per_row=5, cluster_prob=0.7)
    f = env.fruits
    rng = np.random.default_rng(3)
    N = f.n
    for step in range(600):
        i = int(rng.integers(N))
        ph = rng.choice(["approach", "grasp", "detach", "release"])
        ee = f.pos[i] + rng.normal(0, 0.02, 3)
        env.interact(PickRequest("r%d" % (step % 3), step % 3, i, ph, ee,
                                 ee_vel=rng.normal(0, 0.2, 3), pull_dir=rng.normal(size=3),
                                 pull_force=float(rng.uniform(0, 60)), grip_force=float(rng.uniform(5, 40)),
                                 at_bin=bool(rng.random() < 0.5)))
        env.step(0.01)
        counts_ok(env)
        held = (f.state == S.GRASPED) | (f.state == S.DETACHED_HELD)
        assert np.all(f.holder[held] >= 0) and np.all(f.holder[~held] == -1)
    s = env.harvest_summary()
    assert s["total"] == N and s["on_tree"] < N


def test_held_fruit_follows_ee():
    env = make_env()
    i = isolated_fruits(env, 1)[0]
    f = env.fruits
    grasp(env, i, grip=200.0)
    env.interact(req(i, "detach", f.pos[i], pull_dir=env.stem_axis(i), pull_force=500.0, grip_force=200.0))
    ee = f.pos[i] + np.array([0.3, -0.2, 0.1])
    env.interact(req(i, "hold", ee))
    off = f.pos[i] - ee
    assert np.linalg.norm(off) < f.radius[i]
    env.interact(req(i, "hold", ee + 1.0))
    np.testing.assert_allclose(f.pos[i] - (ee + 1.0), off)
