"""URDF validity, parser round trip, generator freshness, spec contents."""
import os
import shutil
import subprocess

import numpy as np
import pytest

from agsim.robots import ROBOT_TYPES, make_robot
from agsim.robots.urdf_gen import GENERATORS
from agsim.robots.urdf_model import URDFModel, load_urdf, urdf_path

SENSOR_LINKS = ("camera_link", "camera_color_optical_frame", "camera_depth_optical_frame",
                "lidar_link", "imu_link", "gnss_link")


@pytest.mark.parametrize("name", ROBOT_TYPES)
def test_committed_urdf_matches_generator(name):
    with open(urdf_path(name)) as f:
        assert f.read() == GENERATORS[name](), "run: python -m agsim.robots.urdf_gen"


@pytest.mark.parametrize("name", ROBOT_TYPES)
@pytest.mark.skipif(shutil.which("check_urdf") is None, reason="ROS check_urdf not installed")
def test_check_urdf(name):
    r = subprocess.run(["check_urdf", urdf_path(name)], capture_output=True, text=True, timeout=20)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Successfully Parsed XML" in r.stdout


@pytest.mark.parametrize("name", ROBOT_TYPES)
def test_parse_round_trip(name):
    m = load_urdf(name)
    m2 = URDFModel.from_string(m.to_urdf())
    assert set(m.links) == set(m2.links) and set(m.joints) == set(m2.joints)
    q = {j.name: 0.3 for j in m.movable_joints}
    T1, T2 = m.fk(q), m2.fk(q)
    for ln in m.links:
        np.testing.assert_allclose(T1[ln], T2[ln], atol=1e-7)
    assert abs(m.total_mass() - m2.total_mass()) < 1e-6


@pytest.mark.parametrize("name", ROBOT_TYPES)
def test_structure(name):
    m = load_urdf(name)
    assert m.root == "base_link"
    assert not m.links["base_link"].has_inertial          # KDL-friendly root
    for ln in SENSOR_LINKS:
        assert ln in m.links, ln
    for lk in m.links.values():
        for v in lk.visuals + lk.collisions:
            assert v.geometry.type in ("box", "cylinder", "sphere")
        if lk.has_inertial:
            I = lk.inertia
            ev = np.linalg.eigvalsh(I)
            assert lk.mass > 0 and np.all(ev > 0)
            # triangle inequality of principal moments (physically realisable)
            assert ev[0] + ev[1] >= ev[2] * (1 - 1e-9)
    for j in m.movable_joints:
        if j.type != "continuous":
            assert j.lower < j.upper and j.velocity > 0 and j.effort > 0
    assert m.agsim["kind"] in ("drone", "tank", "small_4w", "large_4w")
    assert m.agsim["sources"], "every robot documents its sources"


EXPECTED_MASS = {"drone_scout": (1.4, 1.7), "drone_picker": (5.5, 6.5), "small_4w_arm": (65, 80),
                 "tank_arm": (180, 240), "large_4w_platform": (750, 850), "transport_cart": (70, 100)}


@pytest.mark.parametrize("name", ROBOT_TYPES)
def test_spec(name):
    r = make_robot(name, name, 0)
    s = r.spec
    lo, hi = EXPECTED_MASS[name]
    assert lo <= s.mass <= hi
    assert s.name == name
    assert all(k in s.sensor_frames for k in SENSOR_LINKS)
    assert s.n_arms == len(r.arms)
    if "harvest" in s.capabilities:
        assert s.n_arms >= 1 and s.arm_reach > 0.5
        assert len(s.params["arm_mounts"]) == s.n_arms
    if name == "large_4w_platform":
        assert s.n_arms >= 2 and s.payload_capacity >= 500
        assert abs(s.params["min_turn_radius"] - 2.2 / np.tan(0.61)) < 1e-9
    if name == "transport_cart":
        assert s.n_arms == 0 and s.payload_capacity > 0
    assert "fly" in s.capabilities if s.kind == "drone" else "fly" not in s.capabilities
    vis = r.visuals()
    tfs = r.link_transforms()
    assert vis and all(v["link"] in tfs for v in vis)
    for v in vis:
        assert v["origin"].shape == (4, 4) and len(v["color"]) == 4


def test_sensor_frame_optical_convention():
    r = make_robot("small_4w_arm", "a", 0)
    T = r.link_transforms()
    Rl = T["camera_link"][:3, :3]
    Ro = T["camera_color_optical_frame"][:3, :3]
    # optical z axis == link x axis (forward), optical x == -link y (right)
    np.testing.assert_allclose(Ro[:, 2], Rl[:, 0], atol=1e-9)
    np.testing.assert_allclose(Ro[:, 0], -Rl[:, 1], atol=1e-9)


def test_urdf_files_exist():
    for n in ROBOT_TYPES:
        assert os.path.exists(urdf_path(n))
