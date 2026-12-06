"""rviz config generation + launch files parse (no processes started)."""
import importlib.util
import os

import pytest
import yaml

from ._ros_helpers import ROOT

pytestmark = pytest.mark.ros
LAUNCH = os.path.join(ROOT, "ros2_ws", "src", "agsim_ros", "launch")


def test_rviz_config_has_robot_models(tmp_path):
    from agsim.ros.rviz_config import write_rviz
    p = write_rviz(str(tmp_path / "a.rviz"), ["scout_0", "harvester_1"])
    cfg = yaml.safe_load(open(p))
    d = cfg["Visualization Manager"]["Displays"]
    models = [x for x in d if x["Class"] == "rviz_default_plugins/RobotModel"]
    assert [m["TF Prefix"] for m in models] == ["scout_0", "harvester_1"]
    assert models[0]["Description Topic"]["Value"] == "/scout_0/robot_description"
    assert models[0]["Description Topic"]["Durability Policy"] == "Transient Local"
    classes = {x["Class"] for x in d}
    assert {"rviz_default_plugins/TF", "rviz_default_plugins/MarkerArray",
            "rviz_default_plugins/PointCloud2"} <= classes
    topics = {x.get("Topic", {}).get("Value") for x in d}
    assert {"/viz/belief", "/viz/tasks", "/viz/detections", "/scout_0/points"} <= topics
    assert cfg["Visualization Manager"]["Global Options"]["Fixed Frame"] == "map"


def test_robot_ids_from_cfg_matches_runtime_convention():
    from agsim.core.config import load_config
    from agsim.ros.rviz_config import robot_ids_from_cfg
    cfg = load_config(os.path.join(ROOT, "configs", "scenarios", "orchard_default.yaml"))
    ids = robot_ids_from_cfg(cfg)
    assert len(ids) == sum(e["count"] for e in cfg["fleet"]) and ids[0] == "scout_0"


@pytest.mark.parametrize("name", ["sim.launch.py", "distributed.launch.py", "record.launch.py"])
def test_launch_file_loads(name):
    spec = importlib.util.spec_from_file_location(name.replace(".", "_"), os.path.join(LAUNCH, name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ld = mod.generate_launch_description()
    args = [a.name for a in ld.get_launch_arguments()]
    assert args, name
    if name == "sim.launch.py":
        assert {"scenario", "rviz", "safety", "record", "external_brains", "sim_impl"} <= set(args)
