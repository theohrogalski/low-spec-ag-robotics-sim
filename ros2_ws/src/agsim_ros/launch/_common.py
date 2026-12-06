"""Shared helpers for AgSim launch files (not a launch file itself)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.environ.get("AGSIM_ROOT") or os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
if not os.path.isdir(os.path.join(ROOT, "agsim")):
    ROOT = os.path.expanduser("~/ag_sim")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
VENV_PY = os.path.join(ROOT, ".venv", "bin", "python")
DEFAULT_SCENARIO = os.path.join(ROOT, "configs", "scenarios", "orchard_default.yaml")
FAKE_ROBOTS = [{"id": "drone_0", "kind": "drone", "pose": [0, 0, 3, 0]},
               {"id": "ground_0", "kind": "small_4w", "pose": [0, 2, 0, 0]}]


def python_prefix():
    return (VENV_PY + " ") if os.path.exists(VENV_PY) else ""


def split(s):
    return [x.strip() for x in (s or "").split(",") if x.strip()]


def robot_ids(scenario, overrides, sim_impl, fake_robots):
    if sim_impl == "fake":
        return [r["id"] for r in (json.loads(fake_robots) if fake_robots else FAKE_ROBOTS)]
    from agsim.core.config import load_config
    from agsim.ros.rviz_config import robot_ids_from_cfg
    return robot_ids_from_cfg(load_config(scenario or DEFAULT_SCENARIO, overrides))
