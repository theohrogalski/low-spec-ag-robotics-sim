"""Generate an rviz2 config with one RobotModel per robot namespace (ids known only at runtime)."""
from __future__ import annotations

import os

import yaml

_BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                     "ros2_ws", "src", "agsim_ros", "rviz", "agsim.rviz")


def _robot_model(rid: str) -> dict:
    return {"Class": "rviz_default_plugins/RobotModel", "Enabled": True, "Name": f"{rid}",
            "Description Source": "Topic",
            "Description Topic": {"Value": f"/{rid}/robot_description", "Depth": 1,
                                  "Durability Policy": "Transient Local", "History Policy": "Keep Last",
                                  "Reliability Policy": "Reliable"},
            "TF Prefix": rid, "Visual Enabled": True, "Collision Enabled": False, "Alpha": 1}


def _cloud(rid: str) -> dict:
    return {"Class": "rviz_default_plugins/PointCloud2", "Enabled": True, "Name": f"{rid} points",
            "Topic": {"Value": f"/{rid}/points", "Depth": 5, "Reliability Policy": "Best Effort",
                      "Durability Policy": "Volatile", "History Policy": "Keep Last"},
            "Size (m)": 0.03, "Style": "Points", "Size (Pixels)": 2, "Color Transformer": "AxisColor",
            "Decay Time": 0}


def build_config(robot_ids: list[str], base_path: str = _BASE) -> dict:
    with open(base_path) as f:
        cfg = yaml.safe_load(f)
    displays = cfg["Visualization Manager"]["Displays"]
    displays[:] = [d for d in displays if d.get("Class") != "rviz_default_plugins/RobotModel"]
    for rid in robot_ids:
        displays.append(_robot_model(rid))
        displays.append(_cloud(rid))
    return cfg


def write_rviz(path: str, robot_ids: list[str], base_path: str = _BASE) -> str:
    cfg = build_config(robot_ids, base_path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return path


def robot_ids_from_cfg(cfg: dict) -> list[str]:
    """Robot ids the runtime Simulation will create (fleet entries name_i)."""
    try:
        from agsim.core.sim import robot_ids  # if the runtime team exposes it
        return list(robot_ids(cfg))
    except Exception:  # noqa: BLE001
        pass
    out = []
    for e in cfg.get("fleet", []) or []:
        for i in range(int(e.get("count", 1))):
            out.append(f"{e.get('name', e.get('robot'))}_{i}")
    return out
