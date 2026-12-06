"""Robot factory. OWNER: robots team.

    robot = make_robot("small_4w_arm", "harvester_0", 0, {"pose": (0, 0, 0, 0, 0, 0)})

``cfg`` keys (all optional): ``pose`` (x, y, z, roll, pitch, yaw) initial pose,
``params`` dict overriding any URDF ``<agsim><param>`` (e.g. ``{"drag_cda": 0}``),
``payload_capacity`` int, ``capabilities`` extra capability strings, ``urdf``
alternative URDF name/path. Equivalent to
``agsim.core.registry.build("robot", {"type": type_name, **cfg}, robot_id=..., index=...)``.
"""
from __future__ import annotations

from agsim.core.registry import lookup

ROBOT_TYPES = ("drone_scout", "drone_picker", "small_4w_arm", "tank_arm", "large_4w_platform", "transport_cart")


def make_robot(type_name: str, robot_id: str, index: int, cfg: dict | None = None):
    import agsim.robots  # noqa: F401  (registration)
    cls = lookup("robot", type_name)
    c = dict(cfg or {})
    c.setdefault("type", type_name)
    return cls(cfg=c, robot_id=robot_id, index=index)
