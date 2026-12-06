"""Robots: URDF models, dynamics, manipulators, factory. OWNER: robots team.

Importing this package registers robot types ``drone_scout``, ``drone_picker``,
``small_4w_arm``, ``tank_arm``, ``large_4w_platform``, ``transport_cart``.
"""
from agsim.robots import drone, ground  # noqa: F401  (registration side effects)
from agsim.robots.factory import ROBOT_TYPES, make_robot  # noqa: F401
from agsim.robots.manipulator import SerialArm  # noqa: F401
from agsim.robots.urdf_model import URDFModel, load_urdf  # noqa: F401
from agsim.robots.urdf_robot import URDFRobot  # noqa: F401
