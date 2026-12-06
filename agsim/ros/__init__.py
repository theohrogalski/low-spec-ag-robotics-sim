"""ROS 2 bridge for AgSim (OWNER: ros team).

* ``agsim.ros.convert``  dataclass <-> ROS message converters
* ``agsim.ros.bus``      ``RosBus`` (registered as bus "ros")
* ``agsim.ros.remote_brain``  ``RemoteBrain`` proxy (brain "ros_remote") for brains
  running in another ROS node (``agsim_ros brain_node``)
* ``agsim.ros.topics``   topic -> type map

Requires ``source /opt/ros/jazzy/setup.bash``. The custom interfaces
(``agsim_interfaces``) are found either through a sourced
``ros2_ws/install/setup.bash`` or, as a fallback, directly from the
workspace install tree (``ensure_interfaces()``), so plain ``pytest`` works
after ``colcon build`` without sourcing the overlay.
"""
from __future__ import annotations

import ctypes
import glob
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WS_INSTALL = os.environ.get("AGSIM_ROS_WS_INSTALL", os.path.join(_ROOT, "ros2_ws", "install"))


def ensure_interfaces() -> None:
    """Make ``agsim_interfaces`` importable even if the overlay isn't sourced."""
    try:
        import agsim_interfaces.msg  # noqa: F401
        return
    except ImportError:
        pass
    pkg = os.path.join(WS_INSTALL, "agsim_interfaces")
    sp = glob.glob(os.path.join(pkg, "lib", "python3*", "site-packages"))
    if not sp:
        raise ImportError(
            "agsim_interfaces not built: cd ros2_ws && colcon build --symlink-install")
    # typesupport .so files link against these; LD_LIBRARY_PATH can't change at runtime,
    # so preload them globally.
    libdir = os.path.join(pkg, "lib")
    order = ["rosidl_generator_c", "rosidl_typesupport_c", "rosidl_typesupport_fastrtps_c",
             "rosidl_typesupport_introspection_c", "rosidl_generator_py"]
    for key in order:
        for lib in sorted(glob.glob(os.path.join(libdir, f"libagsim_interfaces__{key}.so"))):
            try:
                ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass
    sys.path.insert(0, sp[0])
    share = os.path.join(pkg, "share")
    os.environ["AMENT_PREFIX_PATH"] = pkg + os.pathsep + os.environ.get("AMENT_PREFIX_PATH", "")
    del share
    import agsim_interfaces.msg  # noqa: F401,E402


def ros_available() -> bool:
    try:
        import rclpy  # noqa: F401
        ensure_interfaces()
        return True
    except Exception:
        return False
