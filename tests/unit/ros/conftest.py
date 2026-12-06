"""ROS team tests. Skipped automatically if ROS 2 / agsim_interfaces are unavailable.
Each test module uses its own ROS_DOMAIN_ID (77..79) to avoid cross-talk with other teams."""
import os

import pytest

os.environ.setdefault("ROS_DOMAIN_ID", "77")
os.environ.setdefault("RCUTILS_LOGGING_MIN_SEVERITY", "WARN")

try:
    from agsim.ros import ros_available
    _OK = ros_available()
except Exception:  # noqa: BLE001
    _OK = False


def pytest_collection_modifyitems(config, items):
    if _OK:
        return
    skip = pytest.mark.skip(reason="ROS 2 (source /opt/ros/jazzy/setup.bash) or agsim_interfaces not built")
    for it in items:
        if "tests/unit/ros" in str(it.fspath):
            it.add_marker(skip)
