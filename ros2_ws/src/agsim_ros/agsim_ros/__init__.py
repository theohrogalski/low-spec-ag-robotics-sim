"""Thin ROS entry points; the implementation lives in the ``agsim`` python package
(agsim/ros/*). Makes the repo importable when run with the system python."""
import os
import sys


def repo_root() -> str:
    env = os.environ.get("AGSIM_ROOT")
    if env:
        return env
    # symlink-install: this file resolves into <repo>/ros2_ws/src/agsim_ros/agsim_ros/
    here = os.path.dirname(os.path.realpath(__file__))
    cand = os.path.abspath(os.path.join(here, "..", "..", "..", ".."))
    if os.path.isdir(os.path.join(cand, "agsim")):
        return cand
    return os.path.expanduser("~/ag_sim")


def ensure_agsim_path() -> None:
    try:
        import agsim  # noqa: F401
    except ImportError:
        sys.path.insert(0, repo_root())
