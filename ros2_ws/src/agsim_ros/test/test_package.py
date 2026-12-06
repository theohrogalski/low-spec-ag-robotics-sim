"""colcon test for agsim_ros: launch files build a LaunchDescription, node wrappers and the
agsim modules they wrap compile, and the package installs its launch/rviz/config data."""
import importlib.util
import os
import py_compile
from glob import glob

PKG = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
ROOT = os.path.abspath(os.path.join(PKG, "..", "..", ".."))


def _load(path):
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3].replace(".", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_launch_files_generate_descriptions():
    from launch import LaunchDescription
    files = sorted(glob(os.path.join(PKG, "launch", "*.launch.py")))
    assert {os.path.basename(f) for f in files} >= {"sim.launch.py", "distributed.launch.py", "record.launch.py"}
    for f in files:
        ld = _load(f).generate_launch_description()
        assert isinstance(ld, LaunchDescription) and ld.entities, f


def test_sim_launch_defaults_to_real_sim_small_test():
    m = _load(os.path.join(PKG, "launch", "sim.launch.py"))
    assert m.ARGS["sim_impl"] == "real"
    assert m.ARGS["scenario"].endswith("small_test.yaml") and os.path.exists(m.ARGS["scenario"])


def test_sources_compile():
    srcs = glob(os.path.join(PKG, "agsim_ros", "*.py")) + glob(os.path.join(ROOT, "agsim", "ros", "*.py"))
    assert len(srcs) >= 10
    for f in srcs:
        py_compile.compile(f, doraise=True)


def test_data_files_present():
    assert os.path.exists(os.path.join(PKG, "rviz", "agsim.rviz"))
    assert os.path.exists(os.path.join(PKG, "config", "safety.yaml"))
