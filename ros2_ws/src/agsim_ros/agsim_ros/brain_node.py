import sys

from agsim_ros import ensure_agsim_path


def main():
    ensure_agsim_path()
    from agsim.ros.brain_node import main as _main
    return _main(sys.argv)
