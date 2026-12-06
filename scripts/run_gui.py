#!/usr/bin/env python
"""Launch the AgSim GUI (same as the `agsim-gui` entry point).

    python scripts/run_gui.py                    # demo scene
    python scripts/run_gui.py --cfg configs/scenarios/orchard_default.yaml
    python scripts/run_gui.py --screenshot docs/screenshots/x.png --frames 20
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agsim.gui.app import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
