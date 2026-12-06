"""Build the AgSim native library (C++17, plain C ABI) into agsim/native/build/.

    python -m agsim.native.build [--force]

Uses ``$CXX`` (default g++/clang++) directly: -O3 -march=native -fopenmp
-ffp-contract=off (no fast-math: results must match the numpy oracle).
Falls back to no -march=native / no OpenMP if the compiler rejects them.
The build is atomic (temp file + rename) so concurrent processes are safe.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "raycast.cpp"
BUILD_DIR = HERE / "build"
LIB = BUILD_DIR / ("agsim_raycast.dll" if os.name == "nt" else "libagsim_raycast.so")


class NativeBuildError(ImportError):
    """No C++ compiler or the compile failed (ImportError so callers fall back)."""


def find_compiler() -> str | None:
    for c in (os.environ.get("CXX"), "g++", "clang++", "c++"):
        if c and shutil.which(c):
            return shutil.which(c)
    return None


def needs_build() -> bool:
    return not LIB.exists() or LIB.stat().st_mtime < SRC.stat().st_mtime


def build(force: bool = False, verbose: bool = False) -> Path:
    if not force and not needs_build():
        return LIB
    cxx = find_compiler()
    if cxx is None:
        raise NativeBuildError(
            "agsim native backend: no C++ compiler found (set $CXX or install g++: "
            "`sudo apt install g++`). The numba/numpy ray casters still work.")
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    base = [cxx, "-std=c++17", "-O3", "-ffp-contract=off", "-fno-fast-math",
            "-shared", "-fPIC", str(SRC)]
    attempts = [["-march=native", "-fopenmp"], ["-fopenmp"], ["-march=native"], []]
    err = ""
    for extra in attempts:
        fd, tmp = tempfile.mkstemp(suffix=".so", dir=BUILD_DIR)
        os.close(fd)
        cmd = base + extra + ["-o", tmp]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            os.replace(tmp, LIB)
            if verbose:
                print("built", LIB, "with", " ".join(cmd))
            return LIB
        os.unlink(tmp)
        err = r.stderr
    raise NativeBuildError(f"agsim native backend: compile failed:\n{err[-2000:]}")


if __name__ == "__main__":
    build(force="--force" in sys.argv, verbose=True)
