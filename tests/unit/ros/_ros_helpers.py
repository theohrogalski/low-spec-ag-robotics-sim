"""Helpers for ROS live tests: run a python snippet in a subprocess with a given ROS_DOMAIN_ID."""
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def ros_env(domain: int) -> dict:
    env = dict(os.environ)
    env["ROS_DOMAIN_ID"] = str(domain)
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("RCUTILS_LOGGING_MIN_SEVERITY", "WARN")
    return env


def spawn_py(code: str, domain: int) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", code], env=ros_env(domain), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, cwd=ROOT)


def result(p: subprocess.Popen, timeout: float = 30) -> dict:
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        out, err = p.communicate()
        raise AssertionError(f"subprocess timeout; stderr:\n{err[-3000:]}")
    lines = [ln for ln in out.splitlines() if ln.startswith("{")]
    assert lines, f"no JSON from subprocess (rc={p.returncode}); stderr:\n{err[-3000:]}"
    return json.loads(lines[-1])


def kill(p):
    if p is not None and p.poll() is None:
        p.terminate()
        try:
            p.wait(5)
        except subprocess.TimeoutExpired:
            p.kill()
