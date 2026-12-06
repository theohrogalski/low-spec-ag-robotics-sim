"""Imitation-learning dataset format (obs features <-> Command actions).  OWNER: runtime.

Written by the recorder when ``recording.dataset: true`` to
``<run_dir>/dataset/<robot_id>.npz`` with arrays

  ``t``        (T,)        sim time of each brain tick sampled (s)
  ``obs``      (T, D_OBS)  float32, columns ``OBS_FIELDS``
  ``act``      (T, D_ACT)  float32, columns ``ACT_FIELDS``
  ``task_kind``(T,)        int8 index into ``TASK_KINDS`` (-1 none)
  ``images``   (T, H, W, 3) uint8, only if ``record_images`` (camera downsampled
               to ``image_size``, default 64x64, nearest neighbour)
  ``obs_fields``, ``act_fields``, ``task_kinds`` string arrays, ``instruction`` str,
  ``robot_id``, ``robot_kind``, ``brain`` str.

Features (all in the *estimated* world frame, SI units):
  pose_est x,y,z,roll,pitch,yaw | twist_est vx,vy,vz,wx,wy,wz | battery, payload,
  payload_frac | ee_pos (3) | held (0/1) | tool one-hot (open, closed, holding) |
  joint_pos padded/truncated to ``N_JOINTS`` (6) | head task one-hot (TASK_KINDS) |
  head task target minus pose (3) | ``K_FRUIT`` (8) nearest CONFIRMED/ASSIGNED belief
  fruit relative to ee (dx,dy,dz each, zero-padded) + valid mask.
Actions: twist (6) | ee_target valid + xyz (4) | tool one-hot (none, open, close,
  pull, release) | pull_dir (3) | pull_force | twist_torque | target_fruit valid | stop.

``action_to_command`` inverts ``command_to_action`` (target_fruit id is not
encoded; set it from the policy's own association).
"""
from __future__ import annotations

import numpy as np

N_JOINTS = 6
K_FRUIT = 8
TASK_KINDS = ("scout_tree", "harvest_tree_side", "harvest_fruit", "unload", "recharge",
              "transport", "goto")
TOOLS_OBS = ("open", "closed", "holding")
TOOLS_ACT = (None, "open", "close", "pull", "release")

OBS_FIELDS = (
    ["x", "y", "z", "roll", "pitch", "yaw", "vx", "vy", "vz", "wx", "wy", "wz",
     "battery", "payload", "payload_frac", "ee_x", "ee_y", "ee_z", "held"]
    + [f"tool_{s}" for s in TOOLS_OBS]
    + [f"q{i}" for i in range(N_JOINTS)]
    + [f"task_{k}" for k in TASK_KINDS]
    + ["task_dx", "task_dy", "task_dz"]
    + [f"fruit{i}_{c}" for i in range(K_FRUIT) for c in ("dx", "dy", "dz", "valid")]
)
ACT_FIELDS = (
    ["vx", "vy", "vz", "wx", "wy", "wz", "ee_valid", "ee_x", "ee_y", "ee_z"]
    + [f"tool_{s}" for s in ("none", "open", "close", "pull", "release")]
    + ["pull_dx", "pull_dy", "pull_dz", "pull_force", "twist_torque", "target_valid", "stop"]
)
D_OBS, D_ACT = len(OBS_FIELDS), len(ACT_FIELDS)


def obs_features(obs) -> np.ndarray:
    """Flatten an ``Observation`` into a float32 vector (len D_OBS)."""
    f = np.zeros(D_OBS, np.float32)
    p = obs.pose_est
    f[0:6] = (p.x, p.y, p.z, p.roll, p.pitch, p.yaw)
    tw = obs.twist_est
    f[6:12] = (tw.vx, tw.vy, tw.vz, tw.wx, tw.wy, tw.wz)
    cap = max(int(obs.payload_capacity or 0), 1)
    f[12:15] = (obs.battery, obs.payload, obs.payload / cap)
    ee = np.asarray(obs.ee_pos if obs.ee_pos is not None else np.zeros(3), float).ravel()[:3]
    f[15:18] = ee if ee.size == 3 else 0
    f[18] = float(obs.held_fruit >= 0)
    i = 19
    if obs.tool_state in TOOLS_OBS:
        f[i + TOOLS_OBS.index(obs.tool_state)] = 1
    i += len(TOOLS_OBS)
    q = np.asarray(obs.joint_pos if obs.joint_pos is not None else [], float).ravel()[:N_JOINTS]
    f[i:i + q.size] = q
    i += N_JOINTS
    if obs.tasks:
        tk = obs.tasks[0]
        if tk.kind in TASK_KINDS:
            f[i + TASK_KINDS.index(tk.kind)] = 1
        tgt = np.asarray(tk.target, float).ravel()[:3]
        f[i + len(TASK_KINDS): i + len(TASK_KINDS) + 3] = tgt - np.array([p.x, p.y, p.z])
    i += len(TASK_KINDS) + 3
    b = obs.belief
    if b is not None and b.m:
        st = b.status
        ids = np.nonzero((st == 1) | (st == 2))[0]
        if ids.size:
            ref = ee if ee.size == 3 else np.array([p.x, p.y, p.z])
            d = b.est_pos[ids] - ref
            order = np.argsort(np.einsum("ij,ij->i", d, d))[:K_FRUIT]
            for k, j in enumerate(order):
                f[i + 4 * k: i + 4 * k + 4] = (*d[j], 1.0)
    return f


def command_to_action(cmd) -> np.ndarray:
    a = np.zeros(D_ACT, np.float32)
    tw = cmd.twist
    a[0:6] = (tw.vx, tw.vy, tw.vz, tw.wx, tw.wy, tw.wz)
    if cmd.ee_target is not None:
        a[6] = 1
        a[7:10] = np.asarray(cmd.ee_target, float).ravel()[:3]
    a[10 + (TOOLS_ACT.index(cmd.tool) if cmd.tool in TOOLS_ACT else 0)] = 1
    if cmd.pull_dir is not None:
        a[15:18] = np.asarray(cmd.pull_dir, float).ravel()[:3]
    a[18] = cmd.pull_force
    a[19] = cmd.twist_torque
    a[20] = float(cmd.target_fruit >= 0)
    a[21] = float(bool(cmd.stop))
    return a


def action_to_command(a):
    from agsim.core.types import Twist
    from agsim.robots.base import Command
    a = np.asarray(a, float)
    tool = TOOLS_ACT[int(np.argmax(a[10:15]))]
    pd = a[15:18]
    return Command(twist=Twist(*a[0:6]), ee_target=a[7:10].copy() if a[6] > 0.5 else None,
                   tool=tool, pull_dir=pd.copy() if np.any(pd) else None,
                   pull_force=float(a[18]), twist_torque=float(a[19]), stop=bool(a[21] > 0.5))


def task_kind_index(obs) -> int:
    if obs.tasks and obs.tasks[0].kind in TASK_KINDS:
        return TASK_KINDS.index(obs.tasks[0].kind)
    return -1


def downsample_image(img: np.ndarray, size: int = 64) -> np.ndarray:
    """Nearest-neighbour resize of an (H,W,3) uint8 image to (size,size,3)."""
    img = np.asarray(img)
    h, w = img.shape[:2]
    ys = (np.arange(size) * h // size).clip(0, h - 1)
    xs = (np.arange(size) * w // size).clip(0, w - 1)
    return img[ys][:, xs].astype(np.uint8)
