"""Environment contract. OWNER: world team.

An Environment owns:
  * static scene geometry (terrain, trunks, branches, foliage clusters,
    infrastructure) expressed as a small set of analytic primitives
    so that sensors can ray-cast it fast and the GUI can instance it;
  * the fruit field (structure-of-arrays, possibly tens of thousands);
  * fruit / branch dynamics and the physics of pick attempts.

New environments (vineyard, greenhouse strawberry, citrus grove ...) subclass
``Environment`` and register with ``@register("environment", "<name>")``.

Difficulty model (after S. Vougioukas, UC Davis, e.g. "Agricultural Robotics",
Annu. Rev. Control Robot. Auton. Syst. 2019, and harvest-robot studies):
  * Occlusion: large fraction of fruit partially/fully hidden by leaves and
    branches -> per-fruit visibility depends on viewpoint (ray cast to
    foliage + branch primitives), not a constant.
  * Clustering: fruits grow in clusters; neighbours block approach and can be
    knocked off (dropped) when a neighbour is pulled.
  * Obstructed approach: rigid branches above a diameter threshold block the
    end-effector path; thin twigs/leaves are pushable but deflect the fruit.
  * Compliance: fruit hangs on a peduncle (pendulum) from a compliant branch;
    contact / wind make it swing, so the target moves during approach.
  * Detachment: requires the correct mode (pull along stem axis, bend,
    twist). Separation force distribution is per-cultivar; ripeness lowers it.
    Wrong-direction pulls deflect the branch instead of detaching.
  * Damage: bruising from impact velocity / drop height / grip force.
  * Variability: fruit size, height distribution (canopy architecture:
    standard vase, V-trellis, planar fruiting wall), illumination.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


# ----------------------------------------------------------------- geometry
@dataclass
class SceneGeometry:
    """Analytic primitives in world frame. All arrays float32 for speed.

    spheres  : foliage clusters / leaves   centers (S,3), radii (S,),
               density (S,) in [0,1] = probability a ray through the sphere
               centre is blocked (semi-transparent canopy), kind (S,) int8
    capsules : branches & trunks           p0 (C,3), p1 (C,3), radius (C,),
               rigid (C,) bool  (True => end effector cannot push through)
    boxes    : axis-aligned obstacles (bins, posts, buildings) lo (B,3) hi (B,3)
    ground   : terrain_height(x, y) from Environment; flat or heightmap.
    Each primitive has an owner id (tree id, -1 for infrastructure).
    """
    sphere_center: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    sphere_radius: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.float32))
    sphere_density: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.float32))
    sphere_owner: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.int32))
    capsule_p0: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    capsule_p1: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    capsule_radius: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.float32))
    capsule_rigid: np.ndarray = field(default_factory=lambda: np.zeros((0,), bool))
    capsule_owner: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.int32))
    box_lo: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    box_hi: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    version: int = 0   # bump when geometry changes (e.g. branch deflection) so caches invalidate


# ----------------------------------------------------------------- fruit
@dataclass
class FruitField:
    """Structure-of-arrays for all fruit. N fruits. Index == fruit id.

    pos        (N,3) float64 current centre position (world)
    vel        (N,3) float64
    anchor     (N,3) float64 peduncle attachment point on branch (moves with branch)
    stem_len   (N,)  peduncle length (m)
    radius     (N,)  fruit radius (m)
    mass       (N,)  kg
    ripeness   (N,)  0..1 (colour/firmness proxy; detector & detachment depend on it)
    detach_force (N,) N  tensile separation force along stem axis
    bend_factor (N,) multiplier: force needed when pulling at 90 deg to stem
                     relative to axial (typically < 1: bending detaches easier)
    state      (N,)  int8 FruitState
    tree_id    (N,)  int32
    cluster_id (N,)  int32 (-1 if singleton)
    bruise     (N,)  accumulated damage 0..1 (>= damage_threshold -> DAMAGED)
    holder     (N,)  int32 index of robot holding it, -1 if none
    branch_id  (N,)  int32 index into SceneGeometry capsules it hangs from
    """
    pos: np.ndarray
    vel: np.ndarray
    anchor: np.ndarray
    stem_len: np.ndarray
    radius: np.ndarray
    mass: np.ndarray
    ripeness: np.ndarray
    detach_force: np.ndarray
    bend_factor: np.ndarray
    state: np.ndarray
    tree_id: np.ndarray
    cluster_id: np.ndarray
    bruise: np.ndarray
    holder: np.ndarray
    branch_id: np.ndarray

    @property
    def n(self) -> int:
        return int(self.pos.shape[0])


# ----------------------------------------------------------------- interaction
@dataclass
class PickRequest:
    """One manipulation step on a fruit, issued by a robot's end effector.

    Called every physics tick while an end effector is engaged with a fruit.
    phase: 'approach' (ee moving toward fruit, contact checked),
           'grasp'    (close gripper / suction at ee_pos),
           'detach'   (apply pull force / twist),
           'release'  (open gripper; at bin -> IN_BIN, elsewhere -> DROPPED)
    """
    robot_id: str
    robot_index: int
    fruit_id: int
    phase: str
    ee_pos: np.ndarray                    # end-effector tip, world
    ee_vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    pull_dir: np.ndarray | None = None    # unit vector, world (detach)
    pull_force: float = 0.0               # N (detach)
    twist_torque: float = 0.0             # N*m about pull_dir (detach)
    tool: str = "gripper"                 # 'gripper' | 'suction' | 'vacuum_tube'
    grip_force: float = 10.0              # N (affects bruising)
    approach_path: np.ndarray | None = None  # (K,3) polyline used for obstruction test
    at_bin: bool = False                  # release phase: is ee over a bin/tube?


@dataclass
class PickOutcome:
    ok: bool                       # phase succeeded this tick
    status: str                    # 'moving'|'contact'|'grasped'|'detached'|'slipped'
                                   # |'blocked'|'out_of_reach'|'binned'|'dropped'|'missed'
    fruit_pos: np.ndarray | None = None
    blocked_by: int = -1           # capsule index if blocked by rigid branch
    knocked_off: list[int] = field(default_factory=list)  # neighbour fruits dropped
    applied_force: float = 0.0
    bruise_added: float = 0.0
    detail: str = ""


# ----------------------------------------------------------------- environment
class Environment(ABC):
    name: str = "base"

    def __init__(self, cfg: dict, rng_hub=None):
        self.cfg = cfg
        self.rng_hub = rng_hub
        self.t = 0.0
        self.geometry = SceneGeometry()
        self.fruits: FruitField | None = None
        self.events: list[dict] = []   # appended {t, type, fruit_id, robot_id, ...}; sim drains

    # --- lifecycle
    @abstractmethod
    def reset(self, seed: int) -> None:
        """(Re)generate the world deterministically from seed."""

    @abstractmethod
    def step(self, dt: float) -> None:
        """Advance fruit / branch / wind dynamics by dt. Must be cheap when
        nothing is being touched (sleeping fruits)."""

    # --- queries
    @abstractmethod
    def bounds(self) -> tuple[float, float, float, float]:
        """(xmin, xmax, ymin, ymax) of the drivable / flyable area."""

    def terrain_height(self, x, y):
        """Ground z at (x, y); vectorised. Default flat."""
        return np.zeros_like(np.asarray(x, dtype=np.float64))

    def wind_at(self, p: np.ndarray, t: float) -> np.ndarray:
        """Wind velocity (3,) m/s at point p; drones and fruit sway use it."""
        return np.zeros(3)

    @abstractmethod
    def lanes(self) -> list[dict]:
        """Drivable row lanes for ground robots:
        [{'id': int, 'p0': (x,y), 'p1': (x,y), 'width': m, 'trees_left': [ids], 'trees_right': [ids]}]"""

    @abstractmethod
    def trees(self) -> list[dict]:
        """[{'id', 'pos': (x,y,z_base), 'height', 'canopy_radius', 'row', 'architecture'}]"""

    def bins(self) -> list[dict]:
        """Collection bins / unload stations [{'id', 'pos': (x,y,z), 'capacity', 'count'}]"""
        return []

    def charging_stations(self) -> list[dict]:
        return []

    @abstractmethod
    def fruit_visibility(self, eye: np.ndarray, fruit_ids: np.ndarray,
                         n_samples: int = 8) -> np.ndarray:
        """Fraction (0..1) of each fruit's silhouette visible from ``eye``,
        accounting for foliage (stochastic density) and branches. Vectorised;
        sensors call this for the fruits inside their frustum."""

    @abstractmethod
    def interact(self, req: PickRequest) -> PickOutcome:
        """Apply one end-effector interaction tick. Updates fruit state,
        branch deflection, neighbour knock-off, bruising; appends events."""

    def fruits_near(self, p: np.ndarray, radius: float) -> np.ndarray:
        """Indices of fruits ON_TREE within radius of p (spatial hash)."""
        f = self.fruits
        d2 = np.sum((f.pos - p) ** 2, axis=1)
        return np.nonzero((d2 < radius * radius) & (f.state == 0))[0]

    # --- metrics helpers
    def harvest_summary(self) -> dict:
        from agsim.core.types import FruitState as S
        st = self.fruits.state
        return {
            "total": int(st.size),
            "on_tree": int((st == S.ON_TREE).sum()),
            "in_bin": int((st == S.IN_BIN).sum()),
            "dropped": int((st == S.DROPPED).sum()),
            "damaged": int((st == S.DAMAGED).sum()),
            "held": int(((st == S.GRASPED) | (st == S.DETACHED_HELD)).sum()),
        }
