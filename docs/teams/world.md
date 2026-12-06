# World team — `agsim.world.orchard` (environment `"orchard"`)

## What it is
`OrchardEnv(Environment)` in `agsim/world/orchard/env.py`: procedural orchard,
cheap fruit and branch dynamics, pick physics, and visibility. It is registered
as environment `"orchard"`. The lazy registry provider `agsim.world.orchard`
imports it.

| file | content |
|---|---|
| `crops.py` | crop presets `apple`, `peach`, `pear`, `citrus` (size, density, stem, detachment, bend and twist factors, ripeness Beta, bruise parameters) |
| `generator.py` | rows, trees (`standard`, `v_trellis`, `fruiting_wall`, `mixed`), trellis posts and wires, fruit and clusters, lanes, bins, chargers, branch nodes (stiffness and mass) |
| `kernels.py` | numba (`cache=True`) kernels: wind, exact damped-oscillator branch step, spherical-pendulum fruit step, segment–capsule distance |
| `wind.py` | `WindField` (mean + coherent gusts), `FixedPointWind` (fast evaluation at branch tips), `Terrain` |
| `spatial.py` | `GridHash` (CSR uniform grid) for `fruits_near` |
| `visibility.py` | `Visibility`: per-tree-group culled silhouette ray casting |

## Public API (beyond the `Environment` contract)
* `OrchardEnv(cfg, rng_hub)`. `cfg` can be either the `environment` section or the
  full scenario dict, in which case `environment` and `compute.raycaster` are read
  from it. `reset(seed)` regenerates deterministically. It uses the streams
  `RNGHub(seed).get("world")` for generation, `"world_wind"` for wind and
  `"world_pick"` for pick randomness.
* Standard methods: `step(dt)`, `bounds()`, `terrain_height(x, y)`,
  `wind_at(p, t=None)` (p may be (3,) or (M,3)), `lanes()`, `trees()`, `bins()`
  (where `count` is updated when fruit is binned), `charging_stations()`,
  `fruits_near(p, r)`, `fruit_visibility(eye, ids, n_samples)`, `interact(req)`
  and `harvest_summary()`.
* Extras:
  * `stem_axis(fid)`: the unit vector from the anchor to the fruit.
  * `required_pull_force(fid, pull_dir)`: the analytic detachment force in N.
  * `grasp_probability(fid, ee_pos, ee_vel, tool)`: returns `(p, err, vrel, touching_ids)`.
  * `branch_displacement()`: (C,3), for GUI sway.
  * `capsule_kind`: 0 trunk, 1 leader, 2 scaffold, 3 secondary or fruiting branch, 4 twig, 5 trellis.
  * `twist_arm`: per-fruit array.
  * `n_awake`.
  * Module functions `detach_load_ratio`, `detach_threshold_force`, `bruise_from_volume`.
* `interact` phases: `approach`, `grasp`, `detach` and `release` (contract), plus an
  optional `hold`/`carry`, which only moves a held fruit with the ee. **Any** phase
  on a held fruit moves it to `ee_pos + grip offset` and applies grip bruising.
* Events (`env.events`, all with `t`, `type`, `fruit_id` and `robot_id`):
  `contact`, `bumped`, `blocked`, `out_of_reach`, `grasped`, `grasp_failed`,
  `branch_deflected`, `detached`, `slipped`, `knocked_off`, `dropped`,
  `ground_impact`, `binned`, `damaged`, `bruised`, `released_on_tree`. Each event
  also carries fields specific to its type.

## Config (environment section; defaults)
`rows 6, trees_per_row 16, row_spacing 3.6, tree_spacing 1.2, architecture v_trellis,
crop apple, crop_overrides {}, fruits_per_tree [60,140], cluster_prob 0.45 (probability
that a fruiting site carries a 2–5 cluster, sizes weighted .45/.3/.15/.1),
foliage_density 0.75, leaf_extinction 1.0 /m, wind {mean_speed 2, gust_std 1,
direction_deg 30}, terrain {roughness 0.03}, headland 8, bins_per_headland 3,
bin_capacity ≈ 400 kg/fruit mass, rigid_branch_radius 0.0075 m, damage_threshold 0.5,
standard_height 3.5, trellis_height 3.2, wall_height 3.0, raycaster (else compute.raycaster
else numpy), physics {fruit_zeta .08, branch_zeta .1, wake_accel 2 m/s², sleep_after .5 s,
h_max .004 s, reach_tol .12 m, knock_coeff .08, onboard_drop_height .12 m}`.

## Models
**Layout.** Rows run along +x. Row j sits at y = j·row_spacing, and tree i at
x = i·tree_spacing (with jitter), on a smooth random terrain (a sum of 12 sinusoids
normalised to the RMS roughness). There are rows+1 lanes at y = (k−½)·row_spacing,
including the two outer alleys. `trees_left` is row k and `trees_right` is row k−1,
both relative to +x travel. Bins are 1.2×1.2×0.6 m boxes in each headland, aligned
with rows rather than lanes. There is one charger per headland.

**Trees.** Branches are capsules, foliage is spheres, and fruit is spheres.
* `standard`: central leader about 3.5 m tall. It has 6–8 phyllotactic scaffolds
  at 55–72° that droop at the tip, then secondaries, then twigs and spurs. It forms
  a 3-D canopy with fruit throughout the volume.
* `v_trellis`: a bi-axis tree with two planar arms leaning ±12–25° into the alleys
  (the angle is limited by row spacing), short fruiting branches along the row,
  trellis posts and three wires per side.
* `fruiting_wall` (SNAP-like): a single vertical leader with 0.15–0.3 m fruiting
  branches on both faces, a canopy about 0.3–0.4 m thick, and posts plus wires.
* `mixed`: architectures cycle by row.

Capsules with r ≥ 7.5 mm, plus all trellis parts, are **rigid**. Twigs
(r 3–5 mm) are pushable.

**Fruit placement.** Bearing sites are twigs, secondaries and outer scaffolds,
chosen with length weighting. Fruit hang straight down at L = stem + radius below
an anchor on the underside of the branch. Clusters form a touching ring of 2–5
fruit. Overlapping fruit are rejected. Ripeness follows Beta(a,b) plus a small
height trend. Detachment force follows a lognormal(mean, cv) scaled by
(1 + slope·(0.5 − ripeness)), so riper fruit separate more easily.

**Foliage.** Each sphere's density is 1 − exp(−k·2r), with
k = leaf_extinction·foliage_density. The raycaster applies Beer–Lambert to it.
`foliage_density` never touches the RNG, so primitives and fruit are identical
across densities and occlusion is exactly monotone.

**Branches.** Every fruit-bearing capsule gets a 3-D damped spring-mass tip node.
* Stiffness: the Euler–Bernoulli cantilever value 3EI/L³ (E = 4 GPa, green wood),
  in series with the parent's stiffness at the attachment point, clipped to
  40–2·10⁴ N/m.
* Mass: 0.24·branch mass + leaves + Σ φ²·fruit mass.
* Damping ratio: 0.1.
* Integration: the exact discrete propagator for constant force over a step,
  which is unconditionally stable for any dt.
* Forcing: leaf drag ½ρC_dA|w|w, sheltered by 0.6, plus pull forces.

The anchor moves by φ·tip displacement, where φ = ξ²(3−ξ)/2 is the tip-load
cantilever shape. The effective stiffness at the anchor is k/φ².

**Wind.** Mean plus 8 travelling gust modes with wavelengths of 4–40 m, advected by
the mean wind (frozen turbulence) so that gusts are spatially coherent. Horizontal
component std = gust_std and vertical std = 0.3·gust_std. Evaluation at branch tips
uses precomputed sin/cos of the spatial phases, so it needs only K trig calls per
step.

**Fruit.** Each fruit is a damped spherical pendulum: a point mass at L on a rigid
peduncle, damping 2ζ√(g/L_median), and fruit drag ½ρ·0.47·πr²·|w−v|(w−v). It is
integrated with a Störmer–Verlet step on S² (half kick, exact Rodrigues rotation of
u by ω·h, half kick) with substeps h ≤ 4 ms. The anchor's acceleration enters as a
pseudo-force.

**Sleep/wake.** Sleeping fruit follow their anchor rigidly and hang straight down.
The quasi-static wind tilt is < 1°, so it is neglected. A fruit wakes on:
* tool contact or a push,
* twigs or leaves along the approach path,
* a failed grasp, slip or release,
* a neighbour detaching (branch recoil),
* anchor acceleration > 2 m/s² (strong gust or jerk).

It sleeps again after 0.5 s within 0.03 rad of vertical at |ω| < 0.05 rad/s.

**Pick physics.** These rules encode Vougioukas's harvesting difficulties.
* `approach`: the approach_path (default: the straight segment ee→fruit, checked
  once per (robot, fruit, path)) is tested against **rigid** capsules inflated by
  the tool clearance (gripper 2 cm, suction 1.5 cm, tube 3 cm). The last ½r is
  excluded and so is the fruit's own bearing branch. A hit returns `blocked` with
  `blocked_by` set to the capsule index.
  * If the path ends more than reach_tol + r from the fruit, the result is `out_of_reach`.
  * Twigs crossed within 0.4 m and leaf spheres crossed near the fruit give the fruit
    a random angular kick of 0.8 rad/s per twig plus 0.4·Σ density for leaves. The
    fruit moves, but nothing is blocked.
  * The open tool, a sphere of finger radius, pushes overlapping neighbours
    geometrically on their pendulum sphere. Hits faster than 0.6 m/s can knock them off.
  * Bumping the target faster than 0.3 m/s kicks it.
  * The result is `contact` when within r + 2 cm, else `moving`.
* `grasp`: p = exp(−½(e/(c·r))²) · exp(−½(v_rel/v_c)²) · (1−pen)^n_touching.

  | tool | c | v_c (m/s) | pen |
  |---|---|---|---|
  | gripper | 0.7 | 0.35 | 0.12 |
  | suction | 0.4 | 0.25 | 0.04 |
  | tube | 0.6 | 0.30 | 0.06 |

  Here e is the ee–fruit centre error and v_rel the speed relative to the fruit, so
  a swinging fruit is harder to grasp.
  * Hold capacity is 2.0·grip_force for the gripper (friction plus form closure).
    For suction it is 45 N·seal and for the tube 60 N·seal, where
    seal = exp(−½(e/0.5r)²) ∈ [0.3, 1].
  * Gripper closing knocks off each touching neighbour with probability 0.04.
  * Impact bruising uses ½m·v_rel².
  * On success the branch node becomes quasi-static (constrained).
* `detach`: the load T is the commanded pull_force·pull_dir. If the ee has dragged
  the fruit beyond the stem length, the tether tension k_a·δ_anchor is used when larger.
  * The load is limited by the hold H, and twist is limited by H·r/2.
  * Against the stem axis captured at grasp (−z for a resting fruit), the load ratio is
    **g = F_ax⁺/F + F_bend/(bend·F) + |τ|/(twist_arm·F)**. The fruit detaches if g ≥ 1.
  * The analytic boundary for a pure pull at angle a is
    F*(a) = 1/(max(cos a,0)/F + sin a/(bend·F)), which is infinite for a pure push.
  * If g < 1 but |T| > H the result is `slipped`: the fruit returns to ON_TREE and swings.
  * Otherwise the result is `grasped` with ok = False. The branch is deflected
    quasi-statically by T/k_a and `fruit_pos` gives the equilibrium position the
    fruit is dragged to.
  * When the fruit detaches, the branch recoils and its fruit wake. Cluster or branch
    neighbours are knocked off with probability
    min(.8, knock_coeff·load/F_j·prox), where prox is 1 when touching, 0.4 for the
    same cluster and 0.25 for the same branch. Knocked-off fruit become DROPPED and fall.
* `release`:
  * At a bin (ee within the bin footprint + 0.3 m): drop height = fruit bottom − fill
    surface, and the surface factor is 0.35.
  * `at_bin` with no bin nearby (onboard bin or tube): h = 0.12 m (0.1 m for the tube).
  * Bruise volume V += sens·(0.7 + 0.6·ripeness)·c_J·max(0, E·surface − E0), where
    E = mgh + ½mv².
  * Bruise index = equivalent diameter / 25 mm, with D = (12V/π)^⅓. The default
    threshold 0.5 ≈ 12.5 mm, roughly the ½-inch bruise allowance of US apple grades.
  * bruise ≥ threshold gives DAMAGED, otherwise IN_BIN. The bin count is incremented.
  * Releasing away from a bin gives DROPPED. The fruit falls ballistically and bruises
    on the ground (surface factor 0.7).
  * Releasing a still-attached fruit returns it to the tree.
* **Grip bruising**: dV/dt = 0.05·sens·(F_grip/F_safe − 1)⁺ cm³/s while held.

**Visibility.** For each fruit, n samples are placed on the 0.9r disc facing the eye
(golden-angle spiral with a per-fruit rotation). Rays stop just before the fruit's own
sphere and use deterministic R2-sequence uniforms. Occluders are foliage, branches,
boxes and other fruit that are on a tree or held. Requested fruit are grouped by tree.
* **numpy backend**: primitives whose bounding sphere lies within (radius + group
  radius) of the eye→centroid segment are culled. This is conservative.
* **Accelerated backends**: they receive the full static geometry, because they cache
  a grid per geometry object and their cache holds 4 entries. Only the fruit
  occluders are culled.

> Note: the raycaster's foliage uniform u_ij hashes the sphere index j, so a culled
> sub-scene gives a different but statistically identical foliage realisation.
> Without foliage the culled and full results are exactly identical (tested).

## Sources (representative magnitudes; compiled from the literature as recalled, so verify before quantitative claims)
* S. G. Vougioukas, "Agricultural Robotics", *Annu. Rev. Control Robot. Auton. Syst.* 2:365–392 (2019): occlusion, clusters, obstruction, compliance and detachment as the core harvesting difficulties.
* C. W. Bac, E. J. van Henten, J. Hemming, Y. Edan, "Harvesting robots for high-value crops: state-of-the-art review and challenges ahead", *J. Field Robotics* 31(6):888–911 (2014): occlusion and cluster failure modes; success rates are typically far below 100%.
* A. Gongal, S. Amatya, M. Karkee, Q. Zhang, K. Lewis, "Sensors and systems for fruit detection and localization: a review", *Comput. Electron. Agric.* 116:8–19 (2015): a sizeable share of fruit is hidden from a single viewpoint, and multi-view or planar canopies help.
* A. Silwal, J. R. Davidson, M. Karkee, C. Mo, Q. Zhang, K. Lewis, "Design, integration, and field evaluation of a robotic apple harvester", *J. Field Robotics* 34(6):1140–1159 (2017): planar or formally trained apple canopies are what make robotic picking practical.
* J. Li, M. Karkee, Q. Zhang, K. Xiao, T. Feng, "Characterizing apple picking patterns for robotic harvesting", *Comput. Electron. Agric.* 127:633–640 (2016): pull, bend and twist patterns. Bending and twisting reduce the required force compared with a straight pull. Apple separation forces are on the order of tens of N.
* N. N. Mohsenin, *Physical Properties of Plant and Animal Materials*, 2nd ed. (1986), and P. Van Zeebroeck et al., "Impact damage of apples during transport and handling", *Postharvest Biol. Technol.* 45:157–167 (2007): bruise volume grows roughly linearly with absorbed impact energy above a threshold.
* Citrus fruit-detachment forces of roughly 60–100 N without abscission agents come from the citrus mechanical-harvesting literature (e.g. J. D. Whitney and co-workers, Univ. of Florida).
* USDA U.S. Standards for Grades of Apples: bruise allowances on the order of ½ inch, used for the damage threshold.

## Verification (commands and results; ARM64 WSL2, shared machine, load ≈ 9)
Command: `source .venv/bin/activate && python -m pytest -q -s tests/unit/world/`.
Result: **42 passed in 31 s**. Per file: dynamics 15 s, generation 17 s, pick 3 s, visibility 16 s.

| check | oracle / property | result |
|---|---|---|
| pendulum period (3 fruit, 0.05 rad) | 2π√(L/g) | error < 1% (asserted) |
| energy, ζ = 0, no drag, 0.6 rad, 10 s | conservation | fluctuation 4.9e-4, secular drift 2.8e-6 |
| damped decay | amplitude ∝ exp(−c t/2) | within 15% |
| branch node vs closed-form step response | exact solution | atol 1e-9 |
| determinism | same seed → identical arrays (4 architectures); reset(seed) is reproducible | pass |
| foliage_density | only densities change; per-fruit visibility monotone non-increasing (exact); mean visibility 0.68 / 0.51 / 0.39 / 0.31 / 0.26 at fd = 0 / .25 / .5 / .75 / 1 | pass |
| architecture ordering (single aisle viewpoint at 1.8 m, z = 1.7) | standard < v_trellis < wall | see table below |
| culling | exactly equal to full-scene brute force with foliage off; with foliage, mean 0.472 vs 0.486 | pass |
| numpy vs numba backend | statistical agreement: mean 0.322 vs 0.334 | pass |
| detachment sweep (0–170°, 0.95× / 1.05× F*) | analytic F*(a) | every case on the correct side |
| twist | 0.8F axial + ½ twist arm detaches; 0.8F alone does not | pass |
| deflection | anchor deflection = F/k_a exactly; springs back after release | pass |
| slip / suction limit | load > hold → slipped | pass |
| obstruction / reach | path through trunk → blocked (rigid); path ending 0.6 m away → out_of_reach | pass |
| grasp statistics | success: centred 1.00; 1·r offset 0.31; 0.5 m/s relative 0.52 | pass |
| knock-off | knocked per detached cluster fruit: 0.10 at F*, 0.42 at 3F* (rises with load) | pass |
| release | gentle release into bin → IN_BIN; 1.5 m drop → DAMAGED; release off-bin → DROPPED, falls, ground bruise > 0.5 | pass |
| conservation | 600 random interactions across 3 robots: Σ states = N every tick; holder consistent | pass |
| fruits_near | equals brute force under wind | pass |
| wind | mean and std match config (±0.15 / ±0.2); near points correlate (> 0.8) more than far points | pass |
| terrain | RMS = roughness ± 0.006 | pass |

Visibility by architecture (6 interior trees each, seed 1, foliage 0.75). Columns are
mean visibility, the fully hidden fraction, and the fraction < 50% visible:

| arch | one side: mean / hidden / < 50% | both sides (max): mean / hidden |
|---|---|---|
| standard | 0.32 / **0.36** / 0.64 | 0.53 / 0.05 |
| v_trellis | 0.60 / 0.10 / 0.27 | 0.82 / 0.00 |
| fruiting_wall | 0.76 / 0.03 / 0.16 | 0.94 / 0.00 |

The standard canopy hides about 36% of fruit completely from one aisle viewpoint,
consistent with the literature's 20–40%+. The planar architectures are much more visible.

**Performance.** Timings use 2 threads on a loaded machine.
* With 19,284 fruit and 8,041 branch nodes, `step` takes **0.19–0.21 ms** idle and
  0.29 ms with 300 awake fruit.
* Default scenario: 9,679 fruit; step 0.10–0.12 ms; `fruits_near` ≈ 130 µs;
  approach tick ≈ 135 µs.
* `fruit_visibility` for one tree (111 fruit × 8 rays): 92 ms with numpy, **2.4 ms** with numba.
* Generation takes 1.5–5 s for the default scenario. The higher figure is under heavy load.

## Known limitations
* Geometry is static. Branch and foliage capsules and spheres don't deflect visually
  (`branch_displacement()` is offered instead). Fruit motion does not feed back on
  branches except through grasp and pull.
* Fruit-fruit and fruit-branch contact is not simulated during free swinging. Only
  tool pushes are modelled. Clusters are generated touching.
* The stem axis is the hanging direction; peduncle bending stiffness is not modelled
  (bending is captured by the failure criterion). Pendulum damping uses the median L
  for all fruit.
* A force-controlled pull reports the equilibrium `fruit_pos` but keeps the held fruit
  at ee + offset. The robot is expected to follow.
* Bruise model constants are representative rather than cultivar-calibrated. Pear is
  modelled as a sphere.
* `fruiting_wall` cannot hold more than ~60–70 fruit/tree at 1.2 m spacing because of
  overlap rejection, so `fruits_per_tree` is a target, not a guarantee.
* With the numpy backend, visibility realisations differ per culling. They are
  statistically valid (see the note above).
* Leaf spheres touched along an approach only kick the fruit; there is no
  "leaf in suction cup" failure beyond the seal model.

## Contract requests
1. **runtime**: please pass `compute.raycaster` into the environment config, e.g. as
   `cfg["environment"]["raycaster"]`. Passing the full scenario dict also works.
   Without it, the env falls back to numpy and `fruit_visibility` is about 40× slower.
2. **robots / control**: call `interact` every tick while holding a fruit; any phase
   moves it, and `phase="hold"` is accepted as an optional extension. In the detach
   phase, `ok == False` with `status == "grasped"` means insufficient force: the branch
   is deflecting, and `fruit_pos` is the dragged-to equilibrium.
   `env.required_pull_force(fid, dir)` and `env.stem_axis(fid)` are there for planners.
3. **perf**: a per-call option such as `sphere_index_offset` or explicit sphere ids in
   `cast_rays` would make culled sub-scene foliage sampling identical to full-scene
   casting. This is optional.
