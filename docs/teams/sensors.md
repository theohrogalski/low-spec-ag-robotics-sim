# Sensors team — design, models, verification

Scope: `agsim/sensors/*.py` (not `raycast/`), `tests/unit/sensors/`. Importing
`agsim.sensors` registers sensors `imu, gnss, wheel_odom, lidar2d, lidar3d,
rgbd_camera, fruit_detector, battery, ft_sensor, baro` and detectors
`learned_model, oracle`.

## API summary

| Module | Public API |
|---|---|
| `factory.py` | `build_sensors_for(robot, sensor_cfgs=None, rng_hub=None, raycaster=None) -> {name: Sensor}`, `build_estimator_for(robot, sensors, cfg=None) -> Estimator`, `default_sensor_cfgs(kind, n_arms)`, `resolve_sensor_cfgs(robot, cfgs)` |
| `estimation.py` | `Estimator(cfg, spec)`, `.reset(pose, cov=None, vel=None)`, `.on_msg(name, msg)`, `.pose_est: Pose`, `.cov (6,6)`, `.twist_est: Twist`, `.P (15,15)`, `.n_updates` |
| `imu.py` | `ImuSensor`, `IMU_PRESETS`, `allan_deviation(y, dt, taus)` |
| `gnss.py` | `GnssSensor`, `LocalENU`, `geodetic_to_ecef`, `ecef_to_geodetic` |
| `odometry.py` | `WheelOdometry`, `ODOM_PRESETS`, `preset_for_kind` |
| `lidar.py` | `Lidar2D`, `Lidar3D` |
| `camera.py` | `CameraModel` (intrinsics/frustum/projection), `RgbdCamera`, `d435_depth_sigma(z)` |
| `detector.py` | `LearnedDetector`, `OracleDetector`, `FruitDetectorSensor` (+`set_pose_provider(fn)`), `detection_probability(...)` |
| `misc.py` | `BatterySensor`, `ForceTorqueSensor`, `Barometer`, `li_ion_ocv`, `isa_pressure` |
| `common.py` | `GaussMarkov`, `SceneCaster`, `sensor_world_RT`, rotation helpers |

Sensor constructor = contract: `Cls(cfg, name, mount_xyz, mount_rpy, rng)`.
Topics (`/<rid>/<topic_suffix>`): `imu`, `gnss`, `odom`, `scan`, `points`,
`camera/rgb` (+ `camera/depth` via `extra_msgs`), `camera/detections`,
`battery`, `wrist_ft`, `baro`.

### Default suites (`default_sensor_cfgs`)
* drone: imu (BMI088, 200 Hz), gnss (10 Hz), baro (50 Hz), battery (6S), camera (render off), detector (5 Hz)
* ground (small_4w / tank / large_4w): imu (ADIS16470, 200 Hz), gnss, wheel_odom (preset by kind:
  tank→tracked, large→ackermann, else skid_wheel), lidar2d (10 Hz), battery (14S), camera + detector,
  + lidar3d on large_4w, + wrist ft_sensor when `spec.n_arms > 0`.
* Mounts: exact URDF frames first (`camera_link`, `imu_link`, `gnss_link`, `lidar_link`, `arm0_tcp`), then
  keyword match ignoring `*optical*` and `*wrist*` frames, then kind defaults. Detector shares the camera's mount/intrinsics.
  Wrist (arm-mounted) cameras: set `parent_link: arm0_wrist_camera_link` (pose via `robot.link_transforms()`).
* Per-sensor RNG stream `rng_hub.get("sensor/<robot_id>/<name>")`.

## Models and sources

### IMU (`imu.py`)
`y = sat(quant((I+S+M) x + b_on + b_bi(t) + n))`, plus specific-force lever arm (ω×(ω×r) + ω̇×r).
* White noise: ARW / VRW `N`, discrete σ = N/√dt (ADEV(1 s) = N, IEEE Std 952-1997).
* Bias instability: **sum of 3 Gauss-Markov processes** with τ·(0.1, 1, 10) and σ_b = B/0.74 each. This
  produces a flat Allan plateau of 0.74 σ_b (±4 %) over 0.2τ to 20τ, so the plateau equals the datasheet
  "in-run bias stability" B. A single GM process only gives a hump, so it can't reproduce the floor.
* Presets:
  * BMI088 (Bosch BST-BMI088-DS001): gyro 0.014 °/s/√Hz, bias stability 2 °/h; accel 175 µg/√Hz;
    sensitivity ±1 % (3σ); residual turn-on bias after startup calibration 0.1 °/s, 5 mg; 16 bit, ±2000 °/s, ±6 g.
  * ADIS16470 (ADI datasheet rev C): ARW 0.34 °/√h, gyro in-run 8 °/h, VRW 0.037 m/s/√h, accel in-run 13 µg;
    32-bit burst output. With 16-bit output, the 1e-3 rad/s LSB would hide the 4e-5 rad/s bias.
* AHRS orientation: Mahony complementary filter (Mahony, Hamel & Pflimlin, IEEE TAC 53(5) 2008) driven
  by the noisy gyro/accel, plus a magnetometer heading with 1° white noise and a 2° residual
  hard/soft-iron GM bias (τ 600 s). Without a magnetometer, yaw drifts with the gyro bias.
* Whole sample = one numba kernel (`_imu_kernel`).

### GNSS (`gnss.py`) — u-blox ZED-F9P class
* 1σ per horizontal axis (CEP = 1.1774σ): RTK fixed 0.010 m (F9P: 0.01 m + 1 ppm CEP); float 0.25 m;
  SBAS 0.85 m (1.0 m CEP); single 1.27 m (1.5 m CEP). Vertical ×1.5 (fixed) / ×1.7.
* Error = DOP(s)·σ_fix·(√(1−w)·GM(τ_fix) + √w·white) + σ_mp(fix)·(1−s)·GM(10 s). τ_fix is 30/60/120 s.
  DOP = 1/√max(s, 0.25). The normalised GM states persist across fix changes. Reported covariance =
  exact marginal covariance.
* Sky view s: about 47 hemisphere rays (elevation ≥ 10°) through the scene, with Beer-Lambert foliage.
  Recomputed when the antenna moves more than 0.3 m or every 2 s, then EMA-smoothed.
  Achievable fix: fixed s ≥ 0.8, float ≥ 0.5, single ≥ 0.2, else none.
  Cycle slips, and float → fixed after exponential convergence (mean 10 s / s; F9P "< 10 s").
  Source for canopy degradation: Kaartinen et al., *Forests* 6(9) 2015.
* WGS84 geodesy: ENU ↔ ECEF ↔ geodetic (exact iterative), origin cfg `origin: {lat, lon, alt}` (default Davis, CA).

### Wheel odometry (`odometry.py`)
Measured vx = vx(1 + k_v + c_slip·slip·n) + n_v; wz = wz(1 + k_w + GM) + n_w; vy = 0.
Residual ICR / track-width factor error: ackermann 3 %, skid-steer wheels 6 %, tracks 12 %
(Mandow et al. IROS 2007; Martínez et al. IJRR 24(10) 2005). Wheel-radius error 1 % (2 % tracks).
Dead-reckoned planar pose uses midpoint integration. The covariance grows with distance and rotation.
`twist_cov` is in the message.

### LiDAR (`lidar.py`)
* 2D LMS111-like: 270°, 0.5° default, 20 m, σ 12 mm + per-unit bias σ 10 mm (datasheet: statistical 12 mm, systematic ±30 mm).
* 3D VLP-16-like: 16 × (−15…15°), decimated to 1° horizontal (5760 rays), 40 m, σ 2 cm
  (datasheet ±3 cm; Glennie & Lichti, *Remote Sens.* 2010).
* Dropout p0 = 0.2 %, plus a reflectivity-dependent range limit r_eff = r_max·√(ρ/0.3).
  Foliage gives partial returns via a per-beam random `u` in the shared raycaster.

### RGB-D camera (`camera.py`) — RealSense D435 class
* Pinhole from HFOV: fx = fy = (W/2)/tan(hfov/2), cx = W/2, cy = H/2. Default render is 96×72 at 69° HFOV.
  Rendering only happens when `render_images: true`; otherwise the sensor is disabled.
* Shading: sky gradient + sun disc; albedos by hit kind; fruit colour from ripeness (green → yellow → red);
  Lambert + ambient (leaves translucent); optional shadow rays; per-frame exposure jitter (log-normal 0.1);
  shot/read noise; gamma 2.2.
* Depth noise: σ_z = z²·s/(f·B) with s = 0.08 px, f = 447 px (848 px at 87°), B = 50 mm
  (Grunnet-Jepsen et al., Intel white paper "Tuning depth cameras for best performance"; D400 datasheet:
  < 2 % at 2 m). Invalid pixels: z < 0.28 m, z > 10 m, sky, dark surfaces, 1 % random dropout. 1 mm quantisation.

### Fruit detector (`detector.py`)
No rendering. Steps:
1. Range cull (`env.fruits_near`) and frustum cull (z > 0.1 m and the centre projects into the image).
2. Visibility from `env.fruit_visibility`.
3. Detection probability p = p_max·σ(k_v(v − v50))·σ(k_s·log2(d_px/s50))·σ(k_i(L − L50)),
   with p_max .97, v50 .35, k_v 10, s50 10 px at a 640-px detector input, k_s 2.5, L50 .15, k_i 15,
   and a backlight penalty of 0.5 within 35° of the sun.
4. NMS at IoU 0.6, which merges clustered fruit.
5. Poisson false positives on foliage in view (0.5/frame × foliage fraction).
6. Bbox shrink/shift toward the visible part, plus jitter.
7. 3-D position: depth at the bbox centre with D435 noise and an occlusion bias toward the camera
   ((1−v)·U(0, 8 cm)), plus a 4 cm prior radius. `position_cov` is propagated.
8. Ripeness noise 0.08 + 0.1(1−v).

Calibration anchors:
* Gao et al. 2020 (*Comput. Electron. Agric.* 176:105634), AP by occlusion class:
  non-occluded .909, leaf .899, branch/wire .858, fruit .848.
* Kuznetsova et al. 2020 (*Agronomy* 10:1016), YOLOv3: P .922, R .908.
* Bargoti & Underwood ICRA 2017: F1 .904.
* Häni et al. RA-L 2020 (MinneApple): small or dense fruit is hard.
* Gongal et al. 2015 review: illumination.

World positions use the true camera pose unless `set_pose_provider(fn)` is set.
`DetectionsMsg.camera_pose` is **always** filled: the `camera_link` pose (x, y, z, roll, pitch, yaw) in `map`,
including frames with zero detections. Control uses it to tell `missing` fruit from `missed` fruit.
With a pose provider set, it is the estimated pose.

### Battery / F-T / barometer (`misc.py`)
* Battery: Li-ion OCV from Chen & Rincón-Mora (IEEE TEC 21(2) 2006); n_cells·OCV − I·R;
  SOC error GM 1 % (τ 600 s); current from dE/dt.
* F/T: Robotiq FT-300-S class noise (0.1 N, 0.005 N·m) + thermal GM drift.
  The wrench comes from held-fruit weight and pull reaction, or `state.ee_force` if the robot provides it.
* Baro: MS5611 class, σ 0.10 m (+0.1 m propwash on drones), bias GM 0.5 m / 300 s, ISA pressure.

### Estimator (`estimation.py`) — 15-state ES-EKF (Solà 2017)
* Predict: IMU, numba `_predict`. Updates:
  * odometry body velocity + non-holonomic vy = vz = 0 (σ 0.05)
  * GNSS position with antenna lever arm and χ² gate at 99.9 % (accepts after 10 consecutive rejections)
  * baro z
  * AHRS yaw
* Consistency measures for time-correlated errors:
  * odometry R_vx gets a considered scale-error term (2 %·|v|)²·10.
  * AHRS-yaw updates are skipped while the yaw σ is below 2°: a correlated mag bias cannot be averaged down.
  * Process noise ×1.5 and GNSS R ×1.5 by default.
* Bias random-walk density = Σ 2σ_i²/τ_i of the IMU's GM components. The filter reads the same
  preset as the IMU sensor (`build_estimator_for`).
* Falls back to odometry-driven kinematic prediction when there is no IMU.
* Joseph-form update, symmetrisation, diagonal floor.

## Verification evidence
Command: `pytest -q tests/unit/sensors -p no:cacheprovider` gives **65 passed** in 31.7 s for 8 files
(load avg 9.4 on the shared machine; the slowest file is estimation at ~16 s).

| Check | Result |
|---|---|
| IMU ADEV(τ=1 s) / datasheet N, BMI088, 200 s at 200 Hz, 3-axis mean | gyro 1.03, accel 0.97 (test: ±10 %) |
| IMU Allan plateau / datasheet B, ADIS16470, 40 000 s, τ = 30/100/300 s | gyro 1.09/1.07/1.05; accel 1.33/1.11/1.09 (at 30 s the VRW still contributes, expected √(1+0.75)) |
| Gravity / tilt / lever arm / mount rotation | exact (ideal) or within bias bounds |
| GNSS Mahalanobis d² vs χ²(3), KS, 1500 receivers | RTK fixed p = .55 (σ_h 0.010 m), float p = .68, single p = .48 (σ_h 1.27 m); mean d² 3.00–3.01; CEP fraction 0.5 ± .04 |
| GNSS time correlation (lag 1 s) | matches 0.8·e^(−1/120) within 0.12 |
| GNSS canopy | dense crown → s < .5, single / no fix, fewer satellites; leaving the canopy gives float then fixed |
| Geodesy | round trip < 1 µm at 12 km; meridian / parallel arc vs independent M, N formulas < 2 mm per 100 m |
| LiDAR wall | residual std = σ_r ± 10 %, KS normal p > .01, mean = per-unit bias |
| LiDAR cylinder (ideal) | analytic chord range < 0.1 mm |
| LiDAR foliage | P(return through centre) = density ± 4 SE; mean penetration = truncated-exponential mean ± 5 cm |
| LiDAR 3D ground ring | r_min = h/tan 15° (1e-4 rel), point count exact |
| Depth σ(z) | 1 m 3.62 mm (model 3.59), 2 m 14.41 (14.32), 4 m 57.6 (57.3); log-log slope 2.0 ± .1 |
| Detector recall vs visibility, 250 frames × 8 fruit per bin | v .05: .040 / model .044; .2: .171/.171; .3: .337/.353; .4: .604/.582; .5: .787/.764; .7: .908/.907; .9: .937/.931; 1.0: .943/.933 (all within 4 SE) |
| Detector frustum | 300 fruit behind / beside the camera: never detected, never visibility-queried |
| Detector position | NEES mean in [1, 4], 95 % below the χ²(3) 99 % quantile; occlusion bias −(1−v)·4 cm reproduced |
| False positives | mean 0.5 ± 4 SE per frame, Poisson dispersion (var ≈ mean ±20 %) |
| EKF NEES, 10 MC runs × 30 s, ground (IMU+odom+GNSS float) and drone (IMU+GNSS+baro) | position MC-avg NEES inside the 95 % χ²(30)/10 band ≥ 75 % of the time; v, θ never overconfident (mean < upper bound); exploration: p 2.6–3.1, v 1.8–2.5, θ 1.8–2.6 (dof 3) |
| EKF convergence | 3.6 m / 20° initial error → < 5 cm, < 2° in 40 s (RTK) |
| EKF static, 150 s | P symmetric PD, \|p\|, \|v\| < 5 cm |

### Performance (aarch64, heavily shared machine, real orchard 96 trees / 3.8k foliage / 5.5k branches / 9.3k fruit, numba raycaster)

| Sensor | Time per update |
|---|---|
| imu | 38–40 µs |
| wheel_odom | ~30 µs |
| battery | ~25 µs |
| baro | ~30 µs |
| ft | ~60 µs |
| gnss | ~70 µs (+ about 1–2 ms sky cast when the antenna moved) |
| lidar2d (541 rays) | 3–5 ms |
| lidar3d (5760 rays) | ~6 ms |
| rgbd render (96×72) | ~8.5 ms |
| detector, ground robot | 10–20 ms |
| detector, drone above canopy (76 detections) | ~68 ms. About 80 % is `env.fruit_visibility`, which uses the numpy raycaster (world team). |
| EKF IMU predict | ~10 µs |
| EKF GNSS update | ~44 µs |
| EKF odom update | ~37 µs |

## Known limitations
* No LiDAR motion distortion, beam divergence or mixed pixels; no camera rolling shutter or motion blur.
* The detector does not model false positives on branches or other objects, or duplicate boxes for one fruit.
  The occlusion bias assumes occluders are in front of the fruit.
* GNSS has no explicit satellite geometry (DOP proxy from sky fraction) and no ionospheric scintillation.
* EKF: lever arm of the IMU is neglected; no online estimation of odometry scale or magnetometer bias
  (handled by "considered" noise and a covariance floor). Velocity and attitude NEES are conservative
  (≈2 of 3) on exactly planar slip-free truth.
* F/T frame is base-link orientation at the wrist; tool orientation is not modelled.

## Contract requests / cross-team notes
* **control-classical** (done): `DetectionsMsg.camera_pose` is filled on every frame, including empty ones.
  Test: `test_camera_pose_always_filled_even_without_detections`.
* **runtime**:
  * Publish `sensor.extra_msgs` (`{'camera/depth': DepthMsg}`) after `rgbd_camera.update()`.
  * Call `detector.set_pose_provider(lambda: estimators[rid].pose_est)` for information hygiene.
  * Build estimators with `build_estimator_for(robot, robot.sensors)` so the IMU preset and GNSS lever arm match.
  * Step robots before the first sensor update: `accel_body` is zero until the first step.
* **ros**: new `AltitudeMsg` (baro) and `OdometryMsg.twist_cov` in `agsim/sensors/msgs.py` need converters.
  Suggested mapping: `sensor_msgs/FluidPressure` + `Float64`, and `nav_msgs/Odometry.twist.covariance`.
* **world**: `fruit_visibility` dominates detector cost (~50 ms for 150 candidates) because it calls the numpy
  reference raycaster. Please use `get_raycaster(cfg.compute.raycaster)`.
* **robots**: confirmed `accel_body` includes gravity after `step()`. The sensors assume `RobotState.twist`
  linear is in the body frame for all kinds, including drones.


## Updates 2026-12-06 (agent_core)
- Default suites: armed ground robots get side pick detectors `detector_left/right` (topics `camera_{left,right}/detections`,
  5 Hz, 2.5 m, mounted 0.3 m (0.8 m large) off-axis at 1.0 m (1.6 m), yaw +-90 deg); the drone picker gets an eye-in-hand
  `detector_wrist` (parent `arm0_wrist_camera_link`, 10 Hz, 1.2 m).
- Detections carry the camera-pose uncertainty: `set_pose_provider(fn, cov_fn)`, position_cov += J C_pose J^T.
- EKF: barometer bias estimated (Schmidt scalar, learned only while an accepted GNSS fix pins z); non-RTK-fixed GNSS R is
  multiplied by `gnss_corr_scale` (25; float/DGPS errors are correlated over ~1 min); BMI088 preset range +-24 g.
- Cameras render no images unless a scenario sets `render_images` (detectors are statistical and do not need pixels;
  the VLA scenarios enable rendering). Leave it off for speed.
