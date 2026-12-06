# sensors work log
## Current state            (rewrite in place)
- Done (code written, smoke-imported; registry lists all sensors/detectors):
  - agsim/sensors/common.py — rotations, GaussMarkov (array sigma/tau, cached phi, coeffs()), SceneCaster (raycaster wrapper, culls geometry only for numpy backend; always culls fruit), sensor_world_RT (supports parent_link via robot.link_transforms()).
  - agsim/sensors/estimation_jit.py — njit shim; calls agsim.perf.numba_cpu_workaround() (LLVM crashes on this CPU otherwise).
  - agsim/sensors/imu.py — "imu": presets bmi088/adis16470; white noise + turn-on bias + bias instability as SUM OF 3 GM (tau*0.1,1,10; Allan plateau 0.74 sigma) + scale/misalign + quantisation; Mahony AHRS (+mag heading GM). Whole sample is one numba kernel _imu_kernel (~38 us/update on loaded machine). allan_deviation() helper.
  - agsim/sensors/gnss.py — "gnss": WGS84 geodesy (LocalENU), fix state machine from sky view (hemisphere ray cast), GM+white+multipath errors, NavSatMsg.
  - agsim/sensors/odometry.py — "wheel_odom": presets ackermann/skid_wheel/tracked, slip-dependent noise, midpoint dead reckoning.
  - agsim/sensors/lidar.py — "lidar2d" (LMS111-like), "lidar3d" (VLP-16-like, decimated).
  - agsim/sensors/camera.py — CameraModel (intrinsics/frustum), "rgbd_camera" (render optional, D435 depth noise d435_depth_sigma), extra_msgs['camera/depth'].
  - agsim/sensors/detector.py — detector "learned_model"/"oracle", sensor "fruit_detector" (topic camera/detections), set_pose_provider().
  - agsim/sensors/misc.py — "battery", "ft_sensor", "baro".
  - agsim/sensors/estimation.py — Estimator 15-state ES-EKF (numba _predict), IMU/odom/GNSS/baro/AHRS-yaw updates.
  - agsim/sensors/factory.py — build_sensors_for, default_sensor_cfgs, resolve_sensor_cfgs, build_estimator_for.
  - agsim/sensors/__init__.py — imports all modules.
  - agsim/sensors/msgs.py — APPENDED: OdometryMsg.twist_cov (default), AltitudeMsg (baro).
  - tests/unit/sensors/sensor_fakes.py — FakeRobot / FakeEnv / make_fruits / wall_geometry.
- Tests written & passing: test_sensors_imu.py (9), test_sensors_gnss.py (8), test_sensors_lidar.py (6), test_sensors_camera.py (7), test_sensors_detector.py (9).
- In progress: tests for odometry/misc/factory and estimator NEES.
- Last test run: `pytest -q tests/unit/sensors -p no:cacheprovider` → 39 passed @ 2026-12-05T22:03
## Next steps               (ordered; rewrite in place)
1. Write tests/unit/sensors/test_sensors_{odom_misc,factory,estimation}.py.
2. Fix whatever they reveal; measure us/update per sensor.
3. docs/teams/sensors.md (design, params+sources, verification numbers, limitations, contract requests).
4. Final report to coordinator.
## Decisions & rationale    (append)
- Bias instability = sum of 3 GM processes — a single GM gives a hump not the flat Allan floor datasheets quote.
- ADIS16470 preset bits=32 — 16-bit quantisation at +-2000 dps (1e-3 rad/s LSB) >> bias (4e-5) and erases it without dither.
- IMU per-sample work in one numba kernel — numpy small-array overhead was ~100 us/update on this loaded ARM box.
- Geometry culling only for numpy reference backend — fast backends cache acceleration structures per SceneGeometry object.
- Detector reports world positions with the TRUE camera pose unless sensor.set_pose_provider(fn) is used.
- Camera disabled unless render_images: true (detector does not need images).
## Contract requests / cross-team notes   (append)
- runtime: rgbd_camera returns ImageMsg on camera/rgb and puts DepthMsg in sensor.extra_msgs {'camera/depth': msg} — please publish extra_msgs too.
- runtime: call detector.set_pose_provider(lambda: estimator.pose_est) for information hygiene.
- ros: new AltitudeMsg + OdometryMsg.twist_cov in agsim/sensors/msgs.py need converters.
- robots: RobotState.accel_body assumed to be specific force incl. gravity (+9.81 z at rest); twist assumed body frame for all kinds.
## Journal                  (append, newest last, timestamped `date -Is`)
- 2026-12-05T20:54:50-05:00 — Read contracts; wrote all sensor modules, estimator, factory, fakes. Found numba LLVM crash -> use perf workaround. Allan check revealed quantisation issue -> fixed. Next: tests.
- 2026-12-05T22:03 — IMU/GNSS/LiDAR/camera/detector verification tests pass. Fixed ecef_to_geodetic pole singularity; LiDAR test tolerates reflectivity-dropout tail.
