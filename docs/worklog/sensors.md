# sensors work log
## Current state            (rewrite in place)
- 2026-12-06 (agent_core): factory adds detector_left/right (armed ground) + detector_wrist (drone picker); detector propagates EKF pose cov into position_cov (set_pose_provider(fn, cov_fn)), vectorised _make_batch, still-camera visibility cache; EKF: baro bias Schmidt estimate, gnss_corr_scale 25 for non-RTK-fixed fixes; BMI088 range 24 g. tests/unit/sensors 67 passed.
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
- Tests: tests/unit/sensors/test_sensors_{imu,gnss,lidar,camera,detector,odom_misc,estimation,factory}.py + ekf_harness.py, sensor_fakes.py.
- Docs: docs/teams/sensors.md (models, sources, verification numbers, perf, limitations, contract requests).
- Integration-checked against real robots (URDF sensor_frames) + real orchard env (scratchpad script).
- In progress: nothing — scope complete; final report sent.
- Last test run: `pytest -q tests/unit/sensors -p no:cacheprovider` → 65 passed @ 2026-12-05T22:11
## Next steps               (ordered; rewrite in place)
1. (optional) online odometry-scale / mag-bias states in EKF; LiDAR motion distortion.
2. Re-measure detector cost once world team switches fruit_visibility to the fast raycaster.
3. React to runtime/ros feedback on extra_msgs / AltitudeMsg.
## Decisions & rationale    (append)
- Bias instability = sum of 3 GM processes — a single GM gives a hump not the flat Allan floor datasheets quote.
- ADIS16470 preset bits=32 — 16-bit quantisation at +-2000 dps (1e-3 rad/s LSB) >> bias (4e-5) and erases it without dither.
- IMU per-sample work in one numba kernel — numpy small-array overhead was ~100 us/update on this loaded ARM box.
- Geometry culling only for numpy reference backend — fast backends cache acceleration structures per SceneGeometry object.
- Detector reports world positions with the TRUE camera pose unless sensor.set_pose_provider(fn) is used.
- Camera disabled unless render_images: true (detector does not need images).
- EKF consistency: odom considered scale term (2%|v|)^2*10, AHRS-yaw covariance floor 2 deg — correlated errors fused as white made NEES ~15-28.
- Factory prefers exact URDF frames (camera_link, imu_link, gnss_link, lidar_link, arm0_tcp); ignores optical/wrist frames.
- Detector NMS vectorised (was 15% of detector time).
## Contract requests / cross-team notes   (append)
- runtime: rgbd_camera returns ImageMsg on camera/rgb and puts DepthMsg in sensor.extra_msgs {'camera/depth': msg} — please publish extra_msgs too.
- runtime: call detector.set_pose_provider(lambda: estimator.pose_est) for information hygiene.
- ros: new AltitudeMsg + OdometryMsg.twist_cov in agsim/sensors/msgs.py need converters.
- control-classical: camera_pose always filled (incl. zero detections) — guaranteed + tested.
- world: fruit_visibility uses numpy raycaster -> ~80% of detector time.
- robots: RobotState.accel_body assumed to be specific force incl. gravity (+9.81 z at rest); twist assumed body frame for all kinds.
## Journal                  (append, newest last, timestamped `date -Is`)
- 2026-12-05T20:54:50-05:00 — Read contracts; wrote all sensor modules, estimator, factory, fakes. Found numba LLVM crash -> use perf workaround. Allan check revealed quantisation issue -> fixed. Next: tests.
- 2026-12-05T22:03 — IMU/GNSS/LiDAR/camera/detector verification tests pass. Fixed ecef_to_geodetic pole singularity; LiDAR test tolerates reflectivity-dropout tail.
- 2026-12-05T22:11 — EKF NEES fixed; factory/odom/misc/estimation tests; real-robot+orchard integration run; docs/teams/sensors.md written. 64 tests pass.
- 2026-12-05T22:11 — control-classical request: camera_pose on every frame; added test, documented.
