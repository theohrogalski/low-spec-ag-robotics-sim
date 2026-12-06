# One fruit detection from a camera + detector model (agsim.sensors.msgs.Detection).
# fruit_id: ground-truth id (-1 = false positive). METRICS / data association only.
int32 fruit_id
# bbox in pixels: u_min, v_min, u_max, v_max
float32[4] bbox
float32 score
# estimated 3D centre, world frame "map", metres
geometry_msgs/Point position
# row-major 3x3 covariance of position (m^2)
float64[9] position_covariance
# true visible fraction 0..1 (analysis only)
float32 visibility
float32 ripeness_est
string label
