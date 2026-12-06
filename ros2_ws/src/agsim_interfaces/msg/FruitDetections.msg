# All detections of one camera frame (agsim.sensors.msgs.DetectionsMsg).
std_msgs/Header header
FruitDetection[] detections
# camera pose in world: x,y,z (m), roll,pitch,yaw (rad)
float64[6] camera_pose
