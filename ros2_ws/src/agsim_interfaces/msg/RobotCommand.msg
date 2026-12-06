# agsim.robots.base.Command (published on /<robot_id>/cmd by external brains).
std_msgs/Header header
geometry_msgs/Twist twist     # ground: body vx,wz; drone: world vx,vy,vz + wz
bool has_low_level
float64[4] low_level          # drone: thrust N, tau_x, tau_y, tau_z
int32 arm
bool has_ee_target
geometry_msgs/Point ee_target # world
float64[] joint_target        # empty = none
string tool                   # "" = None; open|close|pull|release
bool has_pull_dir
geometry_msgs/Vector3 pull_dir
float64 pull_force
float64 twist_torque
int32 target_fruit
bool stop
