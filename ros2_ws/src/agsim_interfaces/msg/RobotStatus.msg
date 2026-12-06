# Per-robot status. Ground-truth fields (pose, twist) are for the safety monitor,
# rviz and metrics; estimate fields (pose_est...) are what a brain may use.
std_msgs/Header header
string robot_id
string kind                 # drone | tank | small_4w | large_4w
string robot_type           # registry name, e.g. drone_scout
int32 index
float64[6] pose             # TRUE x,y,z,roll,pitch,yaw (map)
float64[6] twist            # TRUE vx,vy,vz,wx,wy,wz (body)
float64[6] pose_est         # estimator output
float64[36] pose_cov        # row-major 6x6
float64[6] twist_est
float64[] joint_pos
float64[3] ee_pos
string tool_state
int32 held_fruit
float32 battery             # state of charge 0..1
int32 payload
int32 payload_capacity
string status               # brain status text
string brain                # brain type name
string task                 # current task (free text)
bool collided
bool estopped
# static geometry for safety checks
float32 footprint_radius    # m (horizontal)
float32 height              # m, body height above base_link z (for vertical clearance)
float32 max_speed           # m/s from RobotSpec
string instruction
