uint8 SEPARATION_GROUND=0
uint8 SEPARATION_DRONE=1
uint8 VERTICAL_CLEARANCE=2
uint8 GEOFENCE=3
uint8 SPEED=4
uint8 type
string robot_a
string robot_b                # "" for single-robot violations
float64 value                 # measured (clearance m / speed m/s / distance outside m)
float64 limit
string description
