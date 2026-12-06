# Barometric altitude (agsim.sensors.msgs.AltitudeMsg). Also see sensor_msgs/FluidPressure.
std_msgs/Header header
float64 altitude     # m, map z (up)
float64 pressure     # Pa
float64 variance     # m^2, altitude variance
