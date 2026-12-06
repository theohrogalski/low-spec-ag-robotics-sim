cmake_minimum_required(VERSION 3.8)
project(agsim_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Altitude.msg"
  "msg/FruitDetection.msg"
  "msg/FruitDetections.msg"
  "msg/FruitBelief.msg"
  "msg/HarvestTask.msg"
  "msg/TaskArray.msg"
  "msg/RobotStatus.msg"
  "msg/FleetStatus.msg"
  "msg/HarvestEvent.msg"
  "msg/FleetMetrics.msg"
  "msg/RobotCommand.msg"
  "msg/SafetyViolation.msg"
  "msg/SafetyViolations.msg"
  "srv/SetBrain.srv"
  "srv/SetAllocator.srv"
  "srv/ResetSim.srv"
  "action/PickFruit.action"
  DEPENDENCIES std_msgs geometry_msgs
)
ament_export_dependencies(rosidl_default_runtime)
ament_package()
