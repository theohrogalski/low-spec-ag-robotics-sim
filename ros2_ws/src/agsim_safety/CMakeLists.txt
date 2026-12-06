cmake_minimum_required(VERSION 3.8)
project(agsim_safety)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(agsim_interfaces REQUIRED)

add_executable(safety_monitor src/safety_monitor.cpp)
target_include_directories(safety_monitor PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
target_link_libraries(safety_monitor PUBLIC rclcpp::rclcpp
  ${std_msgs_TARGETS} ${visualization_msgs_TARGETS} ${agsim_interfaces_TARGETS})
install(TARGETS safety_monitor DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_safety_checker test/test_safety_checker.cpp)
  target_include_directories(test_safety_checker PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
endif()

ament_package()
