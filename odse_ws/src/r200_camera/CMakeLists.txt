cmake_minimum_required(VERSION 3.16)
project(r200_camera CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)

# Hardware part without ROS: V4L2 capture, the R200's vendor controls, calibration, alignment
add_library(r200_hw STATIC
  src/v4l2_capture.cpp
  src/r200_controls.cpp
  src/depth_to_color.cpp
  src/yuyv.cpp
)
target_include_directories(r200_hw PUBLIC include)

add_executable(r200_camera src/r200_camera_node.cpp)
target_link_libraries(r200_camera r200_hw rclcpp::rclcpp ${sensor_msgs_TARGETS})

# Command line check without ROS: streams both, aligns, prints rates and timing
add_executable(r200_probe src/r200_probe.cpp)
target_link_libraries(r200_probe r200_hw)

install(TARGETS r200_camera r200_probe DESTINATION lib/${PROJECT_NAME})

ament_package()
