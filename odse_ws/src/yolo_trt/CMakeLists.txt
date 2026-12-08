cmake_minimum_required(VERSION 3.16)
project(yolo_trt LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

# CUDA runtime and TensorRT from NVIDIA's Jetson packages (no CUDA compiler needed)
set(CUDA_ROOT /usr/local/cuda CACHE PATH "CUDA installation")
file(GLOB CUDA_VERSIONED_ROOTS /usr/local/cuda-*)
find_path(CUDA_INCLUDE_DIR cuda_runtime_api.h REQUIRED
  HINTS ${CUDA_ROOT}/include ${CUDA_ROOT}/targets/aarch64-linux/include
  PATHS ${CUDA_VERSIONED_ROOTS} PATH_SUFFIXES include targets/aarch64-linux/include)
find_library(CUDART_LIBRARY cudart REQUIRED
  HINTS ${CUDA_ROOT}/lib64 ${CUDA_ROOT}/targets/aarch64-linux/lib
  PATHS ${CUDA_VERSIONED_ROOTS} PATH_SUFFIXES lib64 targets/aarch64-linux/lib)
find_path(TENSORRT_INCLUDE_DIR NvInfer.h HINTS /usr/include/aarch64-linux-gnu REQUIRED)
# The container has only the runtime packages: accept the versioned file names too
find_library(NVINFER_LIBRARY NAMES nvinfer libnvinfer.so.10 REQUIRED)
find_library(NVONNXPARSER_LIBRARY NAMES nvonnxparser libnvonnxparser.so.10 REQUIRED)
message(STATUS "CUDA ${CUDA_INCLUDE_DIR} ${CUDART_LIBRARY}, TensorRT ${NVINFER_LIBRARY}")

add_library(yolo_trt_core STATIC src/yolo.cpp)
target_include_directories(yolo_trt_core PUBLIC include ${CUDA_INCLUDE_DIR} ${TENSORRT_INCLUDE_DIR})
target_link_libraries(yolo_trt_core PUBLIC ${OpenCV_LIBS} ${NVINFER_LIBRARY} ${NVONNXPARSER_LIBRARY} ${CUDART_LIBRARY})
set_target_properties(yolo_trt_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(yolo src/yolo_node.cpp)
target_link_libraries(yolo yolo_trt_core rclcpp::rclcpp ${sensor_msgs_TARGETS} ${vision_msgs_TARGETS})

add_executable(yolo_bench src/yolo_bench.cpp)
target_link_libraries(yolo_bench yolo_trt_core)

install(TARGETS yolo yolo_bench DESTINATION lib/${PROJECT_NAME})

ament_package()
