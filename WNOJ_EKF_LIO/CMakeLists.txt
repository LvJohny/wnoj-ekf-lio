cmake_minimum_required(VERSION 2.8.3)
project(wnoj_ekf_lio)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++14 -O3")

# OpenMP (optional, for parallel nearest search in ikd-Tree)
find_package(OpenMP QUIET)
if(OpenMP_FOUND)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
    add_definitions(-DMP_EN -DMP_PROC_NUM=3)
endif()

find_package(catkin REQUIRED COMPONENTS
    rosbag
    sensor_msgs
    livox_ros_driver
)
find_package(Eigen3 REQUIRED)
find_package(PCL 1.8 REQUIRED)

catkin_package()

include_directories(
    ${catkin_INCLUDE_DIRS}
    ${EIGEN3_INCLUDE_DIR}
    ${PCL_INCLUDE_DIRS}
    include
)

add_executable(wnoj_ekf_lio
    src/wnoj_ekf_lio_runner.cpp
    include/ikd-Tree/ikd_Tree.cpp
)
target_link_libraries(wnoj_ekf_lio ${PCL_LIBRARIES})

# Bag runner: same pipeline, reads lidar+IMU directly from a ROS1 .bag
add_executable(wnoj_ekf_lio_bag
    src/wnoj_ekf_lio_bag_runner.cpp
    include/ikd-Tree/ikd_Tree.cpp
)
add_dependencies(wnoj_ekf_lio_bag ${catkin_EXPORTED_TARGETS})
target_link_libraries(wnoj_ekf_lio_bag ${PCL_LIBRARIES} ${catkin_LIBRARIES})
