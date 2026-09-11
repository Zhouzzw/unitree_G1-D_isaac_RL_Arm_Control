# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(g1_arm_controller_rl)

# ============================================================
# C++17 标准（Humble 默认支持，Foxy 部分受限）
# ============================================================
if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# ============================================================
# [真机编译开关] G1_REAL_ROBOT
#
# 开发机 (sim only):
#   colcon build --packages-select g1_arm_controller_rl
#
# NX (sim + real 双模式):
#   colcon build --packages-select g1_arm_controller_rl --cmake-args -DG1_REAL_ROBOT=ON
#
# 启用后:
#   - 定义 G1_REAL_ROBOT 宏
#   - 链接 Unitree DDS / CycloneDDS 库
# ============================================================
option(G1_REAL_ROBOT "Build with G1-D real robot DDS support (NX only)" OFF)

if(G1_REAL_ROBOT)
  add_definitions(-DG1_REAL_ROBOT)
  message(STATUS "G1_REAL_ROBOT = ON — compiling with DDS real-robot support")
else()
  message(STATUS "G1_REAL_ROBOT = OFF — sim mode only")
endif()

# ============================================================
# ── 查找依赖 ──
# ============================================================

# ROS2 核心
find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_msgs REQUIRED)

# ── Action 接口生成 ──
find_package(rosidl_default_generators REQUIRED)
find_package(action_msgs REQUIRED)

# ============================================================
# ── 生成 Action 接口 ──
# ============================================================
rosidl_generate_interfaces(${PROJECT_NAME}
  "action/ArmMove.action"
  DEPENDENCIES geometry_msgs
)

# ============================================================
# [NX only] Unitree DDS SDK — Channel API
#
# 使用 Unitree SDK2 的 ChannelPublisher/ChannelSubscriber
# 替代原始 CycloneDDS C++ API，与 NX SDK 预装版本兼容。
# ============================================================
if(G1_REAL_ROBOT)
  # Unitree SDK2 头文件 — LowCmd_/LowState_ IDL + Channel API
  find_path(UNITREE_DDS_INCLUDE_DIR
    NAMES unitree/idl/hg/LowCmd_.hpp unitree/idl/hg/LowState_.hpp
    PATHS
      /home/unitree/unitree_sdk2/include
      /usr/local/include
      /opt/unitree/include
  )

  # CycloneDDS 头文件 — SDK2 自带新版 (v0.11+), 优先级高于 ROS2 Foxy 旧版 (v0.10)
  #   <sdk2>/thirdparty/include       — C  API: dds/dds.h (含 dds_create_topic_sertype)
  #   <sdk2>/thirdparty/include/ddscxx  — C++ API: dds/topic/TopicTraits.hpp
  set(SDK2_THIRDPARTY "/home/unitree/unitree_sdk2/thirdparty")
  find_path(DDS_C_INCLUDE_DIR
    NAMES dds/dds.h
    PATHS ${SDK2_THIRDPARTY}/include
    NO_DEFAULT_PATH
  )
  find_path(DDS_CXX_INCLUDE_DIR
    NAMES dds/topic/TopicTraits.hpp
    PATHS ${SDK2_THIRDPARTY}/include/ddscxx
    NO_DEFAULT_PATH
  )

  # Unitree SDK2 静态库
  find_library(UNITREE_SDK2_LIBRARY
    NAMES unitree_sdk2
    PATHS
      /home/unitree/unitree_sdk2/lib/aarch64
      /usr/local/lib
      /opt/unitree/lib
  )

  # CycloneDDS 库（libunitree_sdk2.a 依赖，需一起链接）
  find_library(DDS_C_LIBRARY
    NAMES ddsc
    PATHS ${SDK2_THIRDPARTY}/lib/aarch64 /usr/local/lib
    NO_DEFAULT_PATH
  )
  find_library(DDS_CXX_LIBRARY
    NAMES ddscxx
    PATHS ${SDK2_THIRDPARTY}/lib/aarch64 /usr/local/lib
    NO_DEFAULT_PATH
  )

  if(UNITREE_DDS_INCLUDE_DIR AND UNITREE_SDK2_LIBRARY)
    message(STATUS "Unitree SDK2 found: ${UNITREE_DDS_INCLUDE_DIR}")
  else()
    message(WARNING
      "Unitree SDK2 not found! "
      "Set UNITREE_DDS_INCLUDE_DIR/DDS_CXX_INCLUDE_DIR/UNITREE_SDK2_LIBRARY manually.")
  endif()
endif()

# ============================================================
# ── 头文件路径 ──
# ============================================================
include_directories(
  include
  ${EIGEN3_INCLUDE_DIRS}
)

if(G1_REAL_ROBOT AND UNITREE_DDS_INCLUDE_DIR)
  include_directories(${UNITREE_DDS_INCLUDE_DIR})
endif()

# ============================================================
# ── 可执行文件 1：执行接口节点（RL 部署链核心）──
# ============================================================
add_executable(robot_interface_node
  src/robot_interface_node.cpp
  src/g1_arm_sdk_bridge.cpp
)

ament_target_dependencies(robot_interface_node
  rclcpp
  trajectory_msgs
  sensor_msgs
  std_srvs
)
target_link_libraries(robot_interface_node
  yaml-cpp
)

# [NX only] Unitree SDK2 头文件 + 链接
# SDK2 自带新版 CycloneDDS (v0.11+) 头文件，BEFORE 确保优先于 ROS2 Foxy 旧版 (v0.10)
if(G1_REAL_ROBOT)
  if(DDS_C_INCLUDE_DIR)
    target_include_directories(robot_interface_node BEFORE PRIVATE ${DDS_C_INCLUDE_DIR})
  endif()
  if(DDS_CXX_INCLUDE_DIR)
    target_include_directories(robot_interface_node BEFORE PRIVATE ${DDS_CXX_INCLUDE_DIR})
  endif()
  target_link_libraries(robot_interface_node
    ${UNITREE_SDK2_LIBRARY}
    ${DDS_CXX_LIBRARY}
    ${DDS_C_LIBRARY}
  )
endif()

install(TARGETS robot_interface_node
  DESTINATION lib/${PROJECT_NAME}
)

# ============================================================
# ── 可执行文件 3：Arm_Move Action Server ──
# ============================================================
add_executable(arm_move_action_server
  src/arm_move_action_server.cpp
)

ament_target_dependencies(arm_move_action_server
  rclcpp
  rclcpp_action
  geometry_msgs
  trajectory_msgs
  sensor_msgs
  tf2_ros
  tf2_msgs
)
# 链接生成的 action 接口
target_link_libraries(arm_move_action_server
  ${PROJECT_NAME}__rosidl_typesupport_cpp
)

install(TARGETS arm_move_action_server
  DESTINATION lib/${PROJECT_NAME}
)

# ============================================================
# ── RL 策略节点：python 版（本项目 Isaac 语义）──
# ============================================================
# rl_policy_node.py + deploy_contract.py + target_publisher.py 随 scripts/ 安装，
# launch 用 python3 直接启动。老 C++ 版 rl_policy_node.cpp 为 MuJoCo 训练语义，
# 本项目不复用（obs/动作语义不同），故不编译。

# ============================================================
# ── 安装配置文件 ──
# ============================================================
install(DIRECTORY
  config
  urdf
  launch
  meshes
  scripts
  DESTINATION share/${PROJECT_NAME}
)

# ============================================================
# ── ament 导出 ──
# ============================================================
ament_export_dependencies(
  rclcpp
  rclcpp_action
  geometry_msgs
  trajectory_msgs
  sensor_msgs
  yaml-cpp
)

ament_package()
