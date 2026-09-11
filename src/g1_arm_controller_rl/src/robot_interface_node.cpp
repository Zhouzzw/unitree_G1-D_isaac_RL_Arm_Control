// SPDX-License-Identifier: Apache-2.0
// ============================================================
// robot_interface_node.cpp — 执行接口节点（Isaac RL 部署链）
//
// 复制自 G1D_Arm_RL_ws/src/g1_arm_controller（老 MuJoCo 项目）适配：
//   订阅话题改为分臂 _L（对齐本项目 deploy_contract.TOPIC_TRAJECTORY_LEFT）
//
// 职责:
//   1. 接收 /planned_joint_trajectory_L → 安全校验 → 插值 → 下发
//   2. 50Hz 控制循环（逐点追踪 + 状态反馈）
//   3. 关节限位 / 速度保护
//   4. sim 模式: 发布到 Gz arms_both_controller
//   5. real 模式: DDS → rt/lowcmd → G1-D 真机
//
// 编译:
//   开发机: colcon build → sim 模式可用
//   NX:     colcon build --cmake-args -DG1_REAL_ROBOT=ON → 双模式
// ============================================================

#include "g1_arm_controller_rl/robot_interface_node.hpp"

#include <cmath>
#include <fstream>
#include <chrono>
#include <thread>
#include <algorithm>

#include <yaml-cpp/yaml.h>


namespace
{
  /// 路点时间戳 → 浮点秒
  inline double point_time(const builtin_interfaces::msg::Duration &d)
  {
    return static_cast<double>(d.sec) + static_cast<double>(d.nanosec) * 1e-9;
  }
} // anonymous namespace


namespace g1_arm_controller
{
// ═══════════════════════════════════════════════════════════
// RobotInterfaceNode
// ═══════════════════════════════════════════════════════════

// ============================================================
// 构造函数
// ============================================================
RobotInterfaceNode::RobotInterfaceNode()
  : Node("robot_interface_node")
  , current_traj_index_(0)
  , is_executing_(false)
{
  // ── 参数 ──
  this->declare_parameter<std::string>("robot_mode", "sim");
  this->declare_parameter<std::string>("arm_side", "left");
  this->declare_parameter<double>("control_rate", 50.0);
  this->declare_parameter<double>("velocity_limit_rad_s", 0.5);
  this->declare_parameter<bool>("velocity_scale_enable", false);
  this->declare_parameter<std::string>("joint_limits_file", "");
  this->declare_parameter<bool>("publish_idle_state", false);
  this->declare_parameter<std::string>("dds_network_if", "eth0");

  robot_mode_          = this->get_parameter("robot_mode").as_string();
  arm_side_            = this->get_parameter("arm_side").as_string();
  control_rate_        = this->get_parameter("control_rate").as_double();
  velocity_limit_rad_s_ = this->get_parameter("velocity_limit_rad_s").as_double();
  velocity_scale_enable_ = this->get_parameter("velocity_scale_enable").as_bool();
  publish_idle_state_  = this->get_parameter("publish_idle_state").as_bool();
  dds_network_if_       = this->get_parameter("dds_network_if").as_string();

  // ── 18 个规划活动关节（左臂7 + 左夹爪2 + 右臂7 + 右夹爪2）──
  joint_names_ = {
    "left_shoulder_pitch_joint",  "left_shoulder_roll_joint",  "left_shoulder_yaw_joint",
    "left_elbow_joint",           "left_wrist_roll_joint",     "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",       "left_dex1_1_Joint1_1",      "left_dex1_1_Joint2_1",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint",          "right_wrist_roll_joint",    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",      "right_dex1_1_Joint1_1",     "right_dex1_1_Joint2_1"
  };

  // ── 加载限位 ──
  loadJointLimits();

  // ── 通信接口 ──
  traj_sub_ = this->create_subscription<trajectory_msgs::msg::JointTrajectory>(
    "/planned_joint_trajectory_L", rclcpp::QoS(10),
    [this](const trajectory_msgs::msg::JointTrajectory::SharedPtr msg) {
      this->onPlannedTrajectory(msg);
    });

  js_pub_ = this->create_publisher<sensor_msgs::msg::JointState>(
    "/joint_states", rclcpp::QoS(10));

  ctrl_traj_pub_ = this->create_publisher<trajectory_msgs::msg::JointTrajectory>(
    "/arms_both_controller/joint_trajectory", rclcpp::QoS(10));

  // ── 50Hz 控制循环 ──
  int timer_period_ms = static_cast<int>(1000.0 / control_rate_);
  control_timer_ = this->create_wall_timer(
    std::chrono::milliseconds(timer_period_ms),
    [this]() { this->onControlTimer(); });

  // ── real 模式: 初始化 DDS 链路 ──
  if (robot_mode_ == "real")
  {
    if (!initRealRobot())
    {
      RCLCPP_ERROR(this->get_logger(),
        "Real robot init FAILED! Check: "
        "(1) Is G1-D powered on? "
        "(2) Is the arm SDK running? "
        "(3) Are DDS domains matched?");
    }
  }

  // ── /soft_stop 服务：上层程序化触发软停（real 模式有意义，sim 也注册便于接口统一）──
  soft_stop_srv_ = this->create_service<std_srvs::srv::SetBool>(
    "/soft_stop",
    [this](const std_srvs::srv::SetBool::Request::SharedPtr req,
           std_srvs::srv::SetBool::Response::SharedPtr res) {
      this->On_Soft_Stop_Service(req, res);
    });

  RCLCPP_INFO(this->get_logger(),
    "RobotInterfaceNode ready. "
    "Mode: %s, Arm: %s, Control rate: %.1f Hz, Vel limit: %.2f rad/s",
    robot_mode_.c_str(), arm_side_.c_str(), control_rate_, velocity_limit_rad_s_);
}

// ============================================================
// initRealRobot() — 初始化 DDS 真机链路
// ============================================================
bool RobotInterfaceNode::initRealRobot()
{
  sdk_bridge_ = std::make_unique<G1ArmSdkBridge>();

  if (!sdk_bridge_->init(arm_side_, dds_network_if_))
  {
    RCLCPP_ERROR(this->get_logger(), "G1ArmSdkBridge::init() FAILED");
    sdk_bridge_.reset();
    return false;
  }

  // ★ 标定 hang：使能前 weight=0，手臂纯重力自然下垂，此刻冻结 7 关节为安全下垂位。
  //   必须在 enableArm() 之前——使能后手臂有阻尼 hold，再标定就不纯了。
  if (!Calibrate_Hang_Positions())
  {
    RCLCPP_WARN(this->get_logger(),
      "Hang 标定失败，软停将用全零兜底（不安全，请检查 state 回读）");
    safe_hang_positions_.assign(G1ArmSdkBridge::ARM_JOINT_COUNT, 0.0);
  }

  RCLCPP_INFO(this->get_logger(),
    "DDS link established. Enabling arm (weight 0→1)...");

  // 启动手臂（weight 渐变 0→1，约 2s）
  // 注意: enableArm() 内部阻塞 ~2s，如果介意可以在独立线程中执行
  sdk_bridge_->enableArm();

  return true;
}

// ============================================================
// Calibrate_Hang_Positions() — 标定自然下垂态
//
// 调用时机: initRealRobot() 内，bridge.init() 之后、enableArm() 之前。
//   此时 weight=0，手臂不受伺服约束，纯靠重力自然下垂，
//   读到的 7 关节角即真实 hang —— 软停的安全终态。
// ============================================================
bool RobotInterfaceNode::Calibrate_Hang_Positions()
{
  // bridge.init() 内部已等首帧 rt/lowstate，但 readJointState 依赖
  // state_updated 标志（每次读后清零），这里给一点重试余量确保读到。
  for (int i = 0; i < 5 && !sdk_bridge_->readJointState(safe_hang_positions_); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(20));

  if (safe_hang_positions_.size() != static_cast<size_t>(G1ArmSdkBridge::ARM_JOINT_COUNT))
  {
    RCLCPP_ERROR(this->get_logger(),
      "Hang 标定: readJointState 未返回 7 关节 (got %zu)",
      safe_hang_positions_.size());
    return false;
  }

  // sanity 检查：shoulder_pitch 下垂应偏负（手臂自然垂下）。
  // 落在预期范围外（如手臂被架在架子上）只打警告不阻止 —— 调试期灵活。
  // 阈值保守：[-3.2, 0.5] rad 覆盖正常下垂，超出仅提示。
  if (safe_hang_positions_[0] < -3.2 || safe_hang_positions_[0] > 0.5)
  {
    RCLCPP_WARN(this->get_logger(),
      "Hang 标定: shoulder_pitch=%.3f rad 落在预期下垂范围 [-3.2, 0.5] 外，"
      "可能手臂被架住/被手持；软停仍将用此值（调试期不阻止）",
      safe_hang_positions_[0]);
  }

  hang_calibrated_ = true;
  RCLCPP_INFO(this->get_logger(),
    "Hang 标定完成（使能前自然下垂态）: "
    "[%.3f, %.3f, %.3f, %.3f, %.3f, %.3f, %.3f]",
    safe_hang_positions_[0], safe_hang_positions_[1], safe_hang_positions_[2],
    safe_hang_positions_[3], safe_hang_positions_[4], safe_hang_positions_[5],
    safe_hang_positions_[6]);
  return true;
}

// ============================================================
// Run_Soft_Stop() — 软停状态机主体（SIGINT 和 /soft_stop 服务共用）
//
// Phase 1: 关节空间线性插值 current→hang，限速 0.5 rad/s，上限 3s
//          50Hz 喂 sendJointCommandRaw(lerp, weight=1) —— 伺服全程在线
// Phase 2: 到 hang 后 weight 1→0 渐降（~2s），位置锁 hang
//          到低能态再撒手，不坠落
//
// 自包含、不依赖 onControlTimer、不依赖 motion_planning 存活。
// 开头置 soft_stopping_=true 互斥 onControlTimer。
// ============================================================
void RobotInterfaceNode::Run_Soft_Stop()
{
  // fprintf(stderr) 而非 RCLCPP: SIGINT 路径已先调 rclcpp::shutdown() 停 timer，
  // logger 不可用。stderr 两种路径均可靠。
  if (!sdk_bridge_ || !sdk_bridge_->isConnected())
  {
    fprintf(stderr, "[Soft stop] 跳过: DDS 链路不可用\n");
    return;
  }

  if (!hang_calibrated_)
  {
    fprintf(stderr, "[Soft stop] hang 未标定，用全零兜底\n");
    safe_hang_positions_.assign(G1ArmSdkBridge::ARM_JOINT_COUNT, 0.0);
  }

  soft_stopping_ = true;

  // 读取当前关节作为缓降起点
  std::vector<double> current;
  if (!sdk_bridge_->readJointState(current) ||
      current.size() != static_cast<size_t>(G1ArmSdkBridge::ARM_JOINT_COUNT))
  {
    current = (hold_positions_.size() == static_cast<size_t>(G1ArmSdkBridge::ARM_JOINT_COUNT))
              ? hold_positions_ : safe_hang_positions_;
    fprintf(stderr, "[Soft stop] 当前位读取失败，用 hold/hang 兜底\n");
  }

  // Phase 1: 主动缓降 current → hang（50Hz 发帧，伺服在线）
  double max_delta = 0.0;
  for (int j = 0; j < G1ArmSdkBridge::ARM_JOINT_COUNT; ++j)
  {
    double d = std::abs(current[j] - safe_hang_positions_[j]);
    if (d > max_delta) max_delta = d;
  }
  double T_sec = std::min(3.0, max_delta / 0.5);
  const int STEPS = std::max(1, static_cast<int>(T_sec / 0.02));
  const auto STEP_MS = std::chrono::milliseconds(20);

  fprintf(stderr,
    "[Soft stop] Phase 1 缓降 (max_delta=%.2f rad, %d steps, %.2fs)...\n",
    max_delta, STEPS, T_sec);

  for (int i = 0; i <= STEPS; ++i)
  {
    float alpha = static_cast<float>(i) / STEPS;
    std::vector<double> cmd(G1ArmSdkBridge::ARM_JOINT_COUNT);
    for (int j = 0; j < G1ArmSdkBridge::ARM_JOINT_COUNT; ++j)
      cmd[j] = current[j] + (safe_hang_positions_[j] - current[j]) * alpha;

    sdk_bridge_->sendJointCommandRaw(cmd, G1ArmSdkBridge::KP_DEFAULT,
                                     G1ArmSdkBridge::KD_DEFAULT, 1.0f);
    std::this_thread::sleep_for(STEP_MS);
  }

  // Phase 2: weight 1→0 渐降失能（到低能态再撒手）
  const int WSTEPS = 100;
  fprintf(stderr, "[Soft stop] Phase 2 失能 (weight 1→0, %d steps, 2.0s)...\n", WSTEPS);

  for (int i = WSTEPS; i >= 0; --i)
  {
    float w = static_cast<float>(i) / WSTEPS;
    sdk_bridge_->sendJointCommandRaw(safe_hang_positions_,
                                     G1ArmSdkBridge::KP_DEFAULT,
                                     G1ArmSdkBridge::KD_DEFAULT, w);
    std::this_thread::sleep_for(STEP_MS);
  }

  soft_stopping_ = false;
  soft_stopped_ = true;
  fprintf(stderr, "[Soft stop] 完成 —— 手臂已在自然下垂位缓慢失能\n");
}

// ============================================================
// On_Soft_Stop_Service() — /soft_stop 服务回调（上层程序化触发）
//
// data=true  → 执行软停，跑完节点保持存活进 disabled 态
// data=false → 返回未实现提示（恢复使能请重启 launch）
// sim 模式   → 直接返回 "sim 模式无需软停"
// ============================================================
void RobotInterfaceNode::On_Soft_Stop_Service(
  const std_srvs::srv::SetBool::Request::SharedPtr req,
  std_srvs::srv::SetBool::Response::SharedPtr res)
{
  if (!req->data)
  {
    res->success = false;
    res->message = "soft_start 未实现，请重启 launch 重新使能";
    return;
  }

  if (robot_mode_ != "real")
  {
    res->success = false;
    res->message = "sim 模式无需软停";
    return;
  }

  fprintf(stderr, "[Soft stop] /soft_stop 服务触发，执行软停...\n");
  Run_Soft_Stop();
  res->success = true;
  res->message = "soft stop 完成，手臂在 hang 位失能";
}

// ============================================================
// onPlannedTrajectory() — 轨迹接收入口
// ============================================================
void RobotInterfaceNode::onPlannedTrajectory(
  const trajectory_msgs::msg::JointTrajectory::SharedPtr msg)
{
  // ── 校验1: 最少 2 点 ──
  if (!msg || msg->points.size() < 2)
  {
    RCLCPP_WARN(this->get_logger(),
      "REJECTED: < 2 points (%zu)", msg ? msg->points.size() : 0);
    return;
  }

  // ── 校验2: 执行中 → 替换执行（流式控制语义）──
  // rl_policy_node 是 50Hz 流式控制器，每帧发最新 2 点轨迹（p0=当前真机位，
  // p1=新目标）。执行中若拒收会丢弃最新指令，导致跟踪滞后/漂移。
  // 改为替换：新轨迹无缝接管（旧轨迹剩余点丢弃，无跳变因 p0 是当前位）。
  const bool replacing = is_executing_;
  if (replacing)
  {
    RCLCPP_DEBUG(this->get_logger(),
      "Replacing executing trajectory with newer one");
    is_executing_ = false;  // 解除执行态，下方重新接管
  }

  // ── 校验3: 限位 + 速度 ──
  if (!checkJointLimits(*msg))
  {
    RCLCPP_ERROR(this->get_logger(), "REJECTED: joint limit violation");
    return;
  }

  // 低速测试模式: 超速轨迹等比缩放（慢速能动），而非硬拒绝
  if (velocity_scale_enable_)
  {
    scaleVelocityToLimit(*const_cast<trajectory_msgs::msg::JointTrajectory*>(msg.get()));
    RCLCPP_INFO(this->get_logger(),
      "velocity_scale_enable: 轨迹已等比缩放到 ≤%.3f rad/s", velocity_limit_rad_s_);
  }
  if (!checkVelocityLimits(*msg))
  {
    RCLCPP_ERROR(this->get_logger(), "REJECTED: velocity limit violation");
    return;
  }

  // ── 插值到控制频率 ──
  trajectory_msgs::msg::JointTrajectory interpolated =
    interpolateToControlRate(*msg, control_rate_);

  RCLCPP_INFO_THROTTLE(this->get_logger(),*(this->get_clock()), 1000,
    "Accepted: %zu joints × %zu pts → interpolated %zu pts",
    msg->joint_names.size(), msg->points.size(), interpolated.points.size());

  // ── sim 模式: 发布到 Gz 控制器 ──
  if (robot_mode_ == "sim")
  {
    trajectory_msgs::msg::JointTrajectory ctrl_traj =
      buildControllerTrajectory(interpolated);
    ctrl_traj_pub_->publish(ctrl_traj);
  }

  // ── 缓存轨迹（sim 和 real 都用 onControlTimer 追踪进度）──
  active_trajectory_ = interpolated;
  // ★ 流式替换时跳过 p0（当前真机位，机器人已在彼处），直接从 p1 开始下发。
  //   否则 rl_policy 每帧 2 点替换、robot 逐点消费（同为 50Hz），每次都在
  //   index=0 处被打断 → p1 永远轮不到 → 机械臂只发 p0（持位）微颤不动。
  current_traj_index_ = replacing ? 1 : 0;
  is_executing_ = true;
  hold_positions_.clear();  // 新轨迹到达，清空旧保持位
}

// ============================================================
// onControlTimer() — 50Hz 控制循环
// ============================================================
void RobotInterfaceNode::onControlTimer()
{
  // ── 软停互斥保护 ──
  // 软停状态机运行中（Run_Soft_Stop 正在 50Hz 自循环发帧）或已完成（节点进
  // disabled 态），onControlTimer 不再发帧，避免和软停抢 rt/lowcmd publisher。
  if (soft_stopping_.load() || soft_stopped_.load())
    return;

  // ── real 模式: 始终回读 DDS 状态（无论是否有轨迹在执行）──
  if (robot_mode_ == "real")
  {
    // 空闲时：保持最后目标位置（防止手臂松弛下垂）
    if (!is_executing_ || active_trajectory_.points.empty())
    {
      if (hold_positions_.size() == 7 && sdk_bridge_ && sdk_bridge_->isConnected())
        sdk_bridge_->sendJointCommand(hold_positions_);  // 持续发送保持位置
      readAndPublishJointState();
      return;
    }

    // 执行完成 → 保存最后位置用于持续保持
    if (current_traj_index_ >= active_trajectory_.points.size())
    {
      // 保存最后一帧目标位置，空闲态持续发送防止手臂下垂
      hold_positions_ = active_trajectory_.points.back().positions;
      RCLCPP_INFO(this->get_logger(), "Trajectory execution complete. Holding position.");
      is_executing_ = false;
      readAndPublishJointState();
      return;
    }

    // DDS 链路异常检查
    if (!sdk_bridge_ || !sdk_bridge_->isConnected())
    {
      RCLCPP_ERROR(this->get_logger(),
        "DDS link lost mid-trajectory! Aborting.");
      is_executing_ = false;
      return;
    }

    // 逐点下发轨迹
    const auto& pt = active_trajectory_.points[current_traj_index_];

    std::vector<double> cmd_7dof(pt.positions.size());
    for (size_t j = 0; j < pt.positions.size(); ++j)
      cmd_7dof[j] = pt.positions[j];

    sendJointCommandToReal(cmd_7dof);
    readAndPublishJointState();
    current_traj_index_++;
    return;
  }

  // ── sim 模式 ──
  // ── 空闲态 ──
  if (!is_executing_ || active_trajectory_.points.empty())
  {
    if (publish_idle_state_)
    {
      auto js_msg = sensor_msgs::msg::JointState();
      js_msg.header.stamp = this->now();
      js_msg.name = joint_names_;
      js_msg.position.resize(joint_names_.size(), 0.0);

      for (size_t i = 0; i < joint_names_.size(); i++)
      {
        if (joint_names_[i].find("dex1_1") != std::string::npos)
          js_msg.position[i] = -0.01;
      }
      js_pub_->publish(js_msg);
    }
    return;
  }

  // ── 执行完成 ──
  if (current_traj_index_ >= active_trajectory_.points.size())
  {
    RCLCPP_INFO(this->get_logger(), "Trajectory execution complete.");
    is_executing_ = false;
    return;
  }

  // sim 模式: 空循环追踪（Gz 控制器自行执行轨迹）
  current_traj_index_++;
}

// ============================================================
// sendJointCommandToReal() — DDS 逐点下发
// ============================================================
void RobotInterfaceNode::sendJointCommandToReal(
  const std::vector<double>& positions_7dof)
{
  if (!sdk_bridge_)
    return;

  sdk_bridge_->sendJointCommand(positions_7dof);
}

// ============================================================
// readAndPublishJointState() — DDS 读取状态 → ROS2 发布
// ============================================================
void RobotInterfaceNode::readAndPublishJointState()
{
  if (!sdk_bridge_)
    return;

  std::vector<double> pos_7dof;
  std::vector<double> vel_7dof;
  if (!sdk_bridge_->readJointState(pos_7dof, &vel_7dof))
    return;  // 无新数据，跳过发布

  auto js_msg = sensor_msgs::msg::JointState();
  js_msg.header.stamp = this->now();

  // 只发布 7 个手臂关节（与轨迹关节名对齐）
  // 完整 18 关节需等 DDS 状态包含夹爪后扩展
  js_msg.name = {
    "left_shoulder_pitch_joint",  "left_shoulder_roll_joint",  "left_shoulder_yaw_joint",
    "left_elbow_joint",           "left_wrist_roll_joint",     "left_wrist_pitch_joint",
    "left_wrist_yaw_joint"
  };

  // 如果当前是右臂模式，替换为右臂关节名
  if (arm_side_ == "right")
  {
    js_msg.name = {
      "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
      "right_elbow_joint",          "right_wrist_roll_joint",    "right_wrist_pitch_joint",
      "right_wrist_yaw_joint"
    };
  }

  js_msg.position = pos_7dof;
  js_msg.velocity = vel_7dof;  // 速度（rl_policy obs 的 dq 需要，训练含速度观测）
  js_pub_->publish(js_msg);
}

// ============================================================
// buildControllerTrajectory() — 单臂7关节 → 双臂14关节
// ============================================================
trajectory_msgs::msg::JointTrajectory RobotInterfaceNode::buildControllerTrajectory(
  const trajectory_msgs::msg::JointTrajectory &input)
{
  trajectory_msgs::msg::JointTrajectory out;

  // 控制器固定 14 关节顺序
  out.joint_names = {
    "left_shoulder_pitch_joint",  "left_shoulder_roll_joint",  "left_shoulder_yaw_joint",
    "left_elbow_joint",           "left_wrist_roll_joint",     "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint",          "right_wrist_roll_joint",    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint"
  };

  // 输入关节名→索引映射
  std::map<std::string, size_t> input_idx;
  for (size_t i = 0; i < input.joint_names.size(); i++)
    input_idx[input.joint_names[i]] = i;

  for (const auto &pt : input.points)
  {
    trajectory_msgs::msg::JointTrajectoryPoint ctrl_pt;
    ctrl_pt.positions.resize(14, 0.0);
    ctrl_pt.time_from_start = pt.time_from_start;

    for (size_t j = 0; j < 14; j++)
    {
      auto it = input_idx.find(out.joint_names[j]);
      if (it != input_idx.end() && it->second < pt.positions.size())
        ctrl_pt.positions[j] = pt.positions[it->second];
    }
    out.points.push_back(ctrl_pt);
  }

  RCLCPP_INFO(this->get_logger(),
    "Controller trajectory: %zu joints × %zu pts",
    out.joint_names.size(), out.points.size());
  return out;
}

// ============================================================
// checkJointLimits() — 软限位检查
//
// 只检查 pt[1..]（命令点）。pt[0] 是 p0=当前真机反馈位，机器人已物理
// 在那里——若 p0 因伺服过冲越过软限位而被拒，整条轨迹拒绝、死锁
// （策略继续发、反馈继续超限、永远动不了）。安全由命令点承担。
// ============================================================
bool RobotInterfaceNode::checkJointLimits(
  const trajectory_msgs::msg::JointTrajectory &traj)
{
  for (size_t i = 1; i < traj.points.size(); i++)
  {
    for (size_t j = 0; j < traj.joint_names.size() && j < traj.points[i].positions.size(); j++)
    {
      auto it = soft_limits_.find(traj.joint_names[j]);
      if (it == soft_limits_.end())
        continue;

      double angle = traj.points[i].positions[j];
      double lower = it->second.first;
      double upper = it->second.second;

      // 容差 1e-4 rad (~0.006°)：吸收训练限位(MJCF 1.61443)与部署限位
      // (yaml 1.614429558) 的微小不一致（策略允许上限比 yaml 大 4.4e-7）。
      // 策略输出打满上极限属合法（训练 clip 到同值），仅放行边界浮点差，
      // 真实超限（>0.1°）仍拦截。
      const double kLimitTol = 1e-4;
      if (angle < lower - kLimitTol || angle > upper + kLimitTol)
      {
        RCLCPP_ERROR(this->get_logger(),
          "Joint '%s' @ pt[%zu]: %.4f rad ∉ [%.4f, %.4f]",
          traj.joint_names[j].c_str(), i, angle, lower, upper);
        return false;
      }
    }
  }
  return true;
}

// ============================================================
// checkVelocityLimits() — 速度检查
//
// 对 RL 流式轨迹（2 点快照：p0=当前位, p1=绝对目标）跳过速度硬拒。
//   流式轨迹的 p1 是"目标快照"（绝对 q_target），p1−p0 = q_target−q_ 是
//   追赶差距而非每帧增量，按差距算速度会远超限速误拒（历史踩坑）。
//   机械臂实际速度由 rl_policy 内部限速累积（每帧 ≤ limit·dt）保证。
// 对非流式轨迹（≥3 点，传统插值轨迹）保留速度检查。
// ============================================================
bool RobotInterfaceNode::checkVelocityLimits(
  const trajectory_msgs::msg::JointTrajectory &traj)
{
  if (traj.points.size() < 2)
    return true;

  // RL 流式轨迹特征：2 点，p1 时间戳很短（≤1 个控制周期）
  // → 目标快照，跳过速度检查（安全由 rl_policy 限速累积承担）
  if (traj.points.size() == 2 &&
      point_time(traj.points[1].time_from_start) <= 2.0 / control_rate_)
  {
    return true;
  }

  for (size_t j = 0; j < traj.joint_names.size(); j++)
  {
    for (size_t i = 1; i < traj.points.size(); i++)
    {
      if (j >= traj.points[i].positions.size() ||
          j >= traj.points[i - 1].positions.size())
        continue;

      double dt = point_time(traj.points[i].time_from_start) -
                  point_time(traj.points[i - 1].time_from_start);
      if (dt <= 0.0)
        continue;

      double vel = std::abs(traj.points[i].positions[j] -
                            traj.points[i - 1].positions[j]) / dt;

      if (vel > velocity_limit_rad_s_ + 1e-4)
      {
        RCLCPP_ERROR(this->get_logger(),
          "Joint '%s' @ pt[%zu→%zu]: %.3f rad/s > %.3f rad/s",
          traj.joint_names[j].c_str(), i - 1, i, vel, velocity_limit_rad_s_);
        return false;
      }
    }
  }
  return true;
}

// ============================================================
// scaleVelocityToLimit() — 等比缩放超速轨迹到限速内
//
// 低速测试用（velocity_scale_enable=true 时调用）:
//   策略输出平均 0.48 rad/s、峰值 7.5 rad/s，若用硬拒绝会把大部分
//   轨迹直接丢弃（机械臂不动）。此函数把超速轨迹等比缩到限速内，
//   机械臂慢速但能动地完成动作。
//
// 语义: robot_interface 逐点推进（每 50Hz tick 发一个点，不按时间戳），
//       故缩放点间位置增量（不是时间轴）——增量/scale 即速度/scale。
//       实现: 首点作为轨迹起点，其余点相对首点的位移整体除以 scale
//       （保持轨迹形状，rl_policy_node 每帧 2 点，等价单段缩放）。
// ============================================================
void RobotInterfaceNode::scaleVelocityToLimit(
  trajectory_msgs::msg::JointTrajectory &traj)
{
  if (traj.points.size() < 2 || velocity_limit_rad_s_ <= 0.0)
    return;

  // 1. 计算整条轨迹所有关节段的最大速度（与 checkVelocityLimits 同口径）
  double max_vel = 0.0;
  for (size_t j = 0; j < traj.joint_names.size(); j++)
  {
    for (size_t i = 1; i < traj.points.size(); i++)
    {
      if (j >= traj.points[i].positions.size() ||
          j >= traj.points[i - 1].positions.size())
        continue;

      double dt = point_time(traj.points[i].time_from_start) -
                  point_time(traj.points[i - 1].time_from_start);
      if (dt <= 0.0)
        continue;

      double vel = std::abs(traj.points[i].positions[j] -
                            traj.points[i - 1].positions[j]) / dt;
      max_vel = std::max(max_vel, vel);
    }
  }

  if (max_vel <= velocity_limit_rad_s_ + 1e-6)
    return;  // 未超速，无需缩放

  double scale = max_vel / velocity_limit_rad_s_;

  // 2. 相对首点整体等比缩放（首点保持为轨迹起点）
  const auto & base = traj.points.front().positions;
  for (size_t i = 1; i < traj.points.size(); i++)
  {
    auto & pt = traj.points[i];
    for (size_t j = 0; j < pt.positions.size(); j++)
    {
      if (j < base.size())
        pt.positions[j] = base[j] + (pt.positions[j] - base[j]) / scale;
    }
  }
  RCLCPP_INFO(this->get_logger(),
    "velocity scaled: max=%.3f rad/s → %.3f rad/s (×%.2f)",
    max_vel, velocity_limit_rad_s_, scale);
}

// ============================================================
// interpolateToControlRate() — 轨迹插值到 50Hz
// ============================================================
trajectory_msgs::msg::JointTrajectory RobotInterfaceNode::interpolateToControlRate(
  const trajectory_msgs::msg::JointTrajectory &input, double rate)
{
  trajectory_msgs::msg::JointTrajectory output;
  output.joint_names = input.joint_names;
  if (input.points.empty())
    return output;

  double dt_control = 1.0 / rate;
  size_t num_joints = input.joint_names.size();
  size_t input_idx = 0;

  double total_time = point_time(input.points.back().time_from_start);

  for (double t = 0.0; t <= total_time + 1e-9; t += dt_control)
  {
    // 推进到 t 所在区间
    while (input_idx < input.points.size() &&
           point_time(input.points[input_idx].time_from_start) < t)
      input_idx++;

    trajectory_msgs::msg::JointTrajectoryPoint pt;
    pt.positions.resize(num_joints);

    if (input_idx == 0)
    {
      for (size_t j = 0; j < num_joints; j++)
        pt.positions[j] = input.points[0].positions[j];
    }
    else if (input_idx >= input.points.size())
    {
      for (size_t j = 0; j < num_joints; j++)
        pt.positions[j] = input.points.back().positions[j];
    }
    else
    {
      double t_prev = point_time(input.points[input_idx - 1].time_from_start);
      double t_next = point_time(input.points[input_idx].time_from_start);
      double ratio = (t_next - t_prev > 0.0) ? (t - t_prev) / (t_next - t_prev) : 0.0;

      for (size_t j = 0; j < num_joints; j++)
      {
        pt.positions[j] = input.points[input_idx - 1].positions[j] +
                          (input.points[input_idx].positions[j] -
                           input.points[input_idx - 1].positions[j]) * ratio;
      }
    }

    int sec = static_cast<int>(t);
    int nsec = static_cast<int>((t - sec) * 1e9);
    pt.time_from_start = rclcpp::Duration(sec, nsec);
    output.points.push_back(pt);
  }

  return output;
}

// ============================================================
// sendTrajectoryToRobot() — 轨迹下发（桩函数）
//
// sim 模式: 由 onPlannedTrajectory → buildControllerTrajectory → ctrl_traj_pub_ 完成
// real 模式: 由 onControlTimer 逐点 sendJointCommand 完成
// ============================================================
bool RobotInterfaceNode::sendTrajectoryToRobot(
  const trajectory_msgs::msg::JointTrajectory &traj)
{
  RCLCPP_INFO(this->get_logger(),
    "Trajectory queued: %zu pts, %.1f s",
    traj.points.size(),
    traj.points.empty() ? 0.0 : point_time(traj.points.back().time_from_start));
  return true;
}

// ============================================================
// loadJointLimits() — 加载关节软限位
// ============================================================
void RobotInterfaceNode::loadJointLimits()
{
  std::string yaml_path = this->get_parameter("joint_limits_file").as_string();
  bool loaded = false;

  // 优先从 YAML 文件加载
  if (!yaml_path.empty())
  {
    try
    {
      YAML::Node config = YAML::LoadFile(yaml_path);
      if (config["joint_limits"])
      {
        for (const auto &kv : config["joint_limits"])
        {
          std::string name = kv.first.as<std::string>();
          double lower = kv.second["soft_lower"].as<double>();
          double upper = kv.second["soft_upper"].as<double>();
          soft_limits_[name] = {lower, upper};
        }
        loaded = true;
        RCLCPP_INFO(this->get_logger(),
          "Joint limits from YAML: %s (%zu joints)",
          yaml_path.c_str(), soft_limits_.size());
      }
    }
    catch (const std::exception &e)
    {
      RCLCPP_WARN(this->get_logger(),
        "YAML load failed '%s': %s. Using hardcoded fallback.",
        yaml_path.c_str(), e.what());
    }
  }

  // 回退: 硬编码 18 关节（硬件限位 × 0.9）
  if (!loaded)
  {
    soft_limits_["left_shoulder_pitch_joint"]  = {-3.089, 2.670};
    soft_limits_["left_shoulder_roll_joint"]   = {-1.588, 2.252};
    soft_limits_["left_shoulder_yaw_joint"]    = {-2.618, 2.618};
    soft_limits_["left_elbow_joint"]           = {-1.047, 2.094};
    soft_limits_["left_wrist_roll_joint"]      = {-1.972, 1.972};
    soft_limits_["left_wrist_pitch_joint"]     = {-1.614, 1.614};
    soft_limits_["left_wrist_yaw_joint"]       = {-1.614, 1.614};

    soft_limits_["right_shoulder_pitch_joint"]  = {-3.089, 2.670};
    soft_limits_["right_shoulder_roll_joint"]   = {-2.252, 1.588};
    soft_limits_["right_shoulder_yaw_joint"]    = {-2.618, 2.618};
    soft_limits_["right_elbow_joint"]           = {-1.047, 2.094};
    soft_limits_["right_wrist_roll_joint"]      = {-1.972, 1.972};
    soft_limits_["right_wrist_pitch_joint"]     = {-1.614, 1.614};
    soft_limits_["right_wrist_yaw_joint"]       = {-1.614, 1.614};

    soft_limits_["left_dex1_1_Joint1_1"]   = {-0.018, 0.022};
    soft_limits_["left_dex1_1_Joint2_1"]   = {-0.018, 0.022};
    soft_limits_["right_dex1_1_Joint1_1"]  = {-0.018, 0.022};
    soft_limits_["right_dex1_1_Joint2_1"]  = {-0.018, 0.022};

    RCLCPP_INFO(this->get_logger(),
      "Joint limits from hardcoded: %zu joints (hw_limit × 0.9)",
      soft_limits_.size());
  }
}

} // namespace g1_arm_controller


// ============================================================
// main — 执行接口节点入口
//
// 缓停关键设计: 手动接管 SIGINT，关闭 rclcpp 的 shutdown_on_signal 自动行为。
//   原因: ctrl+c 后进程若立即 shutdown，rt/lowcmd 50Hz 指令流中断 → 电机看门狗
//   超时 → 全关节瞬时失能 → 手臂重力下硬落。需在退出前跑完 Run_Soft_Stop()
//   (缓降到 hang + weight 渐降失能，~3.5s)，再 shutdown。
//
//   rt/lowcmd 走 Unitree SDK 自带 CycloneDDS (ChannelFactory::Init(0))，
//   与 rclcpp context 相互独立 —— rclcpp 未 shutdown 时 SDK publisher 照常发帧。
//
//   第二次 ctrl+c: Sigint_Handler 把 SIGINT 恢复默认处置 → 强制退出（用户显式）。
// ============================================================
namespace
{
  // async-signal-safe: 信号 handler 只操作 atomic，不做任何 I/O/锁操作
  std::atomic<bool> g_sigint_requested{false};

  extern "C" void Sigint_Handler(int sig)
  {
    g_sigint_requested = true;
    // 第二次 ctrl+c → SIG_DFL 默认处置（直接杀进程，跳过软停——用户显式强制）。
    struct sigaction sa;
    sa.sa_handler = SIG_DFL;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT, &sa, nullptr);
  }
} // anonymous namespace

int main(int argc, char** argv)
{
  // rclcpp::init() 会装自己的 SIGINT handler（自动 shutdown）。
  // 用 sigaction 可靠覆盖（不用 std::signal，后者与 sigaction 混用行为不确定）。
  rclcpp::init(argc, argv);

  auto node = std::make_shared<g1_arm_controller::RobotInterfaceNode>();

  {
    struct sigaction sa;
    sa.sa_handler = Sigint_Handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT, &sa, nullptr);
  }

  RCLCPP_INFO(node->get_logger(),
    "Robot interface node started. Mode: %s, Control rate: 50Hz",
    node->get_parameter("robot_mode").as_string().c_str());

  // 自旋：SIGINT 设标志 → 跳出
  while (rclcpp::ok() && !g_sigint_requested.load())
  {
    rclcpp::spin_some(node);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }

  bool real_mode = (node->get_parameter("robot_mode").as_string() == "real");

  if (g_sigint_requested.load() && real_mode)
  {
    // ★ 关键：先 shutdown rclcpp，停掉 onControlTimer 50Hz 循环，
    //   消除与 Run_Soft_Stop 的 DDS 写竞争（两者共用 sdk_bridge_）。
    //   rt/lowcmd 走 Unitree SDK 自有 CycloneDDS，不依赖 rclcpp context。
    rclcpp::shutdown();

    fprintf(stderr, "\n========\n");
    fprintf(stderr, "[SIGINT] 软停启动：缓降到 hang 位 + 失能，约 4s，请勿再按 ctrl+c...\n");
    node->Run_Soft_Stop();
  }
  else
  {
    rclcpp::shutdown();
  }

  return 0;
}
