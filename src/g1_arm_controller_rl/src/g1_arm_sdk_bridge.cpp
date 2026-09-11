// SPDX-License-Identifier: Apache-2.0
// ============================================================
// g1_arm_sdk_bridge.cpp — G1ArmSdkBridge 实现（独立编译单元）
//
// 从 robot_interface_node.cpp 提取，供:
//   - robot_interface_node (生产)
//   - dds_link_test (调试)
// 两者共用同一份编译代码。
// ============================================================

#include "g1_arm_controller_rl/robot_interface_node.hpp"

#include <thread>
#include <chrono>
#include <cstring>

// ═══════════════════════════════════════════════════════════
// [NX only] Unitree DDS SDK — Channel API
// ═══════════════════════════════════════════════════════════
#ifdef G1_REAL_ROBOT

#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

// SDK2 类型别名
using MotorCmd = unitree_hg::msg::dds_::MotorCmd_;
using LowCmd   = unitree_hg::msg::dds_::LowCmd_;
using LowState = unitree_hg::msg::dds_::LowState_;

// ═══════════════════════════════════════════════════════════
// CRC32 — 与 unitree_sdk2 crc32_core 一致
//   多项式: 0x04c11db7
//   对消息体（不含最后一个 uint32 = crc 字段）计算
// ═══════════════════════════════════════════════════════════
static uint32_t Crc32_Core(uint32_t* ptr, uint32_t len)
{
  uint32_t xbit = 0;
  uint32_t data = 0;
  uint32_t CRC32 = 0xFFFFFFFF;
  const uint32_t dwPolynomial = 0x04c11db7;
  for (uint32_t i = 0; i < len; i++)
  {
    xbit = 1u << 31;
    data = ptr[i];
    for (uint32_t bits = 0; bits < 32; bits++)
    {
      if (CRC32 & 0x80000000) { CRC32 <<= 1; CRC32 ^= dwPolynomial; }
      else CRC32 <<= 1;
      if (data & xbit) CRC32 ^= dwPolynomial;
      xbit >>= 1;
    }
  }
  return CRC32;
}
#endif  // G1_REAL_ROBOT


namespace g1_arm_controller
{

// ============================================================
// G1ArmSdkBridge — DDS 真机通信封装
// ============================================================

#ifdef G1_REAL_ROBOT

// ── DDS 内部句柄（opaque ptr 的实际定义）──
struct G1ArmSdkBridge::DdsHandles
{
  unitree::robot::ChannelPublisherPtr<LowCmd>  cmd_publisher;
  unitree::robot::ChannelSubscriberPtr<LowState> state_subscriber;
  LowState latest_state{};
  bool      state_updated{false};
};

G1ArmSdkBridge::G1ArmSdkBridge()
  : dds_(std::make_unique<DdsHandles>())
  , arm_side_("left")
  , joint_index_start_(LEFT_JOINT_START)
  , initialized_(false)
{
  for (int i = 0; i < TOTAL_JOINTS; ++i)
    lock_positions_[i] = 0.0f;
}

G1ArmSdkBridge::~G1ArmSdkBridge()
{
  shutdown();
}

G1ArmSdkBridge::G1ArmSdkBridge(G1ArmSdkBridge&& other) noexcept
  : dds_(std::move(other.dds_))
  , arm_side_(std::move(other.arm_side_))
  , joint_index_start_(other.joint_index_start_)
  , initialized_(other.initialized_)
{
  memcpy(lock_positions_, other.lock_positions_, sizeof(lock_positions_));
  mode_machine_ = other.mode_machine_;
  other.initialized_ = false;
}

G1ArmSdkBridge& G1ArmSdkBridge::operator=(G1ArmSdkBridge&& other) noexcept
{
  if (this != &other) {
    shutdown();
    dds_ = std::move(other.dds_);
    arm_side_ = std::move(other.arm_side_);
    joint_index_start_ = other.joint_index_start_;
    initialized_ = other.initialized_;
    memcpy(lock_positions_, other.lock_positions_, sizeof(lock_positions_));
    mode_machine_ = other.mode_machine_;
    other.initialized_ = false;
  }
  return *this;
}

// ── 关节分类辅助 ──
static bool Is_Leg_Joint(int idx)  { return idx >= 0 && idx <= 11; }
static bool Is_Shoulder_Pitch_Joint(int idx)
{
  // shoulder_pitch (L+R) — 负载最大的近端关节
  return (idx == 15) || (idx == 22);
}
static bool Is_Shoulder_Joint(int idx)
{
  // shoulder_roll (L+R) — 肩部翻滚
  return (idx == 16) || (idx == 23);
}
static bool Is_Elbow_Joint(int idx)
{
  // elbow (L+R) — 二级负载，比 shoulder_yaw 重
  return (idx == 18) || (idx == 25);
}
static bool Is_Wrist_Joint(int idx)
{
  return (idx >= 19 && idx <= 21) || (idx >= 26 && idx <= 28);
}

// ----------------------------------------------------------
// init() — 建立 DDS 通信链路（rt/lowcmd + rt/lowstate）
// ----------------------------------------------------------
bool G1ArmSdkBridge::init(const std::string& arm_side, const std::string& network_if)
{
  arm_side_ = arm_side;

  if (arm_side_ == "left")
    joint_index_start_ = LEFT_JOINT_START;
  else if (arm_side_ == "right")
    joint_index_start_ = RIGHT_JOINT_START;
  else
  {
    RCLCPP_ERROR(rclcpp::get_logger("G1ArmSdkBridge"),
      "Unknown arm_side '%s', defaulting to left", arm_side_.c_str());
    joint_index_start_ = LEFT_JOINT_START;
  }

  try
  {
    // ⚠ 不传网口名，让 CycloneDDS 自动发现所有接口（eth0 + wlan0）。
    //   电机控制器在 eth0 (192.168.123.164)，ROS2 CycloneDDS 配置
    //   不再限制 NetworkInterface，确保 SDK 能自动发现 eth0。
    //   传 "eth0" 会触发 PreconditionNotMetError（SDK 与 ROS2 CycloneDDS 版本冲突）。
    unitree::robot::ChannelFactory::Instance()->Init(0);

    // ⚠ 命令通道: rt/lowcmd (非 rt/arm_sdk!)
    dds_->cmd_publisher.reset(
      new unitree::robot::ChannelPublisher<LowCmd>("rt/lowcmd"));
    dds_->cmd_publisher->InitChannel();

    dds_->state_subscriber.reset(
      new unitree::robot::ChannelSubscriber<LowState>("rt/lowstate"));
    dds_->state_subscriber->InitChannel(
      [this](const void* msg) {
        auto s = static_cast<const LowState*>(msg);
        memcpy(&dds_->latest_state, s, sizeof(LowState));
        dds_->state_updated = true;
      }, 1);

    int wait_count = 0;
    const int max_wait = 30;
    while (!dds_->state_updated && wait_count < max_wait)
    {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      ++wait_count;
    }

    // 保存全部 35 关节位置（用于锁定非臂关节）
    for (int i = 0; i < TOTAL_JOINTS; ++i)
      lock_positions_[i] = static_cast<float>(
        dds_->latest_state.motor_state()[i].q());

    // 读取 mode_machine
    mode_machine_ = dds_->latest_state.mode_machine();

    initialized_ = true;
    RCLCPP_INFO(rclcpp::get_logger("G1ArmSdkBridge"),
      "DDS initialized via Unitree Channel API: "
      "rt/lowcmd (cmd) + rt/lowstate (state), "
      "arm=%s (indices %d-%d), state_received=%s, mode_machine=%d, if=%s",
      arm_side_.c_str(), joint_index_start_, joint_index_start_ + ARM_JOINT_COUNT - 1,
      dds_->state_updated ? "yes" : "no", mode_machine_, network_if.c_str());
    return true;
  }
  catch (const std::exception& e)
  {
    RCLCPP_ERROR(rclcpp::get_logger("G1ArmSdkBridge"),
      "DDS init FAILED: %s", e.what());
    shutdown();
    return false;
  }
}

// ----------------------------------------------------------
// Build_Locked_Cmd() — 构建全锁命令帧
// ----------------------------------------------------------
static LowCmd Build_Locked_Cmd(
    const float lock_positions[G1ArmSdkBridge::TOTAL_JOINTS],
    uint8_t mode_machine)
{
  LowCmd cmd{};
  cmd.mode_pr(0);
  cmd.mode_machine(mode_machine);

  for (int i = 0; i < G1ArmSdkBridge::TOTAL_JOINTS; ++i)
  {
    cmd.motor_cmd()[i].mode(1);
    cmd.motor_cmd()[i].q(lock_positions[i]);
    cmd.motor_cmd()[i].dq(0.0f);
    cmd.motor_cmd()[i].tau(0.0f);

    if (Is_Leg_Joint(i))
    {
      cmd.motor_cmd()[i].kp(G1ArmSdkBridge::KP_HIGH);
      cmd.motor_cmd()[i].kd(G1ArmSdkBridge::KD_HIGH);
    }
    else if (Is_Shoulder_Pitch_Joint(i))
    {
      cmd.motor_cmd()[i].kp(G1ArmSdkBridge::KP_SHOULDER_PITCH);
      cmd.motor_cmd()[i].kd(G1ArmSdkBridge::KD_SHOULDER_PITCH);
    }
    else if (Is_Shoulder_Joint(i))
    {
      cmd.motor_cmd()[i].kp(G1ArmSdkBridge::KP_SHOULDER);
      cmd.motor_cmd()[i].kd(G1ArmSdkBridge::KD_SHOULDER);
    }
    else if (Is_Elbow_Joint(i))
    {
      cmd.motor_cmd()[i].kp(G1ArmSdkBridge::KP_ELBOW);
      cmd.motor_cmd()[i].kd(G1ArmSdkBridge::KD_ELBOW);
    }
    else if (Is_Wrist_Joint(i))
    {
      cmd.motor_cmd()[i].kp(G1ArmSdkBridge::KP_WRIST);
      cmd.motor_cmd()[i].kd(G1ArmSdkBridge::KD_WRIST);
    }
    else if (i == 14)  // waist_pitch
    {
      cmd.motor_cmd()[i].kp(G1ArmSdkBridge::KP_WAIST_PITCH);
      cmd.motor_cmd()[i].kd(G1ArmSdkBridge::KD_WAIST_PITCH);
      cmd.motor_cmd()[i].tau(G1ArmSdkBridge::TAUF_WAIST);
    }
    else if (i == 12)  // waist_yaw
    {
      cmd.motor_cmd()[i].kp(G1ArmSdkBridge::KP_WAIST_YAW);
      cmd.motor_cmd()[i].kd(G1ArmSdkBridge::KD_WAIST_YAW);
    }
    else  // arm shoulder/elbow
    {
      cmd.motor_cmd()[i].kp(G1ArmSdkBridge::KP_LOW);
      cmd.motor_cmd()[i].kd(G1ArmSdkBridge::KD_LOW);
    }
  }

  return cmd;
}

// ----------------------------------------------------------
// Finalize_And_Send() — CRC32 + 写入 DDS
// ----------------------------------------------------------
static void Finalize_And_Send(LowCmd& cmd,
    unitree::robot::ChannelPublisherPtr<LowCmd>& pub)
{
  cmd.crc() = Crc32_Core(
    reinterpret_cast<uint32_t*>(&cmd),
    (sizeof(LowCmd) >> 2) - 1);
  pub->Write(cmd);
}

// ----------------------------------------------------------
// shutdown()
// ----------------------------------------------------------
void G1ArmSdkBridge::shutdown()
{
  if (!initialized_)
    return;

  if (dds_->cmd_publisher)
  {
    try
    {
      LowCmd cmd = Build_Locked_Cmd(lock_positions_, mode_machine_);
      cmd.motor_cmd()[WEIGHT_INDEX].q() = 0.0f;
      for (int i = 0; i < TOTAL_JOINTS; ++i)
      {
        cmd.motor_cmd()[i].kp(0.0f);
        cmd.motor_cmd()[i].kd(0.0f);
      }
      Finalize_And_Send(cmd, dds_->cmd_publisher);
    }
    catch (...) {}
    dds_->cmd_publisher->CloseChannel();
  }

  if (dds_->state_subscriber)
    dds_->state_subscriber->CloseChannel();

  initialized_ = false;
}

// ----------------------------------------------------------
// sendJointCommand() — 便捷封装
// ----------------------------------------------------------
void G1ArmSdkBridge::sendJointCommand(const std::vector<double>& positions_7dof)
{
  sendJointCommandRaw(positions_7dof, KP_DEFAULT, KD_DEFAULT, 1.0f);
}

// ----------------------------------------------------------
// sendJointCommandRaw() — 下发臂部7关节，其余锁定
// ----------------------------------------------------------
void G1ArmSdkBridge::sendJointCommandRaw(
    const std::vector<double>& positions_7dof,
    float kp, float kd, float weight)
{
  if (!initialized_ || !dds_->cmd_publisher)
    return;

  LowCmd cmd = Build_Locked_Cmd(lock_positions_, mode_machine_);

  for (int j = 0; j < ARM_JOINT_COUNT && j < static_cast<int>(positions_7dof.size()); ++j)
  {
    int idx = joint_index_start_ + j;
    cmd.motor_cmd()[idx].q(static_cast<float>(positions_7dof[j]));

    // shoulder_pitch (j==0) 负载最大，用独立更高刚度
    // shoulder_roll  (j==1) 用 shoulder 级刚度
    // elbow          (j==3) 二级负载，比 shoulder_yaw 重
    // shoulder_yaw   (j==2) 臂中段，用 KP_LOW
    // wrist          (j==4,5,6) 末端，用 KP_WRIST（较轻）
    if (j == 0)
    {
      cmd.motor_cmd()[idx].kp(KP_SHOULDER_PITCH);
      cmd.motor_cmd()[idx].kd(KD_SHOULDER_PITCH);
    }
    else if (j == 1)
    {
      cmd.motor_cmd()[idx].kp(KP_SHOULDER);
      cmd.motor_cmd()[idx].kd(KD_SHOULDER);
    }
    else if (j == 2)
    {
      // 臂中段关节（shoulder_yaw）：用 KP_LOW，避免 else 落回默认 60 偏软
      cmd.motor_cmd()[idx].kp(KP_LOW);
      cmd.motor_cmd()[idx].kd(KD_LOW);
    }
    else if (j == 3)
    {
      cmd.motor_cmd()[idx].kp(KP_ELBOW);
      cmd.motor_cmd()[idx].kd(KD_ELBOW);
    }
    else if (j >= 4)
    {
      // 腕关节（roll/pitch/yaw）：末端较轻，用 KP_WRIST
      // 原实现漏掉此分支，腕用默认 60/1.5（比训练 40/1.5 硬），改为分级
      cmd.motor_cmd()[idx].kp(KP_WRIST);
      cmd.motor_cmd()[idx].kd(KD_WRIST);
    }
    else
    {
      cmd.motor_cmd()[idx].kp(kp);
      cmd.motor_cmd()[idx].kd(kd);
    }
  }

  cmd.motor_cmd()[WEIGHT_INDEX].q() = weight;
  Finalize_And_Send(cmd, dds_->cmd_publisher);
}

// ----------------------------------------------------------
// enableArm() — weight 1.0 + 全关节锁定
// ----------------------------------------------------------
void G1ArmSdkBridge::enableArm()
{
  if (!initialized_)
  {
    RCLCPP_ERROR(rclcpp::get_logger("G1ArmSdkBridge"),
      "Cannot enable: not initialized");
    return;
  }

  RCLCPP_INFO(rclcpp::get_logger("G1ArmSdkBridge"),
    "Enabling arm (weight 0→1, ~2s)...");

  constexpr int STEPS = 100;
  constexpr auto STEP_MS = std::chrono::milliseconds(20);

  for (int i = 0; i <= STEPS; ++i)
  {
    float w = static_cast<float>(i) / STEPS;
    LowCmd cmd = Build_Locked_Cmd(lock_positions_, mode_machine_);
    cmd.motor_cmd()[WEIGHT_INDEX].q() = w;
    Finalize_And_Send(cmd, dds_->cmd_publisher);
    std::this_thread::sleep_for(STEP_MS);
  }

  RCLCPP_INFO(rclcpp::get_logger("G1ArmSdkBridge"), "Arm enabled (weight=1.0)");
}

// ----------------------------------------------------------
// disableArm() — weight 0.0 + 全关节锁定
// ----------------------------------------------------------
void G1ArmSdkBridge::disableArm()
{
  if (!initialized_)
    return;

  RCLCPP_INFO(rclcpp::get_logger("G1ArmSdkBridge"),
    "Disabling arm (weight 1→0, ~2s)...");

  constexpr int STEPS = 100;
  constexpr auto STEP_MS = std::chrono::milliseconds(20);

  for (int i = STEPS; i >= 0; --i)
  {
    float w = static_cast<float>(i) / STEPS;
    LowCmd cmd = Build_Locked_Cmd(lock_positions_, mode_machine_);
    cmd.motor_cmd()[WEIGHT_INDEX].q() = w;
    Finalize_And_Send(cmd, dds_->cmd_publisher);
    std::this_thread::sleep_for(STEP_MS);
  }

  RCLCPP_INFO(rclcpp::get_logger("G1ArmSdkBridge"), "Arm disabled (weight=0.0)");
}

// ----------------------------------------------------------
// readJointState()
// ----------------------------------------------------------
bool G1ArmSdkBridge::readJointState(std::vector<double>& positions_7dof,
                                    std::vector<double>* velocities_7dof)
{
  if (!initialized_)
    return false;

  if (!dds_->state_updated)
    return false;

  positions_7dof.resize(ARM_JOINT_COUNT, 0.0);
  if (velocities_7dof)
    velocities_7dof->resize(ARM_JOINT_COUNT, 0.0);

  for (int j = 0; j < ARM_JOINT_COUNT; ++j)
  {
    positions_7dof[j] = static_cast<double>(
      dds_->latest_state.motor_state()[joint_index_start_ + j].q());
    if (velocities_7dof)
      (*velocities_7dof)[j] = static_cast<double>(
        dds_->latest_state.motor_state()[joint_index_start_ + j].dq());
  }

  // 同步锁定位置（防止外力移动后非臂关节位置过时）
  for (int i = 0; i < TOTAL_JOINTS; ++i)
    lock_positions_[i] = static_cast<float>(
      dds_->latest_state.motor_state()[i].q());

  dds_->state_updated = false;
  return true;
}

bool G1ArmSdkBridge::isConnected() const
{
  return initialized_;
}

#else  // ── !G1_REAL_ROBOT ──

// 提供空 DdsHandles 定义，使 unique_ptr<DdsHandles> 析构合法
struct G1ArmSdkBridge::DdsHandles {};

// 开发机 stub
G1ArmSdkBridge::G1ArmSdkBridge()
  : dds_(nullptr)
  , arm_side_("left")
  , joint_index_start_(LEFT_JOINT_START)
  , initialized_(false)
{
  for (int i = 0; i < TOTAL_JOINTS; ++i)
    lock_positions_[i] = 0.0f;
}

G1ArmSdkBridge::~G1ArmSdkBridge() = default;

// Stub move operations: dds_ 始终为 nullptr
G1ArmSdkBridge::G1ArmSdkBridge(G1ArmSdkBridge&& other) noexcept
  : dds_(nullptr)
  , arm_side_(std::move(other.arm_side_))
  , joint_index_start_(other.joint_index_start_)
  , initialized_(false)
{
  memcpy(lock_positions_, other.lock_positions_, sizeof(lock_positions_));
  other.initialized_ = false;
}

G1ArmSdkBridge& G1ArmSdkBridge::operator=(G1ArmSdkBridge&& other) noexcept
{
  if (this != &other) {
    arm_side_ = std::move(other.arm_side_);
    joint_index_start_ = other.joint_index_start_;
    initialized_ = false;
    memcpy(lock_positions_, other.lock_positions_, sizeof(lock_positions_));
    other.initialized_ = false;
  }
  return *this;
}

bool G1ArmSdkBridge::init(const std::string& arm_side, const std::string& network_if)
{
  (void)arm_side;
  (void)network_if;
  RCLCPP_ERROR(rclcpp::get_logger("G1ArmSdkBridge"),
    "G1_REAL_ROBOT is OFF. Rebuild with: "
    "colcon build --packages-select g1_arm_controller_rl "
    "--cmake-args -DG1_REAL_ROBOT=ON");
  return false;
}

void G1ArmSdkBridge::shutdown() {}
void G1ArmSdkBridge::sendJointCommand(const std::vector<double>&) {}
void G1ArmSdkBridge::sendJointCommandRaw(const std::vector<double>&, float, float, float) {}
void G1ArmSdkBridge::enableArm() {}
void G1ArmSdkBridge::disableArm() {}
bool G1ArmSdkBridge::readJointState(std::vector<double>&, std::vector<double>*) { return false; }
bool G1ArmSdkBridge::isConnected() const { return false; }

#endif  // G1_REAL_ROBOT

}  // namespace g1_arm_controller
