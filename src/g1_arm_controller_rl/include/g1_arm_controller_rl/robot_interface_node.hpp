// SPDX-License-Identifier: Apache-2.0
// ============================================================
// robot_interface_node.hpp — 机械臂执行接口节点（头文件）
//
// 类比嵌入式概念：
//   - 这个节点就像电机驱动任务
//   - 接收规划节点的轨迹 → 插值到 50Hz → 逐点下发给机器人硬件
//   - 同时做安全限位检查
//
// 职责：
//   1. 订阅 /planned_joint_trajectory_L（RL 策略 2 点流式轨迹）
//   2. 轨迹平滑插值（确保控制频率恒定）
//   3. 限位 + 速度安全检查
//   4. sim 模式：发布到 Gz 仿真控制器
//   5. real 模式：通过 G1ArmSdkBridge → DDS rt/lowcmd → G1-D 真机
//   6. 发布 /joint_states（当前关节状态反馈）
//
// 两种模式：
//   sim  — robot_mode:="sim"  (默认，开发机 + Gz 仿真)
//   real — robot_mode:="real" (NX 真机，需编译时 -DG1_REAL_ROBOT=ON)
// ============================================================

#ifndef G1_ARM_CONTROLLER__ROBOT_INTERFACE_NODE_HPP_
#define G1_ARM_CONTROLLER__ROBOT_INTERFACE_NODE_HPP_

#include "rclcpp/rclcpp.hpp"
#include "trajectory_msgs/msg/joint_trajectory.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_srvs/srv/set_bool.hpp"

#include <string>
#include <vector>
#include <map>
#include <memory>
#include <utility>  // std::pair
#include <atomic>
#include <csignal>

namespace g1_arm_controller
{

// ============================================================
// [G1ArmSdkBridge] — DDS 真机通信封装
//
// 仅在编译时定义了 G1_REAL_ROBOT 宏时可用。
// 通信链路：
//   CycloneDDS DomainParticipant
//     → DataWriter:  rt/lowcmd (LowCmd_ 类型, 35 关节, CRC32 + 全关节锁定)
//     → DataReader:  rt/lowstate (LowState_ 类型)
//
// 参考代码：
//   Unitree SDK  example/g1/high_level/g1_arm7_sdk_dds_example.cpp
//
// 关节索引映射：
//   LowCmd_ 固定 30 个 MotorCmd
//   左臂关节: indices 15-21
//   右臂关节: indices 22-28
//   weight 参数: index 29
//
// 单关节指令格式：
//   MotorCmd { mode=1, q=target_angle, dq=0, kp=40~60, kd=1.0~1.5, tau=0 }
// ============================================================

class G1ArmSdkBridge
{
public:
  using Ptr = std::unique_ptr<G1ArmSdkBridge>;

  // ── G1-D arm SDK 关节索引（LowCmd_ 中的位置）──
  static constexpr int LEFT_JOINT_START  = 15;
  static constexpr int RIGHT_JOINT_START = 22;
  static constexpr int ARM_JOINT_COUNT   = 7;   // 7-DOF per arm
  static constexpr int TOTAL_JOINTS      = 35;  // LowCmd_ 实际固定关节数
  static constexpr int WEIGHT_INDEX      = 29;  // weight 参数所在索引

  // ── kp/kd 分级值（匹配 robot_arm.py / unitree_eai）──
  static constexpr float KP_HIGH   = 300.0f;   // 腿关节
  static constexpr float KD_HIGH   = 3.0f;
  static constexpr float KP_SHOULDER_PITCH = 200.0f; // 肩部俯仰 (负载最大的近端关节)
  static constexpr float KD_SHOULDER_PITCH = 5.0f;
  static constexpr float KP_SHOULDER = 200.0f; // 肩部翻滚
  static constexpr float KD_SHOULDER = 5.0f;
  static constexpr float KP_ELBOW   = 120.0f; // 肘关节 (二级负载，比 shoulder_yaw 重)
  static constexpr float KD_ELBOW   = 3.0f;
  static constexpr float KP_LOW    = 80.0f;    // 臂中段关节 (shoulder_yaw)
  static constexpr float KD_LOW    = 3.0f;
  static constexpr float KP_WRIST  = 40.0f;    // 腕关节
  static constexpr float KD_WRIST  = 1.5f;
  static constexpr float KP_WAIST_PITCH = 500.0f;
  static constexpr float KD_WAIST_PITCH = 3.0f;
  static constexpr float KP_WAIST_YAW   = 100.0f;
  static constexpr float KD_WAIST_YAW   = 2.0f;
  static constexpr float KP_DEFAULT     = 60.0f;  // 指令关节默认
  static constexpr float KD_DEFAULT     = 1.5f;
  static constexpr float TAUF_WAIST = -8.0509f;   // 腰部俯仰重力补偿

  G1ArmSdkBridge();
  ~G1ArmSdkBridge();

  // 禁止拷贝，允许移动（实现在 .cpp — DdsHandles 为不完全类型）
  G1ArmSdkBridge(const G1ArmSdkBridge&) = delete;
  G1ArmSdkBridge& operator=(const G1ArmSdkBridge&) = delete;
  G1ArmSdkBridge(G1ArmSdkBridge&&) noexcept;
  G1ArmSdkBridge& operator=(G1ArmSdkBridge&&) noexcept;

  // ==========================================================
  // 生命周期
  // ==========================================================

  /**
   * @brief 初始化 DDS 通信链路（rt/lowcmd + rt/lowstate）
   *
   * ⚠ 2026-07-20: 命令通道切换为 rt/lowcmd（CRC32 + 全35关节锁定），
   *   rt/arm_sdk 为轻量 arm SDK 通道，无人订阅（已废弃，保留此注释作为历史参考）。
   *
   * ⚠ 2026-07-20 修复: 必须传网口名（如 "eth0"），因为 NX 上 wlan0 用于 ROS2，
   *   电机控制器在 eth0 (192.168.123.164)，ChannelFactory::Init() 不加网口参数
   *   会导致 LowState subscriber 走错网口，无法接收电机状态。
   *
   * @param arm_side "left" (关节 15-21) 或 "right" (关节 22-28)
   * @param network_if 网口名（默认 "eth0"），电机控制网络接口
   * @return true=DDS 链路建立成功
   */
  bool init(const std::string& arm_side, const std::string& network_if = "eth0");

  /** @brief 安全关闭 DDS 链路（析构时自动调用） */
  void shutdown();

  // ==========================================================
  // 命令下发
  // ==========================================================

  /**
   * @brief 下发 7 个关节目标角度到 rt/lowcmd（其余 28 关节锁定）
   *
   * 自动 CRC32 + mode_pr/mode_machine + 全关节 mode=1/kp/kd。
   *
   * @param positions_7dof 7 个关节目标角度 (rad)
   */
  void sendJointCommand(const std::vector<double>& positions_7dof);

  /**
   * @brief 下发 7 个关节目标角度 + 自定义 kp/kd/weight
   *
   * 构造 LowCmd_（30 个 MotorCmd），不设置 mode（保持默认 0）。
   * 用于高频持续命令流场景（dds_link_test 逐步验证）。
   *
   * @param positions_7dof 7 个关节目标角度 (rad)
   * @param kp  位置增益（官方示例使用 60.0）
   * @param kd  阻尼增益（官方示例使用 1.5）
   * @param weight  weight 参数 (0.0~1.0)
   */
  void sendJointCommandRaw(const std::vector<double>& positions_7dof,
                            float kp, float kd, float weight);

  /**
   * @brief 启动手臂（weight 0→1，2s 渐变）
   *
   * 分 100 步，每步 20ms，逐帧递增 weight。
   * 必须在机器人上电后、第一次下发指令前调用。
   */
  void enableArm();

  /**
   * @brief 停止手臂（weight 1→0，2s 渐变）
   *
   * 分 100 步，每步 20ms，逐帧递减 weight。
   * 急停时直接 shutdown() 更快（跳过渐变）。
   */
  void disableArm();

  // ==========================================================
  // 状态读取
  // ==========================================================

  /**
   * @brief 从 rt/lowstate 读取 7 个关节的当前位置 + 速度
   * @param[out] positions_7dof 读取到的关节角度 (rad)
   * @param[out] velocities_7dof 读取到的关节速度 (rad/s)，可为 nullptr（只读位置）
   * @return true=读取成功（有新数据），false=无新数据或读失败
   */
  bool readJointState(std::vector<double>& positions_7dof,
                      std::vector<double>* velocities_7dof = nullptr);

  /** @brief DDS writer 是否至少有一个 subscription matched */
  bool isConnected() const;

private:
  // ── opaque ptr 模式：避免头文件暴露 DDS 内部类型 ──
  struct DdsHandles;
  std::unique_ptr<DdsHandles> dds_;

  // ── 全部 35 关节锁定位置（随 readState 更新）──
  float     lock_positions_[TOTAL_JOINTS];

  std::string arm_side_;
  int       joint_index_start_;   // 15 (left) | 22 (right)
  uint8_t   mode_machine_{0};     // 从 LowState 读取
  bool      initialized_;
};

}  // namespace g1_arm_controller


// ============================================================
// RobotInterfaceNode — 执行接口节点
// ============================================================
namespace g1_arm_controller
{

class RobotInterfaceNode : public rclcpp::Node
{
public:
  explicit RobotInterfaceNode();
  ~RobotInterfaceNode() override = default;

  /**
   * @brief 软停状态机主体（供 main 的 SIGINT 处理直接调用）
   *
   * 声明为 public：main() 接收到 SIGINT 后需在 rclcpp::shutdown() 之前
   * 调用此方法跑完缓降+失能。/soft_stop 服务回调也调用同一实现。
   * 详见 private 区的完整注释。
   */
  void Run_Soft_Stop();

private:
  // ==========================================================
  // 通信接口
  // ==========================================================

  /// 订阅已规划的轨迹
  rclcpp::Subscription<trajectory_msgs::msg::JointTrajectory>::SharedPtr traj_sub_;

  /// 发布当前关节状态（sim: 空, real: 从 DDS 读取）
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr js_pub_;

  /// Gz 仿真模式: 发布到 arms_both_controller（14 关节格式）
  rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr ctrl_traj_pub_;

  /// 50Hz 定时器 — 逐点下发轨迹
  rclcpp::TimerBase::SharedPtr control_timer_;

  // ==========================================================
  // 回调函数
  // ==========================================================

  /**
   * @brief 接收新轨迹
   *
   * sim 模式: 校验 → 插值 → 发布到 Gz 控制器
   * real 模式: 校验 → 插值 → 缓存，由 onControlTimer 逐点通过 DDS 下发
   */
  void onPlannedTrajectory(const trajectory_msgs::msg::JointTrajectory::SharedPtr msg);

  /**
   * @brief 50Hz 控制定时器
   *
   * sim 模式: 空循环追踪（Gz 控制器自行执行轨迹）
   * real 模式: 逐点 sendJointCommand() + readAndPublishJointState()
   */
  void onControlTimer();

  // ==========================================================
  // 安全保护
  // ==========================================================

  /// 检查轨迹中所有关节角度是否在软限位范围内
  bool checkJointLimits(const trajectory_msgs::msg::JointTrajectory& traj);

  /// 检查轨迹中所有关节速度是否在安全范围内
  bool checkVelocityLimits(const trajectory_msgs::msg::JointTrajectory& traj);

  /// 等比缩放超速轨迹点到限速内（低速测试用，velocity_scale_enable 时生效）
  void scaleVelocityToLimit(trajectory_msgs::msg::JointTrajectory& traj);

  // ==========================================================
  // 轨迹处理
  // ==========================================================

  /// 轨迹插值到控制频率（50Hz）
  trajectory_msgs::msg::JointTrajectory interpolateToControlRate(
    const trajectory_msgs::msg::JointTrajectory& input,
    double rate);

  /// 单臂 7 关节 → arms_both_controller 14 关节格式
  trajectory_msgs::msg::JointTrajectory buildControllerTrajectory(
    const trajectory_msgs::msg::JointTrajectory& input);

  // ==========================================================
  // sim 模式 — 轨迹下发（桩函数，Gz 模式由 buildControllerTrajectory + ctrl_traj_pub_ 完成）
  // ==========================================================
  bool sendTrajectoryToRobot(const trajectory_msgs::msg::JointTrajectory& traj);

  // ==========================================================
  // real 模式 — DDS 通信
  // ==========================================================

  /// 初始化 DDS 链路 + 启动手臂
  bool initRealRobot();

  /// 逐点下发 7 关节到 rt/lowcmd
  void sendJointCommandToReal(const std::vector<double>& positions_7dof);

  /// 从 rt/lowstate 读取状态 → 发布到 /joint_states
  void readAndPublishJointState();

  // ==========================================================
  // 内部状态
  // ==========================================================

  /// 运行模式: "sim" (默认) | "real"
  std::string robot_mode_;

  /// 手臂侧: "left" | "right"（从轨迹关节名自动检测）
  std::string arm_side_;

  /// 控制频率（Hz）
  double control_rate_;

  /// 最大关节角速度 (rad/s)
  double velocity_limit_rad_s_;

  /// 低速测试: 超速等比缩放而非拒绝（默认关闭，保持旧行为）
  bool velocity_scale_enable_;

  /// 软限位表：joint_name → (lower, upper)
  std::map<std::string, std::pair<double, double>> soft_limits_;

  /// 当前正在执行的轨迹
  trajectory_msgs::msg::JointTrajectory active_trajectory_;

  /// 当前执行到第几个轨迹点
  size_t current_traj_index_;

  /// 是否有轨迹正在执行
  bool is_executing_;

  /// 轨迹执行完后保持的目标位置（防止手臂松弛下垂）
  std::vector<double> hold_positions_;

  /// 关节名称列表（18 个关节）
  std::vector<std::string> joint_names_;

  /// DDS 真机通信对象（sim 模式为 nullptr）
  G1ArmSdkBridge::Ptr sdk_bridge_;

  /// 是否发布空闲状态到 /joint_states
  bool publish_idle_state_;

  /// DDS 网口名（默认 "eth0"），电机控制网络接口
  std::string dds_network_if_;

  // ==========================================================
  // 缓停（Soft Stop）功能
  //
  // 解决问题: ctrl+c 停 launch 后进程退出，rt/lowcmd 50Hz 指令流中断，
  //          电机看门狗超时全关节瞬时失能 → 手臂在重力下硬落，不安全。
  //
  // 方案: ctrl+c 后不开 OMPL、不开碰撞检测，直接关节空间线性插值
  //      把受控臂低速主动收回"自然下垂态"(hang) 再失能。
  //      腿腰沿用现有 Build_Locked_Cmd 锁定行为，进程退出后自然失能。
  //
  // 两个触发源共用 Run_Soft_Stop():
  //   - SIGINT (main 手动接管) → 软停跑完 → rclcpp::shutdown → 退出
  //   - /soft_stop 服务        → 软停跑完 → 节点保持存活进 disabled 态
  // ==========================================================

  /// 启动时标定的自然下垂 7 关节角（使能前 weight=0 纯重力态冻结）
  std::vector<double> safe_hang_positions_;

  /// hang 是否已标定（initRealRobot 里 bridge.init 后、enableArm 前完成）
  bool hang_calibrated_{false};

  /// 软停状态机运行中（互斥 onControlTimer，避免抢发 rt/lowcmd）
  std::atomic<bool> soft_stopping_{false};

  /// 软停已完成（节点进 disabled 态，onControlTimer 不再发帧）
  std::atomic<bool> soft_stopped_{false};

  /// /soft_stop 服务句柄（上层程序化触发软停）
  rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr soft_stop_srv_;

  /**
   * @brief 标定 hang 位（initRealRobot 内调用）
   *
   * 在 bridge.init() 等到首帧 rt/lowstate、但 enableArm() 还没上阻尼时
   * 调用。此刻手臂纯重力自然下垂，读到的 7 关节角即真实 hang。
   * 落在预期下垂范围外只打警告不阻止（调试期灵活）。
   *
   * @return true=标定成功（safe_hang_positions_ 已填 7 个值）
   */
  bool Calibrate_Hang_Positions();

  /**
   * @brief /soft_stop 服务回调（上层程序化触发）
   *
   * data=true  → 执行软停，跑完节点保持存活进 disabled 态
   * data=false → 返回未实现提示（恢复使能请重启 launch）
   * sim 模式   → 直接返回 "sim 模式无需软停"
   */
  void On_Soft_Stop_Service(
    const std_srvs::srv::SetBool::Request::SharedPtr req,
    std_srvs::srv::SetBool::Response::SharedPtr res);

  // ==========================================================
  // 初始化
  // ==========================================================

  void loadJointLimits();
};

}  // namespace g1_arm_controller

#endif  // G1_ARM_CONTROLLER__ROBOT_INTERFACE_NODE_HPP_
