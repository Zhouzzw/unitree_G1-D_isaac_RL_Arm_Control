// SPDX-License-Identifier: Apache-2.0
// ============================================================
// arm_move_action_server.cpp — ArmMove Action Server
//
// 职责:
//   保留上层 Action 接口（/arm_move），内部转发目标到 RL 链。
//   上层系统无需改动即可从 OMPL 时代平滑迁移到 RL 端到端。
//
// Action 流程:
//   Goal(目标位姿) → 转发 /target_pose
//                  → RL 策略执行（rl_policy_node 输出 Δq 给 robot_interface_node）
//                  → 真实到位检测（TF torso<-ee 对照目标）→ succeed
//                  → 策略未启动 / 执行超时 / 取消 → abort / canceled
//
// 到位判据（对齐训练/eval 口径）:
//   位置 ‖ee − goal‖ < pos_tol_m(默认 3cm) 且 姿态 2·acos|dot| < orient_tol_rad(默认 5°)，
//   且连续 settle_ticks 拍（默认 3 拍 @20Hz ≈ 150ms）都满足才判到位——单拍命中可能只是
//   掠过容差球，不足以说明「已到位」。
//   ee 位姿取 TF torso_frame <- ee_frame，与 rl_policy_node 组 obs 用的是同一条变换。
//   容差与坐标系名的权威源 = scripts/deploy_contract.py（launch 从该文件注入，勿另存一份）。
// ============================================================

#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "trajectory_msgs/msg/joint_trajectory.hpp"
#include "tf2/time.h"
#include "tf2/exceptions.h"
#include "tf2_ros/buffer.h"
#include "tf2_msgs/msg/tf_message.hpp"
#include "g1_arm_controller_rl/action/arm_move.hpp"

#include <cmath>
#include <string>
#include <memory>

namespace g1_arm_controller
{

// ============================================================
// ArmMoveActionServer — ArmMove Action 服务节点
// ============================================================
class ArmMoveActionServer : public rclcpp::Node
{
public:
  using ArmMove    = g1_arm_controller_rl::action::ArmMove;
  using GoalHandle = rclcpp_action::ServerGoalHandle<ArmMove>;

  explicit ArmMoveActionServer()
    : Node("arm_move_action_server"),
      // ⚠️ 不用 TransformListener：Foxy 上无论 spin_thread true/false 都段错误
      //（true=自建内部 executor 与 main spin 冲突；false+挂 this=node 构造期
      //  shared_from_this 未就绪）。自己订阅 /tf+/tf_static 回调 setTransform 喂
      //  buffer，订阅由主 executor 驱动，跨 Humble/Foxy 行为一致（老项目坑，
      //  rl_policy_node.py 注释有 Python 侧同源记载）。
      tf_Buffer_(this->get_clock())
  {
    using namespace std::placeholders;

    // ── 参数 ──
    this->declare_parameter<std::string>("arm_group_name", "left_arm_7dof");
    this->declare_parameter<double>("planning_timeout", 10.0);
    this->declare_parameter<double>("exec_timeout_s", 10.0);
    this->declare_parameter<int>("settle_ticks", 3);
    // 到位判据 / 坐标系：默认值与 scripts/deploy_contract.py 一致，仅为裸跑兜底；
    // launch 会用该文件的真值覆盖（权威源只有一处）。
    this->declare_parameter<double>("pos_tol_m", 0.03);
    this->declare_parameter<double>("orient_tol_rad", 0.0873);
    this->declare_parameter<std::string>("torso_frame", "torso_link");
    this->declare_parameter<std::string>("ee_frame", "left_wrist_yaw_link");

    planning_Timeout_ = this->get_parameter("planning_timeout").as_double();
    exec_Timeout_     = this->get_parameter("exec_timeout_s").as_double();
    settle_Ticks_     = this->get_parameter("settle_ticks").as_int();
    pos_Tol_M_        = this->get_parameter("pos_tol_m").as_double();
    orient_Tol_Rad_   = this->get_parameter("orient_tol_rad").as_double();
    torso_Frame_      = this->get_parameter("torso_frame").as_string();
    ee_Frame_         = this->get_parameter("ee_frame").as_string();

    // ── 通信接口 ──
    target_Pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>(
      "/target_pose", rclcpp::QoS(10));

    traj_Sub_ = this->create_subscription<trajectory_msgs::msg::JointTrajectory>(
      "/planned_joint_trajectory_L", rclcpp::QoS(10),
      std::bind(&ArmMoveActionServer::On_Planned_Trajectory, this, _1));

    // ── TF 订阅（喂 buffer，到位判定用）──
    // 动态 /tf（关节变化）与静态 /tf_static（固定关节）都要收，robot_state_publisher 分开发布。
    tf_Sub_ = this->create_subscription<tf2_msgs::msg::TFMessage>(
      "/tf", rclcpp::QoS(100),
      [this](tf2_msgs::msg::TFMessage::SharedPtr msg) {
        for (const auto& t : msg->transforms)
          tf_Buffer_.setTransform(t, "arm_move_action_server", false);
      });
    tf_Static_Sub_ = this->create_subscription<tf2_msgs::msg::TFMessage>(
      "/tf_static", rclcpp::QoS(100).transient_local().reliable(),
      [this](tf2_msgs::msg::TFMessage::SharedPtr msg) {
        for (const auto& t : msg->transforms)
          tf_Buffer_.setTransform(t, "arm_move_action_server", true);
      });

    // 轮询定时器 (20Hz)：到位判定与超时看门狗
    poll_Timer_ = this->create_wall_timer(
      std::chrono::milliseconds(POLL_PERIOD_MS),
      std::bind(&ArmMoveActionServer::On_Poll_Tick, this));
    poll_Timer_->cancel();

    // ── Action Server ──
    action_Server_ = rclcpp_action::create_server<ArmMove>(
      this,
      "/arm_move",
      std::bind(&ArmMoveActionServer::Handle_Goal,     this, _1, _2),
      std::bind(&ArmMoveActionServer::Handle_Cancel,   this, _1),
      std::bind(&ArmMoveActionServer::Handle_Accepted, this, _1));

    RCLCPP_INFO(this->get_logger(),
      "ArmMoveActionServer ready. planning_timeout: %.1fs, exec_timeout: %.1fs, "
      "判据: pos<%.3fm && orient<%.1f° && 连续 %d 拍 (%s<-%s)",
      planning_Timeout_, exec_Timeout_,
      pos_Tol_M_, orient_Tol_Rad_ * RAD_TO_DEG, settle_Ticks_,
      torso_Frame_.c_str(), ee_Frame_.c_str());
  }

private:
  // 轮询周期：20Hz。到位需连续 settle_ticks 拍命中，20Hz 下 3 拍 ≈ 150ms
  static constexpr int POLL_PERIOD_MS = 50;
  // 弧度→度（仅用于日志可读性）
  static constexpr double RAD_TO_DEG = 57.29577951308232;
  static constexpr double PI = 3.14159265358979323846;

  // ==========================================================
  // Action 回调
  // ==========================================================

  rclcpp_action::GoalResponse Handle_Goal(
    const rclcpp_action::GoalUUID& /*uuid*/,
    std::shared_ptr<const ArmMove::Goal> goal)
  {
    RCLCPP_INFO(this->get_logger(),
      "Received goal: frame=%s, x=%.3f, y=%.3f, z=%.3f",
      goal->target_pose.header.frame_id.c_str(),
      goal->target_pose.pose.position.x,
      goal->target_pose.pose.position.y,
      goal->target_pose.pose.position.z);

    if (active_Goal_ && active_Goal_->is_active()) {
      RCLCPP_WARN(this->get_logger(), "Rejected: existing goal still running");
      return rclcpp_action::GoalResponse::REJECT;
    }
    return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
  }

  rclcpp_action::CancelResponse Handle_Cancel(
    std::shared_ptr<GoalHandle> goal_Handle)
  {
    RCLCPP_INFO(this->get_logger(), "Cancel requested");
    (void)goal_Handle;
    return rclcpp_action::CancelResponse::ACCEPT;
  }

  void Handle_Accepted(std::shared_ptr<GoalHandle> goal_Handle)
  {
    RCLCPP_INFO(this->get_logger(), "Goal accepted, starting execution");
    Execute_Goal(goal_Handle);
  }

  // ==========================================================
  // Goal 执行
  // ==========================================================

  void Execute_Goal(std::shared_ptr<GoalHandle> goal_Handle)
  {
    active_Goal_  = goal_Handle;
    planning_Ok_  = false;
    settle_Count_ = 0;

    const auto& goal = goal_Handle->get_goal();

    target_Pub_->publish(goal->target_pose);

    planning_Deadline_ = this->now() +
      rclcpp::Duration::from_seconds(planning_Timeout_ + 2.0);

    RCLCPP_INFO(this->get_logger(),
      "Published /target_pose. Target: (%.3f, %.3f, %.3f)",
      goal->target_pose.pose.position.x,
      goal->target_pose.pose.position.y,
      goal->target_pose.pose.position.z);

    poll_Timer_->reset();
  }

  // ==========================================================
  // /planned_joint_trajectory 回调
  // ==========================================================

  void On_Planned_Trajectory(
    const trajectory_msgs::msg::JointTrajectory::SharedPtr msg)
  {
    if (!active_Goal_ || !active_Goal_->is_active()) return;
    if (planning_Ok_) return;  // 每个 goal 只认首帧：说明策略确实在跑

    planning_Ok_   = true;
    settle_Count_ = 0;
    exec_Deadline_ = this->now() +
      rclcpp::Duration::from_seconds(exec_Timeout_);

    RCLCPP_INFO(this->get_logger(),
      "策略已启动: %zu joints x %zu points，执行超时 %.1fs",
      msg->joint_names.size(), msg->points.size(), exec_Timeout_);
  }

  // ==========================================================
  // 轮询定时器 (20Hz)
  // ==========================================================

  void On_Poll_Tick()
  {
    if (!active_Goal_ || !active_Goal_->is_active()) {
      poll_Timer_->cancel();
      return;
    }

    auto now         = this->now();
    auto goal_Handle = active_Goal_;

    // 1. 取消
    if (goal_Handle->is_canceling()) {
      Finish_Goal(2);
      return;
    }

    // 2. 策略未启动（rl_policy_node 未运行 / 目标超出训练球域被其丢弃）
    if (!planning_Ok_ && now > planning_Deadline_) {
      RCLCPP_ERROR(this->get_logger(),
        "策略未在 %.1fs 内启动（rl_policy_node 未运行，或目标超出训练球域被丢弃）",
        planning_Timeout_ + 2.0);
      Finish_Goal(1);
      return;
    }
    if (!planning_Ok_) return;

    // 3. 到位误差（本拍 TF 未就绪则无值，跳过判定但不影响超时计时）
    double pos_Err_M   = 0.0;
    double orient_Err_Rad = 0.0;
    const bool have_Err = Compute_Reach_Error(pos_Err_M, orient_Err_Rad);

    // 4. 执行超时
    if (now > exec_Deadline_) {
      if (have_Err) {
        RCLCPP_ERROR(this->get_logger(),
          "执行超时 %.1fs 未到位: pos_err=%.3fm (tol %.3fm), orient_err=%.1f° (tol %.1f°)",
          exec_Timeout_, pos_Err_M, pos_Tol_M_,
          orient_Err_Rad * RAD_TO_DEG, orient_Tol_Rad_ * RAD_TO_DEG);
      } else {
        RCLCPP_ERROR(this->get_logger(),
          "执行超时 %.1fs: TF %s<-%s 未就绪，无法判定到位",
          exec_Timeout_, torso_Frame_.c_str(), ee_Frame_.c_str());
      }
      Finish_Goal(3);
      return;
    }

    // 5. 到位判定：连续 settle_ticks 拍命中才算到位
    if (have_Err && pos_Err_M < pos_Tol_M_ && orient_Err_Rad < orient_Tol_Rad_) {
      if (++settle_Count_ >= settle_Ticks_) {
        RCLCPP_INFO(this->get_logger(),
          "到位: pos_err=%.4fm (tol %.3f), orient_err=%.2f° (tol %.1f), 连续 %d 拍",
          pos_Err_M, pos_Tol_M_, orient_Err_Rad * RAD_TO_DEG,
          orient_Tol_Rad_ * RAD_TO_DEG, settle_Count_);
        Finish_Goal(0);
      }
      return;
    }

    settle_Count_ = 0;
    if (have_Err) {
      RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
        "趋近中: pos_err=%.3fm (tol %.3f), orient_err=%.1f° (tol %.1f)",
        pos_Err_M, pos_Tol_M_, orient_Err_Rad * RAD_TO_DEG,
        orient_Tol_Rad_ * RAD_TO_DEG);
    }
  }

  // ==========================================================
  // 到位误差
  // ==========================================================

  /** @brief 当前末端相对本 goal 目标的到位误差（训练/eval 同款判据）。
   *
   *  位置误差 = ‖ee 原点(torso 系) − 目标位置(torso 系)‖
   *  姿态误差 = 2·acos|dot(q_ee, q_goal)|，语义同 deploy_contract.quat_shortest_angle
   *
   *  @param pos_Err_M      出参：位置误差 (m)
   *  @param orient_Err_Rad 出参：姿态误差 (rad)
   *  @return TF 未就绪（robot_state_publisher 未起/未广播）返回 false，出参无意义
   */
  bool Compute_Reach_Error(double& pos_Err_M, double& orient_Err_Rad)
  {
    geometry_msgs::msg::TransformStamped tf;
    try {
      tf = tf_Buffer_.lookupTransform(torso_Frame_, ee_Frame_, tf2::TimePointZero);
    } catch (const tf2::TransformException& ex) {
      RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
        "TF %s<-%s 未就绪: %s", torso_Frame_.c_str(), ee_Frame_.c_str(), ex.what());
      return false;
    }

    const auto& t = tf.transform.translation;
    const auto& g = active_Goal_->get_goal()->target_pose.pose;
    const double dx = t.x - g.position.x;
    const double dy = t.y - g.position.y;
    const double dz = t.z - g.position.z;
    pos_Err_M      = std::sqrt(dx * dx + dy * dy + dz * dz);
    orient_Err_Rad = Quat_Shortest_Angle(tf.transform.rotation, g.orientation);
    return true;
  }

  /** @brief 四元数最短旋转角 2·acos|dot| (rad)，语义同 deploy_contract.quat_shortest_angle。
   *
   *  两侧都做归一化兜底：目标是上层 action 客户端传进来的外部输入，
   *  非单位四元数会让 |dot| > 1 → acos 出 NaN（NaN 比较恒 false，会静默卡到超时）。
   *  退化输入（零四元数）返回 π = 未到位，绝不误判成功。
   */
  static double Quat_Shortest_Angle(const geometry_msgs::msg::Quaternion& q1,
                                    const geometry_msgs::msg::Quaternion& q2)
  {
    const double n1 = std::sqrt(q1.w * q1.w + q1.x * q1.x + q1.y * q1.y + q1.z * q1.z);
    const double n2 = std::sqrt(q2.w * q2.w + q2.x * q2.x + q2.y * q2.y + q2.z * q2.z);
    if (n1 < 1e-9 || n2 < 1e-9) return PI;

    const double dot = (q1.w * q2.w + q1.x * q2.x + q1.y * q2.y + q1.z * q2.z) / (n1 * n2);
    return 2.0 * std::acos(std::min(1.0, std::abs(dot)));
  }

  // ==========================================================
  // 终止流程
  // ==========================================================

  void Finish_Goal(uint8_t result_Code)
  {
    auto goal_Handle = active_Goal_;
    poll_Timer_->cancel();

    auto result = std::make_shared<ArmMove::Result>();
    result->result_code = result_Code;

    const char* label = (result_Code == 0) ? "SUCCESS"
                      : (result_Code == 1) ? "PLANNING_TIMEOUT"
                      : (result_Code == 2) ? "CANCELLED"
                      : (result_Code == 3) ? "EXEC_TIMEOUT" : "UNKNOWN";

    RCLCPP_INFO(this->get_logger(),
      "Result: %s (code=%d)", label, result_Code);

    if (result_Code == 0)
      goal_Handle->succeed(result);
    else if (result_Code == 2)
      goal_Handle->canceled(result);
    else
      goal_Handle->abort(result);

    active_Goal_.reset();
    settle_Count_ = 0;
  }

  // ==========================================================
  // 成员变量
  // ==========================================================

  tf2_ros::Buffer            tf_Buffer_;
  rclcpp::Subscription<tf2_msgs::msg::TFMessage>::SharedPtr tf_Sub_;
  rclcpp::Subscription<tf2_msgs::msg::TFMessage>::SharedPtr tf_Static_Sub_;

  rclcpp_action::Server<ArmMove>::SharedPtr                    action_Server_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr target_Pub_;
  rclcpp::Subscription<trajectory_msgs::msg::JointTrajectory>::SharedPtr traj_Sub_;
  rclcpp::TimerBase::SharedPtr                                  poll_Timer_;

  std::string torso_Frame_;
  std::string ee_Frame_;

  double planning_Timeout_;
  double exec_Timeout_;
  double pos_Tol_M_;
  double orient_Tol_Rad_;
  int    settle_Ticks_;

  std::shared_ptr<GoalHandle> active_Goal_;
  bool         planning_Ok_{false};
  int          settle_Count_{0};
  rclcpp::Time planning_Deadline_;
  rclcpp::Time exec_Deadline_;
};

}  // namespace g1_arm_controller

// ============================================================
// main
// ============================================================
int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);

  auto node = std::make_shared<g1_arm_controller::ArmMoveActionServer>();

  RCLCPP_INFO(node->get_logger(),
    "Arm Move Action Server started. Waiting for /arm_move goals...");
  rclcpp::spin(node);

  rclcpp::shutdown();
  return 0;
}
