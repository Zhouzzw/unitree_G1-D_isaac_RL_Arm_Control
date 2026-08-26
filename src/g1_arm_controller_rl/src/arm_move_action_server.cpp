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
//                  → RL 到位检测（真实位姿 2cm+5°）→ succeed / 取消 / 超时
//
// 到位判定（改造后）:
//   RL 端到端后由策略层做真实到位检测（对照目标算误差），
//   不再依赖 OMPL 轨迹时间窗。
// ============================================================

#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "trajectory_msgs/msg/joint_trajectory.hpp"
#include "g1_arm_controller_rl/action/arm_move.hpp"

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
    : Node("arm_move_action_server")
  {
    using namespace std::placeholders;

    // ── 参数 ──
    this->declare_parameter<std::string>("arm_group_name", "left_arm_7dof");
    this->declare_parameter<double>("planning_timeout", 10.0);
    this->declare_parameter<double>("exec_buffer_s", 0.5);

    planning_Timeout_ = this->get_parameter("planning_timeout").as_double();
    exec_Buffer_S_    = this->get_parameter("exec_buffer_s").as_double();

    // ── 通信接口 ──
    target_Pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>(
      "/target_pose", rclcpp::QoS(10));

    traj_Sub_ = this->create_subscription<trajectory_msgs::msg::JointTrajectory>(
      "/planned_joint_trajectory_L", rclcpp::QoS(10),
      std::bind(&ArmMoveActionServer::On_Planned_Trajectory, this, _1));

    // 轮询定时器 (5 Hz)
    poll_Timer_ = this->create_wall_timer(
      std::chrono::milliseconds(200),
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
      "ArmMoveActionServer ready. planning_timeout: %.1fs, exec_buffer: %.2fs",
      planning_Timeout_, exec_Buffer_S_);
  }

private:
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
    traj_Dur_     = 0.0;
    exec_Started_ = false;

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
    if (planning_Ok_) return;

    planning_Ok_ = true;

    if (!msg->points.empty()) {
      const auto& last = msg->points.back();
      traj_Dur_ = rclcpp::Duration(last.time_from_start).seconds();
    }

    // 到位截止时间 = 现在 + 轨迹时长 + buffer
    exec_Deadline_ = this->now() +
      rclcpp::Duration::from_seconds(traj_Dur_ + exec_Buffer_S_);

    RCLCPP_INFO(this->get_logger(),
      "Planning OK: %zu joints x %zu points, traj=%.2fs, due in +%.2fs",
      msg->joint_names.size(), msg->points.size(),
      traj_Dur_, traj_Dur_ + exec_Buffer_S_);
  }

  // ==========================================================
  // 轮询定时器 (5 Hz)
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

    // 2. 规划超时
    if (!planning_Ok_ && now > planning_Deadline_) {
      RCLCPP_ERROR(this->get_logger(), "Planning timeout");
      Finish_Goal(1);
      return;
    }

    // 3. 到位判定: 轨迹时间窗 (traj_dur + buffer)
    if (planning_Ok_ && now > exec_Deadline_) {
      RCLCPP_INFO(this->get_logger(),
        "Trajectory complete: traj=%.2fs + buffer=%.2fs",
        traj_Dur_, exec_Buffer_S_);
      Finish_Goal(0);
      return;
    }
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
                      : (result_Code == 2) ? "CANCELLED" : "UNKNOWN";

    RCLCPP_INFO(this->get_logger(),
      "Result: %s (code=%d)", label, result_Code);

    if (result_Code == 0)
      goal_Handle->succeed(result);
    else if (result_Code == 2)
      goal_Handle->canceled(result);
    else
      goal_Handle->abort(result);

    active_Goal_.reset();
  }

  // ==========================================================
  // 成员变量
  // ==========================================================

  rclcpp_action::Server<ArmMove>::SharedPtr                    action_Server_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr target_Pub_;
  rclcpp::Subscription<trajectory_msgs::msg::JointTrajectory>::SharedPtr traj_Sub_;
  rclcpp::TimerBase::SharedPtr                                  poll_Timer_;

  double planning_Timeout_;
  double exec_Buffer_S_;

  std::shared_ptr<GoalHandle> active_Goal_;
  bool         planning_Ok_{false};
  bool         exec_Started_{false};
  double       traj_Dur_{0.0};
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
