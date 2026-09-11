#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""G1DArm-Reach RL 策略 ROS2 节点（Python 版，onnxruntime 推理）。

复刻老项目 rl_policy_node_py.py / rl_policy_node.cpp 的链路骨架，
观测/动作语义按新 Isaac 训练侧重写（关键差异见 deploy_contract.compose_obs 注释）：

    /joint_states + /target_pose (+TF torso<-left_wrist_yaw_link)
        → 组 28 维 obs（deploy_contract.compose_obs）
        → ONNX 推理（确定性 mean）→ 7 维动作
        → q_cmd = clip(q_实测 + clamp(DQ_MAX·act, ±v_lim·dt), 限位)
        → 发布 /planned_joint_trajectory_L（2 点，喂现役 g1_arm_controller 分臂话题）

与老 MuJoCo 部署节点的语义差异（勿按老代码改回！）：
    1. ee = left_wrist_yaw_link 本体原点（无 site EE_OFFSET [0.0415,0.003,0] 补偿）
    2. ee_pos 单偏移：TF lookup(torso<-ee) 直接给「ee 在 torso 系坐标」，
       无老训练双偏移 (ee-torso)-torso 的复刻
    3. 动作锚定当前实测关节角（训练 JointDeltaPositionAction 同款：
       target = clip(current_q + dq_max·act)），非老版跨步累积 q_target——
       命令每拍从实测位重算，PD 跟踪误差自校正，无需到位冻结/积分器漂移防护

安全层（继承老 C++ 节点决策 11）：目标工作空间过滤 + 命令限速 + 可选动作 EMA。

用法（机器人侧 NX，ROS2 环境）:
    ros2 run 需要 python 包；台架直接跑亦可:
    python3 rl_policy_node.py --ros-args -p model_path:=/path/to/policy.onnx \
        -p velocity_limit_rad_s:=3.0
依赖: rclpy, tf2_ros, numpy, onnxruntime（无 torch/SB3 依赖）
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import deploy_contract as dc

try:  # 延迟容忍：训练机无 ROS2 时仍可 import 本模块复用工具函数
    import rclpy
except ImportError:  # pragma: no cover
    rclpy = None


class Rl_Policy_Node:
    """RL 策略执行节点（组合 rclpy.Node，50Hz 控制循环）。"""

    def __init__(self, node, model_path, control_rate=50.0,
                 velocity_limit_rad_s=3.0, action_smooth=0.0, ws_pad_m=0.05):
        self._node = node
        self._dq_max = dc.DQ_MAX
        self._v_lim = velocity_limit_rad_s   # 命令限速 rad/s（安全层，0=不限）。
        # ⚠️ 锚定实测增量语义下 v_lim·dt = 伺服最大跟踪误差 → kp×该值 = 可用力矩：
        # 1.2 时肩只有 200×0.024=4.8 N·m < 重力矩 8~13 N·m → 臂抬不起来（2026-08-26
        # 真机实证）。3.0→12 N·m 实测够用；0=纯训练语义（DQ_MAX·|act| 兜底）
        self._alpha = action_smooth          # 动作 EMA 系数（0=关）
        self._ws_pad = ws_pad_m              # 工作空间球域放宽量 m

        # onnxruntime 会话（单线程即可，28x512x256x128x7 MLP 推理 <<1ms）
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        self._sess = ort.InferenceSession(model_path, sess_options=opts,
                                          providers=["CPUExecutionProvider"])
        self._in_name = self._sess.get_inputs()[0].name
        node.get_logger().info(f"策略加载: {model_path} "
                               f"in={self._sess.get_inputs()[0].shape} "
                               f"out={self._sess.get_outputs()[0].shape}")

        # 状态缓存（回调写、定时器读）
        self._q = None        # 实测关节角 (7,)
        self._dq = None       # 实测关节速度 (7,)
        self._goal_pos = None  # 目标位置 torso 系 (3,)
        self._goal_quat = None  # 目标姿态 (4,) w>0
        self._act_filtered = None  # EMA 滤波后的上一拍动作

        self._init_ros_io(control_rate)

    def _init_ros_io(self, control_rate):
        """订阅/发布/TF/定时器接线（话题名=deploy_contract 契约，与真机链路一致）。"""
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import JointState
        from geometry_msgs.msg import PoseStamped
        from trajectory_msgs.msg import JointTrajectory
        from tf2_ros import Buffer, TransformListener

        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST)
        self._js_sub = self._node.create_subscription(
            JointState, dc.TOPIC_JOINT_STATES, self._on_joint_states, qos)
        self._tgt_sub = self._node.create_subscription(
            PoseStamped, dc.TOPIC_TARGET_POSE, self._on_target_pose, qos)
        self._traj_pub = self._node.create_publisher(
            JointTrajectory, dc.TOPIC_TRAJECTORY_LEFT, qos)

        # TF：robot_state_publisher 广播 torso<-wrist（Foxy 兼容 spin_thread=False，
        # 老项目坑：True 会自建 executor 与 main 冲突）
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self._node, spin_thread=False)

        period_s = 1.0 / control_rate   # 50Hz，=训练控制周期 CONTROL_DT
        self._timer = self._node.create_timer(period_s, self._on_timer)
        self._node.get_logger().info(
            f"rl_policy_node 就绪 ({control_rate:.0f}Hz)，等待 "
            f"{dc.TOPIC_JOINT_STATES} + {dc.TOPIC_TARGET_POSE} + TF")

    def _on_joint_states(self, msg):
        """按名字提取 7 关节角/速度（鲁棒到消息内顺序）。"""
        q = np.zeros(dc.ACT_DIM)
        dq = np.zeros(dc.ACT_DIM)
        found = 0
        for i, name in enumerate(msg.name):
            if name in dc.JOINT_NAMES:
                j = dc.JOINT_NAMES.index(name)
                q[j] = msg.position[i]
                if i < len(msg.velocity):
                    dq[j] = msg.velocity[i]
                found += 1
        if found == dc.ACT_DIM:
            self._q = q
            self._dq = dq

    def _on_target_pose(self, msg):
        """目标位姿回调：工作空间过滤 + w>0 归一化（训练 goal_quat 同款）。

        目标语义 = torso 系下的位置偏移 + 世界系姿态（训练采样同款；
        torso 正立时 torso 系与世界系平行）。
        """
        frame = msg.header.frame_id
        if frame and frame not in ("", dc.TORSO_FRAME):
            self._node.get_logger().warn(
                f"目标 frame_id={frame} 非 {dc.TORSO_FRAME}，按 torso 系强行解释")
        p = msg.pose.position
        o = msg.pose.orientation
        pos = np.array([p.x, p.y, p.z])
        if not dc.in_target_shell(pos, pad_m=self._ws_pad):
            self._node.get_logger().warn(
                f"目标 ({p.x:.3f}, {p.y:.3f}, {p.z:.3f}) 超出训练球域，忽略")
            return
        self._goal_pos = pos
        self._goal_quat = dc.quat_normalize_pos_w([o.w, o.x, o.y, o.z])
        # 新动作锚定实测位，无积分器状态需复位（老节点此处要重置 q_target 累积基准）
        self._node.get_logger().info(
            f"新目标: ({p.x:.3f}, {p.y:.3f}, {p.z:.3f}), "
            f"quat=({o.w:.3f}, {o.x:.3f}, {o.y:.3f}, {o.z:.3f})")

    def _get_ee_in_torso(self):
        """末端位姿（torso 系）via TF。返回 (pos(3,), quat(4,)) 或 None。

        lookup_transform(target=torso, source=ee) 的平移即「ee 原点在 torso 系坐标」，
        恰为训练 ee_pos 语义（body_pos_w - root_pos_w 在 root 正立时的等价形式）。
        """
        try:
            tf = self._tf_buffer.lookup_transform(
                dc.TORSO_FRAME, dc.EE_FRAME, rclpy.time.Time())
        except Exception:
            return None  # TF 未就绪（robot_state_publisher 未起/未广播）
        t = tf.transform.translation
        r = tf.transform.rotation
        return (np.array([t.x, t.y, t.z]),
                np.array([r.w, r.x, r.y, r.z]))

    def _on_timer(self):
        """50Hz 控制循环：obs → 推理 → 限速增量 → 发布轨迹。"""
        if self._q is None or self._goal_pos is None:
            return  # 缺关节状态/目标，等待
        ee = self._get_ee_in_torso()
        if ee is None:
            return

        # 1. 组 obs（28 维，deploy_contract 单一定义源）
        obs = dc.compose_obs(self._q, self._dq, ee[0], ee[1],
                             self._goal_pos, self._goal_quat)

        # 2. 推理（ONNX 输出即确定性 mean）
        act = np.asarray(
            self._sess.run(None, {self._in_name: obs.reshape(1, -1)})[0]).ravel()

        # 3. 可选动作 EMA（部署侧平滑；滤波在增量之前，颤振不进位置命令。
        #    首拍直通，避免初始大动作被衰减导致响应迟钝——老节点同款）
        if self._alpha > 0.0:
            if self._act_filtered is None:
                self._act_filtered = act.copy()
            else:
                self._act_filtered = (self._alpha * self._act_filtered
                                      + (1.0 - self._alpha) * act)
            act = self._act_filtered

        # 4. 增量限速 + 锚定实测位（训练 JointDeltaPositionAction 同款语义：
        #    target = clip(current_q + dq_max*act)。v_lim 把每拍增量压到机械臂
        #    能跟随的速度内，位置误差持续收敛——老项目决策 11 实证必要）
        dq_step = self._dq_max * act
        if self._v_lim > 0.0:
            dq_step = np.clip(dq_step, -self._v_lim * dc.CONTROL_DT,
                              self._v_lim * dc.CONTROL_DT)
        q_cmd = dc.clip_action_to_limits(self._q + dq_step)

        # 5. 发布 2 点轨迹（p0=当前实测位 t=0，p1=命令位 t=+dt）
        self._publish_trajectory(q_cmd)

    def _publish_trajectory(self, q_cmd):
        """发布 JointTrajectory：当前位 -> 命令位（喂 robot_interface_node）。"""
        from builtin_interfaces.msg import Duration
        from std_msgs.msg import Header
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

        msg = JointTrajectory()
        msg.header = Header(frame_id=dc.TORSO_FRAME)
        msg.joint_names = dc.JOINT_NAMES
        p0 = JointTrajectoryPoint()
        p0.positions = self._q.tolist()
        p0.time_from_start = Duration(sec=0, nanosec=0)
        dt_ns = int(dc.CONTROL_DT * 1e9)
        p1 = JointTrajectoryPoint()
        p1.positions = q_cmd.tolist()
        p1.time_from_start = Duration(sec=0, nanosec=dt_ns)
        msg.points = [p0, p1]
        self._traj_pub.publish(msg)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="G1DArm-Reach RL 策略节点")
    parser.add_argument("--model", default=None, help="策略 onnx 路径")
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    from rclpy.node import Node

    node = Node("rl_policy_node")
    # ROS 参数优先（ros2 run -p model_path:=...），--model 兜底
    node.declare_parameter("model_path", args.model or "")
    node.declare_parameter("control_rate", 50.0)
    node.declare_parameter("velocity_limit_rad_s", 3.0)
    node.declare_parameter("action_smooth", 0.0)
    node.declare_parameter("ws_pad_m", 0.05)
    model_path = node.get_parameter("model_path").value
    if not model_path:
        node.get_logger().fatal("缺少 model_path（-p model_path:=... 或 --model）")
        raise SystemExit(1)

    policy_node = Rl_Policy_Node(
        node,
        model_path,
        control_rate=float(node.get_parameter("control_rate").value),
        velocity_limit_rad_s=float(node.get_parameter("velocity_limit_rad_s").value),
        action_smooth=float(node.get_parameter("action_smooth").value),
        ws_pad_m=float(node.get_parameter("ws_pad_m").value),
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
