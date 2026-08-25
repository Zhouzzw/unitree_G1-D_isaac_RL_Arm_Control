#!/usr/bin/env python3
"""目标位姿发布器（台架联调 rl_policy_node 用，模拟上游 ArmMove action server）。

发布 /target_pose（PoseStamped，torso 系），三种模式：
    --random            周期性在训练采样盒内随机采样目标（缺省模式）
    --pos X Y Z         指定位置；姿态用 --quat w x y z 或 --theta/--roll 生成
    --seq N             依次发采样盒 N 个角点+中心（确定性回归测试用）

目标语义与训练采样一致：位置 torso 系均匀采样，姿态 Rx(roll)*Rz(theta) w>0。

用法:
    python3 target_publisher.py --random --interval 12.0
    python3 target_publisher.py --pos 0.30 0.25 0.20 --theta 0.0 --roll 1.5708
    python3 target_publisher.py --pos 0.30 0.25 0.20 --once
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import deploy_contract as dc


def sample_random_target(rng):
    """训练采样语义：位置 uniform 盒内 + 姿态 Rx(roll)*Rz(theta)（w>0）。"""
    pos = np.array([
        rng.uniform(*dc.TARGET_BOX_X),
        rng.uniform(*dc.TARGET_BOX_Y),
        rng.uniform(*dc.TARGET_BOX_Z),
    ])
    quat = dc.quat_from_rx_rz(rng.uniform(*dc.TARGET_ROLL), rng.uniform(*dc.TARGET_THETA))
    return pos, quat


def corner_sequence():
    """采样盒 8 角点 + 中心（确定性序列，复现特定失败区域方便排查）。"""
    pts = [np.array([x, y, z])
           for x in dc.TARGET_BOX_X
           for y in dc.TARGET_BOX_Y
           for z in dc.TARGET_BOX_Z]
    lo = np.array([dc.TARGET_BOX_X[0], dc.TARGET_BOX_Y[0], dc.TARGET_BOX_Z[0]])
    hi = np.array([dc.TARGET_BOX_X[1], dc.TARGET_BOX_Y[1], dc.TARGET_BOX_Z[1]])
    pts.append((lo + hi) / 2.0)
    return pts


class Target_Publisher:
    """目标发布节点主体。"""

    FIRST_DELAY_S = 0.5  # 首发延迟：等 discovery，避免首帧目标丢在匹配完成前

    def __init__(self, node, args):
        from geometry_msgs.msg import PoseStamped

        self._node = node
        self._args = args
        self._rng = np.random.default_rng()
        self._pub = node.create_publisher(PoseStamped, dc.TOPIC_TARGET_POSE, 10)
        self._seq = corner_sequence() if args.seq else []
        self._seq_quat = dc.quat_from_rx_rz(0.0, 0.0)  # 角点统一零姿态
        self._idx = 0
        self._timer = node.create_timer(self.FIRST_DELAY_S, self._tick)

    def _reset_timer(self, period_s):
        """重设周期（首发快、后续按 interval）。"""
        self._timer.cancel()
        self._node.destroy_timer(self._timer)
        self._timer = self._node.create_timer(period_s, self._tick)

    def _next_target(self):
        """取下一个目标 (pos, quat)。返回 None 表示队列已尽。"""
        if self._args.pos is not None:
            quat = (self._args.quat if self._args.quat
                    else dc.quat_from_rx_rz(self._args.roll or 0.0,
                                            self._args.theta or 0.0))
            return np.array(self._args.pos), np.asarray(quat)
        if self._args.seq:
            if self._idx >= len(self._seq):
                return None
            return self._seq[self._idx], self._seq_quat
        # 缺省：随机无限循环
        return sample_random_target(self._rng)

    def _publish(self, pos, quat):
        from geometry_msgs.msg import PoseStamped

        msg = PoseStamped()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.header.frame_id = dc.TORSO_FRAME
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = pos
        (msg.pose.orientation.w, msg.pose.orientation.x,
         msg.pose.orientation.y, msg.pose.orientation.z) = quat
        self._pub.publish(msg)
        self._node.get_logger().info(
            f"发布目标 ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}) "
            f"quat=({quat[0]:.3f}, {quat[1]:.3f}, {quat[2]:.3f}, {quat[3]:.3f})")

    def _tick(self):
        """定时回调：发一个目标；有限队列发完即退，随机模式按 interval 续发。"""
        tgt = self._next_target()
        if tgt is None:
            self._node.get_logger().info("目标序列发完，退出")
            raise SystemExit(0)
        self._publish(*tgt)
        self._idx += 1
        if self._args.once:
            raise SystemExit(0)
        if self._timer.timer_period_ns != int(self._args.interval * 1e9):
            self._reset_timer(self._args.interval)


def main():
    parser = argparse.ArgumentParser(description="G1DArm-Reach 目标发布器")
    parser.add_argument("--random", action="store_true", help="随机采样模式（缺省）")
    parser.add_argument("--seq", type=int, default=0, help="角点序列模式，发前 N 个(<=9)")
    parser.add_argument("--pos", type=float, nargs=3, metavar=("X", "Y", "Z"))
    parser.add_argument("--quat", type=float, nargs=4, metavar=("W", "X", "Y", "Z"))
    parser.add_argument("--theta", type=float, default=None, help="指向角 rad")
    parser.add_argument("--roll", type=float, default=None, help="开合角 rad")
    parser.add_argument("--interval", type=float, default=12.0,
                        help="周期模式间隔 s（应>=episode 时长 8s）")
    parser.add_argument("--once", action="store_true", help="只发一次后退出")
    args = parser.parse_args()

    import rclpy
    from rclpy.node import Node

    rclpy.init()
    node = Node("target_publisher")
    Target_Publisher(node, args)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
