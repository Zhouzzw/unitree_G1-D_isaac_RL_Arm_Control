#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""目标位姿发布器（台架联调 rl_policy_node 用，模拟上游 ArmMove action server）。

发布 /target_pose（PoseStamped，torso 系），四种模式：
    --random            周期性在训练球域内随机采样目标（缺省模式）
    --pos X Y Z         指定位置；姿态用 --quat w x y z 或 --theta/--roll 生成
    --seq N             依次发球面边界探测序列 N 个点（确定性回归测试用）
    --action --count N  串行走 /arm_move 发 N 个目标，逐目标打印到位结果 + 批次
                        成功率汇总（演示录制 / 真机到位率统计用）

目标语义与训练采样一致：位置 torso 系均匀采样，姿态 Rx(roll)*Rz(theta) w>0。

用法:
    python3 target_publisher.py --random --interval 12.0
    python3 target_publisher.py --pos 0.30 0.25 0.20 --theta 0.0 --roll 1.5708
    python3 target_publisher.py --pos 0.30 0.25 0.20 --once
    python3 target_publisher.py --action --count 10
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import deploy_contract as dc

try:  # 延迟容忍：无 ROS2 环境时仍可 import 本模块复用采样工具
    import rclpy
except ImportError:  # pragma: no cover
    rclpy = None


def sample_random_target(rng):
    """训练采样语义：位置肩心球壳内 + 姿态 Rx(roll)*Rz(theta)（w>0）。"""
    pos = dc.sample_sphere_target(rng)
    quat = dc.quat_from_rx_rz(rng.uniform(*dc.TARGET_ROLL), rng.uniform(*dc.TARGET_THETA))
    return pos, quat


def shell_boundary_sequence():
    """球面边界探测序列（确定性，复现特定方向/半径的失败区域方便排查）。

    组成：外壳 8 极点（r_max × el/az 四角组合）+ 内壳同 8 点（r_min）+ 球域中心方向中程点。
    """
    c = np.asarray(dc.TARGET_SHELL_CENTER, dtype=np.float64)
    r_lo, r_hi = dc.TARGET_SHELL_R
    el_lo, el_hi = dc.TARGET_SHELL_ELEV
    az_lo, az_hi = dc.TARGET_SHELL_AZ
    pts = []
    for rr in (r_hi, r_lo):
        for el in (el_lo, (el_lo + el_hi) / 2.0, el_hi):
            for az in (az_lo, (az_lo + az_hi) / 2.0, az_hi):
                pts.append(c + rr * np.array([
                    np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]))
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
        self._seq = shell_boundary_sequence() if args.seq else []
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


# Action result_code → 屏显标签（0=到位 1=策略未启动 2=取消 3=执行超时）
RESULT_LABEL = {0: "✓ hit", 1: "✗ 策略未启动", 2: "✗ 取消", 3: "✗ 执行超时"}


def _beep(n):
    """终端响铃（BEL 经 ssh 透传到本地终端发声）——实拍与录屏的唯一对齐基准。

    约定首 1 声 / 尾 2 声，无需额外音频文件或播放器。
    """
    print("\a" * n, end="", flush=True)


def _spin_until(node, future, timeout_s):
    """自旋直到 future 完成；超时返回 None。"""
    t0 = time.time()
    while not future.done():
        if time.time() - t0 > timeout_s:
            return None
        rclpy.spin_once(node, timeout_sec=0.05)
    return future.result()


def run_action_sequence(node, args):
    """Action 模式：串行发 count 个目标，逐目标打印到位结果 + 批次汇总。

    串行是硬语义（arm_move_action_server 在途 goal 直接 REJECT），靠「等 result
    再发下一个」天然满足，不需要额外节拍。输出刻意用 print 而非 ROS logger：
    无 [INFO]/时间戳前缀，可直接叠屏录屏。

    返回进程退出码（0 正常 / 1 action server 未就绪）。
    """
    from g1_arm_controller_rl.action import ArmMove
    from rclpy.action import ActionClient

    client = ActionClient(node, ArmMove, "/arm_move")
    if not client.wait_for_server(timeout_sec=10.0):
        print("[ERROR] /arm_move 未就绪（先起 launch）", flush=True)
        return 1

    rng = np.random.default_rng(args.seed)
    print("=== SYNC t=0 ===", flush=True)
    _beep(1)

    ok_n, dts = 0, []
    t_all = time.time()
    for i in range(1, args.count + 1):
        # 目标：--pos 固定点；否则训练同款球域随机采样（roll/theta 留作屏显）
        if args.pos is not None:
            pos = np.asarray(args.pos, dtype=np.float64)
            roll, theta = args.roll or 0.0, args.theta or 0.0
            quat = np.asarray(args.quat) if args.quat else dc.quat_from_rx_rz(roll, theta)
        else:
            pos = dc.sample_sphere_target(rng)
            roll, theta = rng.uniform(*dc.TARGET_ROLL), rng.uniform(*dc.TARGET_THETA)
            quat = dc.quat_from_rx_rz(roll, theta)
        ori = (f"quat({quat[0]:+.3f},{quat[1]:+.3f},{quat[2]:+.3f},{quat[3]:+.3f})"
               if (args.pos is not None and args.quat)
               else f"ori(roll {np.degrees(roll):+.0f}°, theta {np.degrees(theta):+.0f}°)")

        goal = ArmMove.Goal()
        goal.target_pose.header.frame_id = dc.TORSO_FRAME
        goal.target_pose.header.stamp = node.get_clock().now().to_msg()
        goal.target_pose.pose.position.x = float(pos[0])
        goal.target_pose.pose.position.y = float(pos[1])
        goal.target_pose.pose.position.z = float(pos[2])
        (goal.target_pose.pose.orientation.w, goal.target_pose.pose.orientation.x,
         goal.target_pose.pose.orientation.y, goal.target_pose.pose.orientation.z) = quat

        head = f"[{i:02d}/{args.count}] pos({pos[0]:+.3f},{pos[1]:+.3f},{pos[2]:+.3f}) {ori}"
        t0 = time.time()
        goal_handle = _spin_until(node, client.send_goal_async(goal), 10.0)
        if goal_handle is None or not goal_handle.accepted:
            print(f"{head} → ✗ goal 被拒", flush=True)
            continue
        res = _spin_until(node, goal_handle.get_result_async(), args.timeout)
        if res is None:
            print(f"{head} → ✗ 等结果超时 {args.timeout:.0f}s", flush=True)
            continue
        dt = time.time() - t0
        code = res.result.result_code
        if code == 0:
            ok_n += 1
            dts.append(dt)
        print(f"{head} → {RESULT_LABEL.get(code, f'✗ code={code}')}  Δt {dt:.2f}s",
              flush=True)

    line = f"[SUMMARY] N={args.count}  {ok_n}/{args.count} ({ok_n / args.count * 100:.0f}%)"
    if dts:
        line += (f"  mean {np.mean(dts):.2f}s  sd {np.std(dts):.2f}s"
                 f"  max {np.max(dts):.2f}s")
    print(f"{line}  wall {time.time() - t_all:.1f}s", flush=True)
    _beep(2)
    return 0


def main():
    parser = argparse.ArgumentParser(description="G1DArm-Reach 目标发布器")
    parser.add_argument("--random", action="store_true", help="随机采样模式（缺省）")
    parser.add_argument("--seq", type=int, default=0,
                        help="球面边界探测序列，发前 N 个(<=18)")
    parser.add_argument("--pos", type=float, nargs=3, metavar=("X", "Y", "Z"))
    parser.add_argument("--quat", type=float, nargs=4, metavar=("W", "X", "Y", "Z"))
    parser.add_argument("--theta", type=float, default=None, help="指向角 rad")
    parser.add_argument("--roll", type=float, default=None, help="开合角 rad")
    parser.add_argument("--interval", type=float, default=12.0,
                        help="周期模式间隔 s（应>=episode 时长 8s）")
    parser.add_argument("--once", action="store_true", help="只发一次后退出")
    parser.add_argument("--action", action="store_true",
                        help="串行走 /arm_move 发目标并打印到位结果（配 --count）")
    parser.add_argument("--count", type=int, default=10, help="action 模式目标数")
    parser.add_argument("--seed", type=int, default=None, help="随机目标种子（复现用）")
    parser.add_argument("--timeout", type=float, default=30.0,
                        help="action 模式单个目标等待上限 s")
    args = parser.parse_args()

    import rclpy
    from rclpy.node import Node

    rclpy.init()
    node = Node("target_publisher")
    code = 0
    try:
        if args.action:
            code = run_action_sequence(node, args)
        else:
            Target_Publisher(node, args)
            rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return code


if __name__ == "__main__":
    sys.exit(main())
