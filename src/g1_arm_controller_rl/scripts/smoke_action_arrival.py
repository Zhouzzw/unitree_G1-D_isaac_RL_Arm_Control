#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""arm_move_action_server 到位判定冒烟（开发机 sim，最小可运行检查）。

全程用假 /joint_states（臂不动）+ robot_state_publisher 提供 TF，验证 action 三种结果：
  T1 目标 = 当前末端位姿           → 期望 SUCCESS (0)          — TF 真实到位 + 连续 3 拍
  T2 目标 = 当前位姿 + 0.3m          → 先喂一帧轨迹，期望 EXEC_TIMEOUT (3)
  T3 目标 = 当前位姿，不喂轨迹        → 期望 PLANNING_TIMEOUT (1) — 策略未启动

跑法（先 source ROS + 本工作区 install）:
    cd ~/G1D_Arm_isaac_RL_ws
    source /opt/ros/humble/setup.bash
    colcon build --base-paths src/g1_arm_controller_rl   # ⚠️ 必须 --base-paths
    source install/setup.bash
    python3 src/g1_arm_controller_rl/scripts/smoke_action_arrival.py
"""
import os
import subprocess
import sys
import tempfile
import time

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from tf2_ros import Buffer, TransformListener

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
URDF = os.path.join(_THIS_DIR, '..', 'urdf', 'g1_d.urdf')

JOINTS = [
    'left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint',
    'left_elbow_joint', 'left_wrist_roll_joint', 'left_wrist_pitch_joint',
    'left_wrist_yaw_joint',
]
Q_FAKE = [0.3, 0.2, 0.0, 0.9, 0.0, 0.3, 0.0]
TORSO, EE = 'torso_link', 'left_wrist_yaw_link'

RESULT_LABEL = {0: 'SUCCESS(到位)', 1: 'PLANNING_TIMEOUT', 2: 'CANCELLED',
                3: 'EXEC_TIMEOUT'}

PASS, FAIL = [], []


def check(name, got, want):
    ok = (got == want)
    (PASS if ok else FAIL).append(name)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: "
          f"result_code={got} ({RESULT_LABEL.get(got, '?')}), 期望 {want}")


def spin_until(node, fut, timeout_s):
    """自旋直到 future 完成；超时返回 None。"""
    t0 = time.time()
    while not fut.done():
        if time.time() - t0 > timeout_s:
            return None
        rclpy.spin_once(node, timeout_sec=0.05)
    return fut.result()


def _write_rsp_launch():
    """生成只起 robot_state_publisher 的临时 launch（提供 TF 树）。"""
    with open(URDF) as f:
        robot_description = f.read()
    content = f"""import os
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             name='robot_state_publisher',
             parameters=[{{'robot_description': {robot_description!r}}}],
             output='screen'),
    ])
"""
    fd, path = tempfile.mkstemp(suffix='.launch.py')
    with os.fdopen(fd, 'w') as f:
        f.write(content)
    return path


def main():
    from g1_arm_controller_rl.action import ArmMove

    rsp_launch = _write_rsp_launch()
    env = dict(os.environ)
    procs = []
    rsp_log = open('/tmp/smoke_rsp.log', 'w')
    srv_log = open('/tmp/smoke_action_server.log', 'w')
    try:
        # ── robot_state_publisher（TF 树）──
        rsp = subprocess.Popen(
            ['ros2', 'launch', rsp_launch],
            stdout=rsp_log, stderr=subprocess.STDOUT, env=env)
        procs.append(('rsp', rsp))

        # ── action server（被测对象，参数用节点默认值）──
        srv = subprocess.Popen(
            ['ros2', 'run', 'g1_arm_controller_rl', 'arm_move_action_server'],
            stdout=srv_log, stderr=subprocess.STDOUT, env=env)
        procs.append(('action_server', srv))

        rclpy.init()
        node = Node('smoke_client')

        js = JointState()
        js.name = list(JOINTS)
        js.position = list(Q_FAKE)
        js.velocity = [0.0] * len(JOINTS)
        js_pub = node.create_publisher(JointState, '/joint_states', 10)

        def publish_js():
            # 必须带真实时间戳：RSP 用 joint_states 的 stamp 给可动关节打 TF 时间，
            # 不填=全 t=0，lookup(latest) 会因无 common time 而失败
            js.header.stamp = node.get_clock().now().to_msg()
            js_pub.publish(js)

        node.create_timer(0.05, publish_js)

        traj_pub = node.create_publisher(JointTrajectory,
                                         '/planned_joint_trajectory_L', 10)
        tf_buffer = Buffer()
        TransformListener(tf_buffer, node)

        # ── 等 TF 就绪，读当前末端位姿 ──
        print('等待 TF 树 (torso_link <- left_wrist_yaw_link) ...')
        ee_tf = None
        last_ex = None
        t0 = time.time()
        while time.time() - t0 < 30.0:
            rclpy.spin_once(node, timeout_sec=0.1)
            try:
                ee_tf = tf_buffer.lookup_transform(TORSO, EE, rclpy.time.Time())
                break
            except Exception as ex:
                last_ex = ex
        if ee_tf is None:
            print(f'!! TF 未就绪，冒烟中止: {last_ex}'); return 1
        t = ee_tf.transform.translation
        r = ee_tf.transform.rotation
        print(f"当前末端位姿: pos=({t.x:.4f}, {t.y:.4f}, {t.z:.4f}) "
              f"quat=({r.w:.4f}, {r.x:.4f}, {r.y:.4f}, {r.z:.4f})")

        client = ActionClient(node, ArmMove, '/arm_move')
        if not client.wait_for_server(timeout_sec=15.0):
            print('!! action server 未就绪，冒烟中止'); return 1

        def make_goal(x, y, z, q):
            g = ArmMove.Goal()
            g.target_pose.header.frame_id = TORSO
            g.target_pose.header.stamp = node.get_clock().now().to_msg()
            g.target_pose.pose.position.x = float(x)
            g.target_pose.pose.position.y = float(y)
            g.target_pose.pose.position.z = float(z)
            g.target_pose.pose.orientation.w = float(q[0])
            g.target_pose.pose.orientation.x = float(q[1])
            g.target_pose.pose.orientation.y = float(q[2])
            g.target_pose.pose.orientation.z = float(q[3])
            return g

        def run_goal(name, goal, feed_traj_after_s=None, timeout_s=40.0):
            print(f"\n--- {name} ---")
            gh = spin_until(node, client.send_goal_async(goal), 15.0)
            if gh is None or not gh.accepted:
                print('  [FAIL] goal 未被接受'); FAIL.append(name); return None
            t_start = time.time()
            fed = False
            res_fut = gh.get_result_async()
            while not res_fut.done():
                if time.time() - t_start > timeout_s:
                    print('  [FAIL] 等结果超时'); FAIL.append(name); return None
                if (feed_traj_after_s is not None and not fed
                        and time.time() - t_start > feed_traj_after_s):
                    tj = JointTrajectory()
                    tj.joint_names = list(JOINTS)
                    p = JointTrajectoryPoint()
                    p.positions = list(Q_FAKE)
                    p.time_from_start.sec = 0
                    p.time_from_start.nanosec = 20_000_000
                    tj.points = [p]
                    traj_pub.publish(tj)
                    print('  (已喂一帧 /planned_joint_trajectory_L 触发策略启动)')
                    fed = True
                rclpy.spin_once(node, timeout_sec=0.05)
            elapsed = time.time() - t_start
            code = res_fut.result().result.result_code
            print(f'  耗时 {elapsed:.2f}s')
            return code, elapsed

        quat = [r.w, r.x, r.y, r.z]
        print('\n=== T1: 目标=当前位姿 (期望 SUCCESS) ===')
        out = run_goal('T1 同位置 goal', make_goal(t.x, t.y, t.z, quat),
                       feed_traj_after_s=0.5, timeout_s=30.0)
        if out: check('T1 同位置→到位', out[0], 0)

        print('\n=== T2: 目标=当前位姿+0.3m (期望 EXEC_TIMEOUT) ===')
        out = run_goal('T2 远处 goal', make_goal(t.x + 0.3, t.y, t.z, quat),
                       feed_traj_after_s=0.5, timeout_s=40.0)
        if out: check('T2 超容差→执行超时', out[0], 3)

        print('\n=== T3: 目标=当前位姿但不喂轨迹 (期望 PLANNING_TIMEOUT) ===')
        out = run_goal('T3 无策略启动', make_goal(t.x, t.y, t.z, quat),
                       feed_traj_after_s=None, timeout_s=40.0)
        if out: check('T3 策略未启动→规划超时', out[0], 1)

    finally:
        for name, p in procs:
            p.terminate()
        for p in procs:
            try:
                p[1].wait(timeout=5)
            except Exception:
                p[1].kill()
        rsp_log.close()
        srv_log.close()
        try:
            os.remove(rsp_launch)
        except Exception:
            pass
        try:
            rclpy.shutdown()
        except Exception:
            pass

    print(f"\n===== 冒烟结果: {len(PASS)} PASS / {len(FAIL)} FAIL =====")
    if FAIL:
        print('FAILED:', FAIL)
    return 1 if FAIL else 0


if __name__ == '__main__':
    sys.exit(main())