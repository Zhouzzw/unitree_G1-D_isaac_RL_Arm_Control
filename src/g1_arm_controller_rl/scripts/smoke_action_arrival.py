#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""arm_move_action_server 到位判定冒烟（开发机 sim，最小可运行检查）。

全程用假 /joint_states（臂不动）+ robot_state_publisher 提供 TF，验证 action 四种结果：
  T1 目标 = 当前末端位姿               → 期望 SUCCESS (0)          — TF 真实到位 + 连续 3 拍
  T2 目标 = 球域内、离末端 >10cm 的点   → 先喂一帧轨迹，期望 EXEC_TIMEOUT (3)
  T3 目标 = 当前位姿，不喂轨迹          → 期望 PLANNING_TIMEOUT (1) — 策略未启动
  T4 目标 = 球域外一点                 → 期望 PLANNING_TIMEOUT (1) — 球域预检立即拒绝

T2 的目标刻意用 deploy_contract 的球域采样器取（而非手写坐标）：球域外目标会被
action server 的预检直接拒成 code=1（T4 用例），手写坐标容易踩到这个边界。

跑法（先 source ROS + 本工作区 install）:
    cd ~/G1D_Arm_isaac_RL_ws
    source /opt/ros/humble/setup.bash
    colcon build --base-paths src/g1_arm_controller_rl   # ⚠️ 必须 --base-paths
    source install/setup.bash
    python3 src/g1_arm_controller_rl/scripts/smoke_action_arrival.py
"""
import os
import signal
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
# 假关节位形（臂不动，只为造一条 TF）。约束：由 URDF FK 推出的末端必须落在训练球域
# 内（否则 T1/T3 的「目标=末端位姿」会被 action server 的球域预检改道成 code=1），
# 同时保留非平凡姿态以覆盖四元数比较路径。当前值 → EE≈(0.2359, 0.1772, 0.0653)，
# r=0.305、el=-36.7°、az=18.4°，姿态距单位四元数 ≈79°。脚本会打印实测值兜底。
Q_FAKE = [-0.246, 0.177, -0.156, 0.086, 0.840, 1.017, -1.177]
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
    sys.path.insert(0, _THIS_DIR)          # 与部署侧同一份契约（球域采样/判据）
    import numpy as np
    import deploy_contract as dc

    rsp_launch = _write_rsp_launch()
    env = dict(os.environ)
    procs = []
    rsp_log = open('/tmp/smoke_rsp.log', 'w')
    srv_log = open('/tmp/smoke_action_server.log', 'w')
    try:
        # ── robot_state_publisher（TF 树）──
        # start_new_session：ros2 launch / ros2 run 只是包装进程，真节点是其子进程；
        # 各自建进程组，退出时才能整组杀（否则孤儿节点残留，下次冒烟会撞上两个
        # action server —— 客户端报 "more than one action server"）。
        rsp = subprocess.Popen(
            ['ros2', 'launch', rsp_launch],
            stdout=rsp_log, stderr=subprocess.STDOUT, env=env,
            start_new_session=True)
        procs.append(('rsp', rsp))

        # ── action server（被测对象，参数用节点默认值）──
        srv = subprocess.Popen(
            ['ros2', 'run', 'g1_arm_controller_rl', 'arm_move_action_server'],
            stdout=srv_log, stderr=subprocess.STDOUT, env=env,
            start_new_session=True)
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
        p_ee = np.array([t.x, t.y, t.z])
        print(f"当前末端位姿: pos=({t.x:.4f}, {t.y:.4f}, {t.z:.4f}) "
              f"quat=({r.w:.4f}, {r.x:.4f}, {r.y:.4f}, {r.z:.4f})")
        print(f"末端在球域内(pad 0.05m): {dc.in_target_shell(p_ee, pad_m=0.05)}"
              f"  ← T1/T3 目标=末端位姿，须为 True（否则被预检改道成 code=1）")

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

        print('\n=== T2: 球域内远点 goal (期望 EXEC_TIMEOUT) ===')
        # 目标须同时满足：① 球域内（域外会被预检直接拒成 code=1，见 T4）；
        # ② 离末端 >10cm（臂不动 → 永不满足 3cm 容差 → 必 EXEC_TIMEOUT）。
        rng = np.random.default_rng(0)
        t2_pos = None
        for _ in range(1000):
            cand = dc.sample_sphere_target(rng)
            if float(np.linalg.norm(cand - p_ee)) > 0.10:
                t2_pos = cand
                break
        if t2_pos is None:
            print('  [FAIL] 1000 次采样未取到离末端 >10cm 的球域内点')
            FAIL.append('T2 采样域内远点')
        else:
            print(f"  T2 目标: ({t2_pos[0]:.4f}, {t2_pos[1]:.4f}, {t2_pos[2]:.4f})")
            out = run_goal('T2 远处 goal', make_goal(*t2_pos, quat),
                           feed_traj_after_s=0.5, timeout_s=40.0)
            if out: check('T2 超容差→执行超时', out[0], 3)

        print('\n=== T3: 目标=当前位姿但不喂轨迹 (期望 PLANNING_TIMEOUT) ===')
        out = run_goal('T3 无策略启动', make_goal(t.x, t.y, t.z, quat),
                       feed_traj_after_s=None, timeout_s=40.0)
        if out: check('T3 策略未启动→规划超时', out[0], 1)

        print('\n=== T4: 目标超出训练球域 (期望 PLANNING_TIMEOUT，且立即返回) ===')
        # 复刻 2026-09-18 真机踩到的点：半径刚超 pad 外沿（0.4256 > 0.42）。旧行为是
        # rl_policy_node 静默忽略该目标、机械臂保持旧点，action server 因保持轨迹误判
        # 「策略已启动」→ 白等满 exec_timeout 才报 code=3。预检后应在收 goal 时即拒。
        t4_pos = np.array([0.150, 0.500, 0.250])
        if dc.in_target_shell(t4_pos, pad_m=0.05):
            print('  [SKIP] 该点已在球域内（契约参数变了？），用例失效')
        else:
            out = run_goal('T4 域外 goal', make_goal(*t4_pos, quat),
                           feed_traj_after_s=None, timeout_s=30.0)
            if out:
                check('T4 域外→规划超时', out[0], 1)
                ok = out[1] < 3.0
                (PASS if ok else FAIL).append('T4 立即返回(<3s)')
                print(f"  [{'PASS' if ok else 'FAIL'}] T4 立即返回: {out[1]:.2f}s"
                      f" (<3s；旧行为需等满 exec_timeout)")

    finally:
        # 整组杀（含真节点子进程），见上面 start_new_session 注释
        for name, p in procs:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            except Exception:
                p.terminate()
        for name, p in procs:
            try:
                p.wait(timeout=5)
            except Exception:
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                except Exception:
                    p.kill()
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