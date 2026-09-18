#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# ============================================================
# real_robot.launch.py - NX 真机控制启动文件（Isaac RL 部署链）
#
# 启动: RSP + robot_interface_node + arm_move_action_server + rl_policy_node(py)
#
# 架构（RL 端到端，OMPL 规划已移除）:
#   全部节点在 NX 本地运行，开发机仅作为 SSH 终端 / 目标下发端。
#   - rl_policy_node.py（python，onnxruntime 推理）订阅 /target_pose，
#     输出 Δq 2 点流式轨迹给 robot_interface_node（话题 /planned_joint_trajectory_L）
#   - robot_interface_node 通过 Unitree SDK 下发真机（50Hz，执行中替换 + 软停）
#   - arm_move_action_server 保留 Action 接口（上层兼容），内部转发 RL 链
#
# 用法:
#   # 左臂真机控制（real 模式，需 -DG1_REAL_ROBOT=ON 编译）
#   ros2 launch g1_arm_controller_rl real_robot.launch.py robot_mode:=real
#
#   # 本机 sim 冒烟（无真机 SDK 时唯一可跑模式，Gz 无消费者仅看日志/话题）
#   ros2 launch g1_arm_controller_rl real_robot.launch.py
#
#   # 调整控制频率
#   ros2 launch g1_arm_controller_rl real_robot.launch.py control_rate:=100.0
# ============================================================

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os
import sys


def _resolve_default_model_path() -> str:
    """探测开发机/NX 工作区的 Isaac RL 策略模型，避免硬编码单机路径。

    部署链在两台机器上跑：开发机（Humble）路径与 NX（Foxy，真机）工作区
    （嵌套在 qs_arm_vision 下）不同。取存在的那份；两机都没有则退回 NX
    路径（真机部署主场景），由命令行 model_path:= 覆盖。
    """
    candidates = [
        # 开发机
        '/home/qskj-2/G1D_Arm_isaac_RL_ws/models/g1d_arm_reach_policy.onnx',
        # NX 真机（远程工作区）
        '/home/unitree/qs_arm_vision/src/G1D_Arm_isaac_RL_ws/models/g1d_arm_reach_policy.onnx',
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return candidates[-1]


def generate_launch_description():

    pkg_controller = get_package_share_directory('g1_arm_controller_rl')
    urdf_path = os.path.join(pkg_controller, 'urdf', 'g1_d.urdf')

    with open(urdf_path, 'r') as f:
        robot_description = f.read()

    # 到位判据（容差）与坐标系名的权威源 = deploy_contract.py（训练/部署单一定义源，
    # scripts/ 随包装到 share 下）。注入给 action server，避免在 C++ 里另存一份漂移。
    sys.path.insert(0, os.path.join(pkg_controller, 'scripts'))
    import deploy_contract as dc

    # ── 参数 ──
    arm_side               = LaunchConfiguration('arm_side',                default='left')
    robot_mode             = LaunchConfiguration('robot_mode',              default='real')
    control_rate           = LaunchConfiguration('control_rate',            default='50.0')
    vel_limit              = LaunchConfiguration('velocity_limit_rad_s',    default='3.0')
    action_smooth          = LaunchConfiguration('action_smooth',           default='0.0')
    ws_pad                 = LaunchConfiguration('ws_pad_m',                default='0.05')
    velocity_scale_enable  = LaunchConfiguration('velocity_scale_enable',   default='false')
    exec_timeout           = LaunchConfiguration('exec_timeout_s',          default='10.0')
    settle_ticks           = LaunchConfiguration('settle_ticks',            default='3')
    planning_timeout       = LaunchConfiguration('planning_timeout',        default='10.0')
    model_path             = LaunchConfiguration('model_path',
                               default=_resolve_default_model_path())

    declare_arm_side = DeclareLaunchArgument(
        'arm_side', default_value='left',
        description='Arm side: left | right')

    declare_control_rate = DeclareLaunchArgument(
        'control_rate', default_value='50.0',
        description='Control loop frequency (Hz)')

    declare_vel_limit = DeclareLaunchArgument(
        'velocity_limit_rad_s', default_value='3.0',
        description='Max joint velocity (rad/s)。⚠️ 锚定实测增量语义下 v_lim·dt = 伺服'
                    '最大跟踪误差 = 力矩上限（kp×该值）：3.0→肩 12 N·m 才抬得起臂；'
                    '老项目 1.2 是积分器语义+接口拒收层的调参值，不适用本链（0=关，'
                    '=纯训练语义，每拍增量仍有 DQ_MAX·|act| 兜底）。2026-08-26 真机实证')

    declare_action_smooth = DeclareLaunchArgument(
        'action_smooth', default_value='0.0',
        description='部署侧动作低通滤波 EMA 系数 α（0=关闭默认，1=全平滑）。'
                    '实测：滤波只平滑小颤振、治不了到位发散，且给环路加相位滞后。'
                    '默认关；如需二次平滑可开（0.7~0.9）')

    declare_robot_mode = DeclareLaunchArgument(
        'robot_mode', default_value='real',
        description='运行模式: real（NX 真机，需 -DG1_REAL_ROBOT=ON 编译）/ '
                    'sim（本机冒烟，发 Gz 无消费者仅看链路）')

    declare_velocity_scale = DeclareLaunchArgument(
        'velocity_scale_enable', default_value='false',
        description='低速测试: 超速轨迹等比缩放而非拒绝（true 时生效）')

    declare_exec_timeout = DeclareLaunchArgument(
        'exec_timeout_s', default_value='10.0',
        description='执行超时(s)：策略启动后多久仍未到位即 abort（训练 episode 8s，'
                    '留余量给起始段收敛）')

    declare_settle_ticks = DeclareLaunchArgument(
        'settle_ticks', default_value='3',
        description='到位需连续命中的拍数（20Hz 轮询，3 拍≈150ms）——防单拍掠过容差球'
                    '被误判到位')

    declare_planning_timeout = DeclareLaunchArgument(
        'planning_timeout', default_value='10.0',
        description='策略启动超时（策略未运行 / 目标超出训练球域被丢弃时 abort）')

    declare_model_path = DeclareLaunchArgument(
        'model_path', default_value=_resolve_default_model_path(),
        description='RL 策略 ONNX 模型路径（自动探测开发机/NX，可命令行覆盖）')

    # ── 1. robot_state_publisher（TF 广播，RViz/调试需要）──
    robot_state_pub = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        parameters=[{
            'robot_description': robot_description,
        }],
    )

    # ── 2. robot_interface_node（real 模式，Unitree SDK 下发真机）──
    # sigterm_timeout='10': 软停（缓降到 hang + 失能）约 3.5s，留余量防止
    #   launch 默认 5s 超时升级 SIGTERM 打断软停导致手臂坠落。
    robot_interface = Node(
        package='g1_arm_controller_rl',
        executable='robot_interface_node',
        name='robot_interface_node',
        output='screen',
        sigterm_timeout='10',
        parameters=[{
            'robot_mode': robot_mode,
            'arm_side': arm_side,
            'control_rate': control_rate,
            'velocity_limit_rad_s': vel_limit,
            'velocity_scale_enable': velocity_scale_enable,
            'publish_idle_state': True,
            'joint_limits_file': os.path.join(
                pkg_controller, 'config', 'joint_limits.yaml'),
        }],
    )

    # ── 3. arm_move_action_server（Action 编排层）──
    # 到位判定 = 策略启动后，TF 取末端位姿对照本 goal 目标，连续 settle_ticks 拍
    # 落在 pos_tol/orient_tol 内才 succeed（判据与坐标系从 deploy_contract 注入）
    # 球域预检 = 收到 goal 先判目标是否在训练球域内，域外不转发 /target_pose 直接
    # PLANNING_TIMEOUT（球域几何同样从 deploy_contract 注入，与 rl_policy_node 同源）
    action_server = Node(
        package='g1_arm_controller_rl',
        executable='arm_move_action_server',
        name='arm_move_action_server',
        output='screen',
        parameters=[{
            'planning_timeout': planning_timeout,
            'exec_timeout_s': exec_timeout,
            'settle_ticks': settle_ticks,
            'pos_tol_m': dc.POS_TOL_M,
            'orient_tol_rad': dc.ORIENT_TOL_RAD,
            'torso_frame': dc.TORSO_FRAME,
            'ee_frame': dc.EE_FRAME,
            'ws_pad_m': ws_pad,
            'shell_center': list(dc.TARGET_SHELL_CENTER),
            'shell_r': list(dc.TARGET_SHELL_R),
            'shell_elev': list(dc.TARGET_SHELL_ELEV),
            'shell_az': list(dc.TARGET_SHELL_AZ),
        }],
    )

    # ── 4. rl_policy_node.py（python，onnxruntime 推理，本项目 Isaac 语义）──
    # 订阅 /target_pose + /joint_states + TF(torso<-ee) → ONNX 推理 →
    # 发布 /planned_joint_trajectory_L（2 点流式，喂 robot_interface_node）
    # velocity_limit_rad_s: 命令限速在 rl_policy 侧（每帧 ≤ limit·dt）。
    # 策略节点为 python（onnxruntime 推理），此处用系统 python3 直启。
    # ⚠️ 必须用系统 python 绝对路径：NX shell 里 conda (base) 自动激活时裸
    # 'python3' 解析到 miniconda py3.13，Foxy rclpy 的 C 扩展是按系统
    # py3.8 编的 → ModuleNotFoundError。两机 /usr/bin/python3 均带齐依赖
    # （NX: ORT1.16.3 --user；开发机 Humble: ORT1.23.2）。
    rl_policy = ExecuteProcess(
        cmd=['/usr/bin/python3',
             os.path.join(pkg_controller, 'scripts', 'rl_policy_node.py'),
             '--ros-args',
             '-p', ['model_path:=', model_path],
             '-p', ['control_rate:=', control_rate],
             '-p', ['velocity_limit_rad_s:=', vel_limit],
             '-p', ['action_smooth:=', action_smooth],
             '-p', ['ws_pad_m:=', ws_pad],
        ],
        output='screen',
    )

    return LaunchDescription([
        declare_arm_side,
        declare_control_rate,
        declare_vel_limit,
        declare_action_smooth,
        declare_velocity_scale,
        declare_exec_timeout,
        declare_settle_ticks,
        declare_planning_timeout,
        declare_model_path,
        declare_robot_mode,

        robot_state_pub,
        robot_interface,
        action_server,
        rl_policy,
    ])
