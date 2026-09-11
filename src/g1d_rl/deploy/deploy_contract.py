# SPDX-License-Identifier: Apache-2.0
"""部署契约（deploy contract）— 训练/部署两侧必须逐位一致的固定常量与组拼逻辑。

单一定义源：ROS2 节点 / ONNX 导出 / 复刻验证测试全部 import 本文件，
禁止在别处复制这些数值（老项目曾因双份维护漂移出 sim2real 不一致，08-19 坑）。
纯 python + numpy，不依赖 torch/isaaclab，机器人侧可直接拷走本文件使用。

数值来源（2026-08-25 快照）：
    - 关节名/限位      assets/robots/unitree_g1d.py G1D_JOINT_ORDER/G1D_JOINT_POS_LIMITS
                       （权威源=参考 g1_left_arm.xml，已写入 USD joint prim）
    - dq_max/scale     tasks/manipulation/mdp/actions.py JointDeltaPositionActionCfg.scale
    - pos_obs_scale    tasks/manipulation/mdp/observations.py ee_pos_torso/goal_pos
    - 到位容差         default_env_cfg.py _REACH_POS_TOL/_REACH_ORIENT_TOL
    - 控制周期         default_env_cfg.py sim.dt(0.005) x decimation(4) = 0.02s
    - 目标球域         default_env_cfg.py _GOAL_CENTER/_GOAL_R/_GOAL_ELEV/_GOAL_AZ/THETA/ROLL
                       （2026-08-26 起盒采样弃用改肩心球壳，ADR 0003）
一致性由 test_obs_replication.py 对活环境逐项校验兜底。
"""
import numpy as np

# === 任务维度 ===
OBS_DIM = 28   # q_norm(7)+dq(7)+ee_pos(3)+ee_quat(4)+goal_pos(3)+goal_quat(4)
ACT_DIM = 7

# === 控制 ===
SIM_DT = 0.005
DECIMATION = 4
CONTROL_DT = SIM_DT * DECIMATION   # 0.02s = 50Hz 控制周期
DQ_MAX = 0.15                      # 单步关节增量上限 (rad)，= 动作 scale

# === 观测 ===
POS_OBS_SCALE = 0.5                # obs 位置量(ee_pos/goal_pos)归一化常数

# === 到位判据（决策 13）===
POS_TOL_M = 0.03       # 位置容差 3cm
ORIENT_TOL_RAD = 0.0873  # 姿态容差 ~5deg

# === 关节（顺序=训练 obs/act 排布，勿动）===
JOINT_NAMES = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
]

# 关节限位 (rad)，顺序同 JOINT_NAMES；来源 unitree_g1d.py G1D_JOINT_POS_LIMITS
Q_LOW = np.array([-3.0892, -1.5882, -2.618, -1.0472, -1.97222, -1.61443, -1.61443])
Q_HIGH = np.array([2.6704, 2.2515, 2.618, 2.0944, 1.97222, 1.61443, 1.61443])

# === 坐标系 ===
TORSO_FRAME = "torso_link"             # 根系（fix_base 锚定，训练 root 恒正立不动）
EE_FRAME = "left_wrist_yaw_link"       # 末端 link 本体原点（训练 ee=body 原点，无 site 偏移！）

# === 目标球域（相对 torso 系，m/rad；ADR 0003 可达空间重塑）——工作空间过滤用同一只球 ===
# pos = center + r·[cos(el)cos(az), cos(el)sin(az), sin(el)]，el 仰角(+上)/az 方位角(+x->+y 左)
TARGET_SHELL_CENTER = (0.0039563, 0.10022, 0.24778)  # shoulder_pitch 关节 torso 系位置
TARGET_SHELL_R = (0.11, 0.37)      # 厚壳半径 m（IK 校准定稿 2026-08-26，docs/workspace_calibration.md §5）
TARGET_SHELL_ELEV = (-1.0472, 1.0472)   # 仰角 rad ≈ (-60°, +60°)
TARGET_SHELL_AZ = (-0.52, 1.75)     # 方位角 rad ≈ (-30°, +100°)，左前半球
TARGET_THETA = (-1.5708, 1.5708)   # 指向角 绕宏观 Z
TARGET_ROLL = (-1.5708, 1.5708)    # 开合角 绕宏观 X

# === ROS2 话题契约（与真机侧 g1_arm_controller 包既有链路对齐，勿改）===
TOPIC_JOINT_STATES = "/joint_states"
TOPIC_TARGET_POSE = "/target_pose"          # PoseStamped, frame_id 必须为 torso_link
# 现役 g1_arm_controller(g1_d 分支) 分臂话题：_L=左臂 7 关节（2026-08-25 NX 侦察确认；
# 单臂部署只用 _L，双臂隔离暂不接）。接口硬约束：执行中拒收 + 点间速度 ≤0.5 rad/s。
TOPIC_TRAJECTORY_LEFT = "/planned_joint_trajectory_L"
# 老合并话题（g1_arm_controller_rl 旧栈），现役 NX 无消费者，降级保留防误用
TOPIC_TRAJECTORY = "/planned_joint_trajectory"


# === 四元数工具（numpy 版，语义=训练侧 mdp/observations.py）===
# 约定：四元数组排 (w, x, y, z)，与 Isaac/ROS 一致


def quat_normalize_pos_w(q):
    """归一化并翻转使 w>0（消除 q/-q 双覆盖，同一姿态唯一表示）。q: (...,4)。"""
    q = np.asarray(q, dtype=np.float64)
    q = q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-9)
    flip = q[..., 0:1] < 0
    return np.where(flip, -q, q)


def quat_shortest_angle(q1, q2):
    """四元数最短旋转角 (0~pi rad)：2*arccos(|dot|)。输入 (...,4) 已归一化。"""
    dot = np.clip(np.abs(np.sum(np.asarray(q1) * np.asarray(q2), axis=-1)), 0.0, 1.0)
    return 2.0 * np.arccos(dot)


def quat_from_rx_rz(roll, theta):
    """目标姿态四元数 = Rx(roll)*Rz(theta)（世界轴组合，训练 commands.py 同款）。

    q = qz(theta) 内核 qx(roll)（Hamilton 右乘），闭式解：
        w = cos(t/2)cos(r/2), x = cos(t/2)sin(r/2),
        y = sin(t/2)sin(r/2), z = sin(t/2)cos(r/2)
    返回已 w>0 归一化。theta: 指向角，roll: 开合角。
    """
    ht, hr = theta * 0.5, roll * 0.5
    q = np.array(
        [
            np.cos(ht) * np.cos(hr),
            np.cos(ht) * np.sin(hr),
            np.sin(ht) * np.sin(hr),
            np.sin(ht) * np.cos(hr),
        ]
    )
    return quat_normalize_pos_w(q)


# === obs 组拼（部署版，与训练 28 维逐位对齐）===


def compose_obs(q, dq, ee_pos_torso, ee_quat, goal_pos, goal_quat):
    """组 28 维观测向量（float32），语义严格对齐训练 mdp/observations.py。

    与老 MuJoCo 部署节点的两处关键差异（勿按老代码复刻！）：
        1. ee_pos = 末端相对 torso 的单偏移 (ee - root)，无「双偏移」
           （老训练侧有 (ee-torso)-torso 的双偏移 bug 被部署复刻；
             新 Isaac 训练 ee_pos_torso = body_pos_w - root_pos_w 单偏移）
        2. 无 EE_OFFSET site 补偿——新训练末端 = left_wrist_yaw_link 本体原点，
           不再是 MuJoCo site left_wrist_end（老项目有 [0.0415,0.003,0] 偏移）

    Args:
        q:            当前关节角 (7,) rad
        dq:           关节速度 (7,) rad/s
        ee_pos_torso: 末端位置在 torso 系下的坐标 (3,) m
                      （=TF lookup(torso_link <- left_wrist_yaw_link) 平移量；
                        torso 正立时等价于世界系差 body_pos_w - root_pos_w）
        ee_quat:      末端姿态四元数 (4,)=(w,x,y,z)（torso 系；内部做 w>0 归一化）
        goal_pos:     目标位置 torso 系 (3,) m
        goal_quat:    目标姿态四元数 (4,)（内部做 w>0 归一化）
    """
    q = np.asarray(q, dtype=np.float64)
    dq = np.asarray(dq, dtype=np.float64)
    span = np.maximum(Q_HIGH - Q_LOW, 1e-6)
    q_norm = (q - Q_LOW) / span
    ee_pos_scaled = np.asarray(ee_pos_torso, dtype=np.float64) / POS_OBS_SCALE
    ee_q = quat_normalize_pos_w(ee_quat)
    goal_pos_scaled = np.asarray(goal_pos, dtype=np.float64) / POS_OBS_SCALE
    goal_q = quat_normalize_pos_w(goal_quat)
    return np.concatenate(
        [
            q_norm,
            dq,
            ee_pos_scaled,
            ee_q,
            goal_pos_scaled,
            goal_q,
        ]
    ).astype(np.float32)


def clip_action_to_limits(q_cmd):
    """关节命令限幅到限位内（发布前安全兜底）。"""
    return np.clip(q_cmd, Q_LOW, Q_HIGH)


def sample_sphere_target(rng):
    """按训练同款球域语义采一个目标位置（torso 系 (3,) m）。rng: np.random.Generator。

    与训练 commands.py sphere 分支同式；姿态仍由调用方用 quat_from_rx_rz(TARGET_ROLL/THETA) 生成。
    """
    r = rng.uniform(*TARGET_SHELL_R)
    el = rng.uniform(*TARGET_SHELL_ELEV)
    az = rng.uniform(*TARGET_SHELL_AZ)
    c = np.asarray(TARGET_SHELL_CENTER, dtype=np.float64)
    return c + r * np.array([
        np.cos(el) * np.cos(az),
        np.cos(el) * np.sin(az),
        np.sin(el),
    ])


def in_target_shell(pos, pad_m=0.0):
    """目标位置是否在训练球域内（可加 pad 放宽）。工作空间过滤用。

    判据：距肩心半径 + 仰角/方位角都落在采样区间内。
    pad_m 语义 = 边界向外放 pad_m 米：半径直接加；角度余量按该点当前半径换算
    （pad_ang = pad_m / r），避免米/弧度混用。
    """
    d = np.asarray(pos, dtype=np.float64) - np.asarray(TARGET_SHELL_CENTER, dtype=np.float64)
    rr = float(np.linalg.norm(d))
    el = float(np.arctan2(d[2], np.hypot(d[0], d[1])))
    az = float(np.arctan2(d[1], d[0]))
    pad_ang = pad_m / max(rr, 1e-6)
    return (
        TARGET_SHELL_R[0] - pad_m <= rr <= TARGET_SHELL_R[1] + pad_m
        and TARGET_SHELL_ELEV[0] - pad_ang <= el <= TARGET_SHELL_ELEV[1] + pad_ang
        and TARGET_SHELL_AZ[0] - pad_ang <= az <= TARGET_SHELL_AZ[1] + pad_ang
    )
