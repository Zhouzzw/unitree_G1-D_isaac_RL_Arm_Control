# SPDX-License-Identifier: Apache-2.0
"""
G1D 机械臂（G1 人形左臂，单臂，fix_base）资产配置。

数值来源：参考项目 ~/G1D_Arm_RL_ws/src/envs/assets/g1_left_arm.xml（2026-08-06 分级 PD）。
7 关节 + 末端软性灵巧手。ADR 0002 决定「复用参考项目 mesh（STL）转 USD」。

✅ 2026-08-21 编译验证修正：IsaacLab 0.54 已移除旧版 `ArticulationCfg.MetaInfoCfg`，
  限位/armature 改由 USD joint prim 承载（convert_arm_to_usd.py 已写 Limit/Drive），
  PD/effort/velocity 经 ImplicitActuatorCfg 显式 dict（0.54 只收 float/dict，不收 list）。

关节名/参数（对齐部署 left_arm_active 顺序）：
    joint                    limit (rad)              kp  kd(kv)  effort(N·m)
    left_shoulder_pitch  (-3.0892,  2.6704)         200   5.0     ±25
    left_shoulder_roll   (-1.5882,  2.2515)         200   5.0     ±25
    left_shoulder_yaw    (-2.618 ,  2.618 )          80   3.0     ±25
    left_elbow           (-1.0472,  2.0944)         120   3.0     ±25
    left_wrist_roll      (-1.97222, 1.97222)         40   1.5     ±25
    left_wrist_pitch     (-1.61443, 1.61443)         40   1.5     ±5
    left_wrist_yaw       (-1.61443, 1.61443)         40   1.5     ±5
"""
from isaaclab.utils import configclass
from isaaclab.assets import ArticulationCfg
from isaaclab.sim import UsdFileCfg  # UsdFileCfg≈sim_utils.UsdFileCfg
from isaaclab.actuators import ImplicitActuatorCfg

# 单臂 USD 产物：由 g1d/convert_arm_to_usd.py 在 Isaac 环境装配生成
#   （源：g1d/g1_left_arm.xml + g1d/meshes/*.STL，STL 已 gitignore，见 g1d/README.md）
G1D_ARM_USD_PATH = "assets/robots/g1d/g1d_left_arm.usd"

# 7 关节顺序（部署 left_arm_active 顺序，与参考 XML 一致）
G1D_JOINT_ORDER = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
]

# 关节限位 (min, max) rad — 参考 XML range（同时写入 USD joint prim，此处供部署核对/导出）
G1D_JOINT_POS_LIMITS = {
    "left_shoulder_pitch_joint": (-3.0892, 2.6704),
    "left_shoulder_roll_joint": (-1.5882, 2.2515),
    "left_shoulder_yaw_joint": (-2.618, 2.618),
    "left_elbow_joint": (-1.0472, 2.0944),
    "left_wrist_roll_joint": (-1.97222, 1.97222),
    "left_wrist_pitch_joint": (-1.61443, 1.61443),
    "left_wrist_yaw_joint": (-1.61443, 1.61443),
}

# PD 增益（kp≈stiffness, kd≈damping）— 参考 XML position actuator kp/kv（0.54 需 dict 正则）
G1D_JOINT_STIFFNESS = {
    "left_shoulder_pitch_joint": 200.0,
    "left_shoulder_roll_joint": 200.0,
    "left_shoulder_yaw_joint": 80.0,
    "left_elbow_joint": 120.0,
    "left_wrist_roll_joint": 40.0,
    "left_wrist_pitch_joint": 40.0,
    "left_wrist_yaw_joint": 40.0,
}
G1D_JOINT_DAMPING = {
    "left_shoulder_pitch_joint": 5.0,
    "left_shoulder_roll_joint": 5.0,
    "left_shoulder_yaw_joint": 3.0,
    "left_elbow_joint": 3.0,
    "left_wrist_roll_joint": 1.5,
    "left_wrist_pitch_joint": 1.5,
    "left_wrist_yaw_joint": 1.5,
}
# effort limit (N·m) — 参考 XML actuator frcrange 上限
G1D_JOINT_EFFORT = {
    "left_shoulder_pitch_joint": 25.0,
    "left_shoulder_roll_joint": 25.0,
    "left_shoulder_yaw_joint": 25.0,
    "left_elbow_joint": 25.0,
    "left_wrist_roll_joint": 25.0,
    "left_wrist_pitch_joint": 5.0,
    "left_wrist_yaw_joint": 5.0,
}


@configclass
class G1DArmArticulationCfg(ArticulationCfg):
    """G1D 单臂资产配置。

    保留关节 sdk 名（供部署导出）与软限位系数。
    """

    joint_sdk_names: list[str] = None
    soft_joint_pos_limit_factor: float = 0.9


G1D_ARM_CFG = G1DArmArticulationCfg(
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "left_shoulder_pitch_joint": 0.0,
            "left_shoulder_roll_joint": 0.0,
            "left_shoulder_yaw_joint": 0.0,
            "left_elbow_joint": 0.0,
            "left_wrist_roll_joint": 0.0,
            "left_wrist_pitch_joint": 0.0,
            "left_wrist_yaw_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    actuators={
        # 单组隐式 PD（kp/kv/effort 分级显式 dict；限位/armature 由 USD joint prim 承载）
        "arm": ImplicitActuatorCfg(
            joint_names_expr=[".*_joint"],
            effort_limit_sim=G1D_JOINT_EFFORT,
            stiffness=G1D_JOINT_STIFFNESS,
            damping=G1D_JOINT_DAMPING,
            # 关节转子惯量：参考 XML `<joint armature="0.01">`、unitree_rl_lab G1 各 actuator 同值。
            # 缺失时腕部 link 惯量仅 ~5e-5 kg·m²，PD 在 dt=5ms 数值发散（实测 step1 即 ±2.7e5 rad/s→NaN）
            armature=0.01,
        ),
    },
    spawn=UsdFileCfg(
        usd_path=G1D_ARM_USD_PATH,
        activate_contact_sensors=False,
        # fix_base 由 USD 内 torso 的 FixedJoint→world 承载（0.54 无 fix_base 字段）
    ),
)