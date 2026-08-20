"""
G1D 机械臂（G1 人形左臂，单臂，fix_base）资产配置。

数值来源：参考项目 ~/G1D_Arm_RL_ws/src/envs/assets/g1_left_arm.xml（2026-08-06 分级 PD）。
7 关节 + 末端软性灵巧手。ADR 0002 决定「复用参考项目 mesh（STL）转 USD」。

⚠️ 零资源阶段：mesh→USD 转换需在 Isaac Lab 环境中用 USD 工具完成（未做）。
  本文件元数据已按参考 XML 填实，`usd_path` 指向待转换产物，转换后需核对
  joint 顺序/限位与 XML 一致（转换工具应保留关节名，便于核对）。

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
from isaaclab.sim import UsdFileCfg, PhysicsMaterialCfg  # UsdFileCfg≈sim_utils.UsdFileCfg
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

# 关节限位 (min, max) rad — 参考 XML range
G1D_JOINT_POS_LIMITS = {
    "left_shoulder_pitch_joint": (-3.0892, 2.6704),
    "left_shoulder_roll_joint": (-1.5882, 2.2515),
    "left_shoulder_yaw_joint": (-2.618, 2.618),
    "left_elbow_joint": (-1.0472, 2.0944),
    "left_wrist_roll_joint": (-1.97222, 1.97222),
    "left_wrist_pitch_joint": (-1.61443, 1.61443),
    "left_wrist_yaw_joint": (-1.61443, 1.61443),
}

# PD 增益（kp≈stiffness, kd≈damping）— 参考 XML position actuator kp/kv
G1D_JOINT_STIFFNESS = [200.0, 200.0, 80.0, 120.0, 40.0, 40.0, 40.0]
G1D_JOINT_DAMPING = [5.0, 5.0, 3.0, 3.0, 1.5, 1.5, 1.5]
# effort limit (N·m) — 参考 XML actuatorfrcrange 上限
G1D_JOINT_EFFORT = [25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0]


@configclass
class G1DArmArticulationCfg(ArticulationCfg):
    """G1D 单臂资产配置。

    保留关节 sdk 名（供部署导出）与软限位系数。
    """

    joint_sdk_names: list[str] = None
    soft_joint_pos_limit_factor: float = 0.9


G1D_ARM_CFG = G1DArmArticulationCfg(
    # 物理材料（默认地面摩擦，reaching 无足地交互，保持基础）
    # meta_info 显式给限位/增益，确保不依赖 USD 未转化前缺省
    meta_info=ArticulationCfg.MetaInfoCfg(
        joint_pos_limits=G1D_JOINT_POS_LIMITS,
        joint_velocity_limits={"joint_.*": 1e6},  # 参考 XML 无显式速度上限，放宽
        joint_stiffness=[float(f) for f in G1D_JOINT_STIFFNESS],
        joint_damping=[float(f) for f in G1D_JOINT_DAMPING],
        joint_armature=[0.01] * 7,  # 参考 XML armature=0.01
    ),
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
        # 单组隐式 PD（课下驱动 kp/kv 分级见 meta_info），effort 按关节限幅
        "arm": ImplicitActuatorCfg(
            joint_names_expr=[".*_joint"],
            effort_limit=G1D_JOINT_EFFORT,
            velocity_limit=1e6,
            stiffness=G1D_JOINT_STIFFNESS,
            damping=G1D_JOINT_DAMPING,
        ),
    },
    spawn=UsdFileCfg(
        usd_path=G1D_ARM_USD_PATH,
        activate_contact_sensors=False,
        fix_base=True,  # 单臂固定在底座（torso 锚定世界）
        physics_material=PhysicsMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    ),
)