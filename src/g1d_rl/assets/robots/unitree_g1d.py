"""
G1D 机械臂资产配置（占位）。

被 env_cfg import（`from g1d_rl.assets.robots.unitree_g1d import G1D_ARM_CFG`）。
待明确 G1D 单臂资产来源后填充，参照 unitree.py 的 UnitreeUsdFileCfg / UnitreeUrdfFileCfg 风格。
"""
# import isaaclab.sim as sim_utils
# from isaaclab.assets import ArticulationCfg, AssetBaseCfg
# from isaaclab.utils import configclass

# # TODO: 配置 G1D 机械臂来源
# G1D_URDF_PATH = "assets/robots/g1d/g1d.urdf"  # 或 USD 路径

# @configclass
# class G1DArmArticulationCfg(ArticulationCfg):
#     joint_sdk_names: list[str] = None
#     soft_joint_pos_limit_factor = 0.9

# G1D_ARM_CFG = G1DArmArticulationCfg(
#     meta_info=ArticulationCfg.MetaInfoCfg(
#         joint_pos_limits=...,
#         joint_velocity_limits=...,
#         joint_armature=...,
#         joint_stiffness=...,
#         joint_damping=...,
#     ),
#     init_state=ArticulationCfg.InitialStateCfg(  # 初始位形
#         joint_pos={...},
#     ),
#     actuators={
#         "arm": ImplicitActuatorCfg(
#             joint_names_expr=["joint_*"],
#             effort_limit=...,
#             velocity_limit=...,
#             stiffness=...,
#             damping=...,
#         ),
#     },
#     spawn=sim_utils.UrdfFileCfg(  # 或 UsdFileCfg
#         urdf_path=G1D_URDF_PATH,
#         fix_base=True,  # 单臂固定在底座
#     ),
# )
