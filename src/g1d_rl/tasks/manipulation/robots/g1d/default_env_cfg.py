"""
G1DArm-Reach 任务环境配置（基础 reaching，决策 8/9/12/13/14 全量复刻参考项目 config.py）。

结构自底向上（对齐 unitree_rl_lab）+ 本域自建 mdp：
    SceneCfg        场景（单臂 + 地面 + 目标可视点）
    CommandsCfg     TargetPoseCommand（目标位姿采样，决策 14）
    ActionsCfg      JointDeltaPositionAction（Δq 增量，决策 9）
    ObservationsCfg 28 维（决策 12：q/dq/ee_pos/ee_quat/goal）
    RewardsCfg      8 项（决策 13 权重直搬）
    TerminationsCfg time_out（固定 episode，无提前终止）
    EventCfg        关节初始化 +（push 预留，首版关）
    G1DArmReachCfg  汇总
    G1DArmPlayEnvCfg 回放（关随机化）

✅ 状态（2026-08-22）：编译验证 M1/M2/M3 全绿 + 30iter 训练冒烟通过
  （4942 steps/s、episode 331 步、零异常终止）；全部数值与参考项目一致，训练期未再改动。
"""
import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import (
    EventTermCfg as EventTerm,
    ObservationGroupCfg as ObsGroup,
    ObservationTermCfg as ObsTerm,
    RewardTermCfg as RewTerm,
    SceneEntityCfg,
    TerminationTermCfg as DoneTerm,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from g1d_rl.assets.robots.unitree_g1d import (
    G1D_ARM_CFG as ROBOT_CFG,
    G1D_JOINT_ORDER,
)
from g1d_rl.tasks.manipulation import mdp

# --------------------------------------------------------------------------
# 任务参数（决策 8/9/13/14，直搬参考 config.py）
# --------------------------------------------------------------------------
_DQ_MAX = 0.15            # 单步 Δq 上限 (rad)
_POS_OBS_SCALE = 0.5      # obs 位置量归一化常数
_REACH_POS_TOL = 0.03     # 到位位置容差 (m)
_REACH_ORIENT_TOL = 0.0873  # 到位姿态容差 (rad, ~5°)
_NEAR_TOL = 0.05          # 接近阈值 (m)
# -- 目标球域（可达空间重塑 ADR 0003；初值=用户给定，IK 校准 docs/workspace_calibration.md 后定稿）--
_GOAL_CENTER = (0.0039563, 0.10022, 0.24778)  # shoulder_pitch 关节 torso 系位置（g1_left_arm.xml）
# 厚壳半径 m —— IK 校准定稿（2026-08-26，docs/workspace_calibration.md）：r_max 0.37（P5，
# 外圈 [0.37,0.43) 仅 35.4% 可达）/ r_min 0.11（<0.10 带仅 ~70% 可达）。臂展上界 0.4105。
_GOAL_R = (0.11, 0.37)
_GOAL_ELEV = (-1.0472, 1.0472)  # 仰角 rad ≈ (-60°, +60°)（08-26 拍板扩带；补扫 2744 点扩展带可达 96~100%）
_GOAL_AZ = (-0.52, 1.75)    # 方位角 rad ≈ (-30°, +100°)，左前半球
# 旧盒采样留档（2026-08-26 弃用：远角距肩 0.586m > 臂展 0.41m 物理不可达，失败统计失真）：
# _TARGET_X = (0.10, 0.43); _TARGET_Y = (0.05, 0.45); _TARGET_Z = (0.05, 0.35)
_TARGET_THETA = (-1.5708, 1.5708)  # ±90° 指向
_TARGET_ROLL  = (-1.5708, 1.5708)  # ±90° 开合

_EE_FRAME = "left_wrist_yaw_link"
_CMD = "target_pose"


@configclass
class G1DArmSceneCfg(InteractiveSceneCfg):
    """场景：G1D 单臂 + 地面 + 目标可视标记 + 灯光。"""

    robot: ArticulationCfg = ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
    )
    # 目标位置可视标记：由 TargetPoseCommand.debug_vis 的 VisualizationMarkers 红球提供
    # （8-25 修复：原静态占位球钉死在 env 原点、永不移动，曾误导 GUI 判读）
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=1000.0, color=(0.75, 0.75, 0.75)),
    )


@configclass
class CommandsCfg:
    """目标位姿命令（决策 8/14，episode 内固定，reset 重采样）。"""

    target_pose = mdp.TargetPoseCommandCfg(
        asset_name="robot",
        ranges=mdp.ReachGoalRanges(
            mode="sphere",
            center=_GOAL_CENTER,
            r=_GOAL_R,
            elevation=_GOAL_ELEV,
            azimuth=_GOAL_AZ,
            theta=_TARGET_THETA,
            roll=_TARGET_ROLL,
        ),
        resampling_time_range=(8.0, 8.0),  # = episode 时长 → 每 episode 采样一次
        num_commands=7,                     # [pos(3), quat(4)]
        debug_vis=True,                     # 目标红球（修复：随命令同步，GUI/回放可见）
    )


@configclass
class ActionsCfg:
    """动作空间：Δq 增量（决策 9），scale = dq_max。"""

    joint_delta_pos = mdp.JointDeltaPositionActionCfg(
        asset_name="robot",
        joint_names=G1D_JOINT_ORDER,
        scale=_DQ_MAX,
    )


@configclass
class ObservationsCfg:
    """观测 28 维（决策 12）：q(7)+dq(7)+ee_pos(3)+ee_quat(4)+goal_pos(3)+goal_quat(4)。"""

    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos_norm = ObsTerm(
            func=mdp.joint_pos_norm, params={"asset_cfg": SceneEntityCfg("robot")}
        )
        joint_vel = ObsTerm(func=mdp.joint_vel, params={"asset_cfg": SceneEntityCfg("robot")})
        ee_pos = ObsTerm(
            func=mdp.ee_pos_torso,
            params={"asset_cfg": SceneEntityCfg("robot"), "frame": _EE_FRAME, "scale": _POS_OBS_SCALE},
        )
        ee_quat = ObsTerm(
            func=mdp.ee_quat,
            params={"asset_cfg": SceneEntityCfg("robot"), "frame": _EE_FRAME},
        )
        goal_pos  = ObsTerm(func=mdp.goal_pos,  params={"command_name": _CMD, "scale": _POS_OBS_SCALE})
        goal_quat = ObsTerm(func=mdp.goal_quat, params={"command_name": _CMD})

    @configclass
    class CriticCfg(PolicyCfg):
        """critic 与 policy 同构（28 维，无特权信息）。"""

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class RewardsCfg:
    """8 项奖励（决策 13，权重直搬 config.py，reward_shape="quad"）。"""

    # -- 任务
    reach_pos_l2 = RewTerm(
        func=mdp.reach_pos_l2, weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot"), "frame": _EE_FRAME, "command_name": _CMD},
    )
    reach_orient_l2 = RewTerm(
        func=mdp.reach_orient_l2, weight=-0.3,
        params={"asset_cfg": SceneEntityCfg("robot"), "frame": _EE_FRAME, "command_name": _CMD},
    )
    # -- 平滑 / 约束
    action_l2    = RewTerm(func=mdp.action_l2, weight=-0.01)
    action_rate  = RewTerm(func=mdp.action_rate_l2, weight=-0.6)
    path_penalty = RewTerm(
        func=mdp.path_penalty, weight=-0.01,
        params={"asset_cfg": SceneEntityCfg("robot"), "frame": _EE_FRAME, "command_name": _CMD,
                "pos_tol": _REACH_POS_TOL, "orient_tol": _REACH_ORIENT_TOL, "dq_max": _DQ_MAX},
    )
    joint_out_of_bound = RewTerm(
        func=mdp.joint_out_of_bound, weight=-5.0, params={"asset_cfg": SceneEntityCfg("robot")}
    )
    # -- 稀疏信号
    near_bonus = RewTerm(
        func=mdp.near_bonus, weight=5.0,
        params={"asset_cfg": SceneEntityCfg("robot"), "frame": _EE_FRAME, "command_name": _CMD,
                "near_tol": _NEAR_TOL},
    )
    success_bonus = RewTerm(
        func=mdp.success_bonus, weight=2.0,
        params={"asset_cfg": SceneEntityCfg("robot"), "frame": _EE_FRAME, "command_name": _CMD,
                "pos_tol": _REACH_POS_TOL, "orient_tol": _REACH_ORIENT_TOL},
    )


@configclass
class TerminationsCfg:
    """终止：time_out 固定 episode（决策 13，无提前终止）。"""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class EventCfg:
    """事件：关节初始化（决策 15 init_q_std=0.02）。push 预留（首版关闭）。"""

    reset_arm_joints = EventTerm(
        func=mdp.reset_arm_joints, mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot"), "std": 0.02, "randomize": True},
    )
    # push 扰动（决策 21，首版关闭；启用时放开并以 0 起步强度细调）
    # push_robot = EventTerm(
    #     func=mdp.apply_external_force_torque, mode="interval",
    #     interval_range_s=(5.0, 8.0),
    #     params={"asset_cfg": SceneEntityCfg("robot", body_names=[_EE_FRAME]),
    #             "force_range": (0.0, 0.0), "torque_range": (0.0, 0.0)},
    # )


@configclass
class G1DArmReachCfg(ManagerBasedRLEnvCfg):
    """基础 reaching 汇总配置（继承 ManagerBasedRLEnvCfg）。"""

    scene: G1DArmSceneCfg = G1DArmSceneCfg(num_envs=1024, env_spacing=2.0)
    decimation = 4                 # sim.dt·decimation = 控制周期 0.02s (50Hz)
    episode_length_s = 8.0         # 固定 episode 时长

    commands:     CommandsCfg     = CommandsCfg()
    actions:      ActionsCfg      = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards:      RewardsCfg      = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events:       EventCfg        = EventCfg()

    def __post_init__(self):
        super().__post_init__()
        # 控制频率 50Hz：50Hz 控制周期求整后须含整数物理步
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        # 目标可视球由 TargetPoseCommand.debug_vis 驱动（commands.py _debug_vis_callback
        # 每帧把红球摆到采样目标 world 位姿；原静态占位球 8-25 已移除）


@configclass
class G1DArmPlayEnvCfg(G1DArmReachCfg):
    """回放/评估：关闭随机化保证可复现 + 小批量。"""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        # 回放固定初始位形（关随机化，选可复现）
        self.events.reset_arm_joints.params["randomize"] = False