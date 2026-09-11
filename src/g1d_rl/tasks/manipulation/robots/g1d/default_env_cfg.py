# SPDX-License-Identifier: Apache-2.0
"""
G1DArm-Reach 任务环境配置（基础 reaching + 课程/DR 改造 ADR 0004）。

结构自底向上（对齐 unitree_rl_lab）+ 本域自建 mdp：
    SceneCfg        场景（单臂 + 地面 + 目标可视点）
    CommandsCfg     TargetPoseCommand（目标位姿采样 + 跳变课程）
    ActionsCfg      DelayedJointDeltaPositionAction（Δq 增量 + 动作延迟 DR）
    ObservationsCfg 28 维（决策 12：q/dq/ee_pos/ee_quat/goal）
    RewardsCfg      8 项（决策 13 权重直搬）
    TerminationsCfg time_out（固定 episode，无提前终止）
    EventCfg        关节初始化 + DR 全家桶（质量/PD 增益/摩擦）+ push 按课程渐进
    G1DArmReachCfg  汇总
    G1DArmPlayEnvCfg 回放（关课程关 DR，口径可复现）

✅ 状态（2026-08-22）：编译验证 M1/M2/M3 全绿 + 30iter 训练冒烟通过
  （4942 steps/s、episode 331 步、零异常终止）；全部数值与参考项目一致，训练期未再改动。
"""
import math
import os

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

# DR 质量随机化的 body 集合：7 个臂 link 去掉腕部（腕由 rand_wrist_mass 单独宽区间处理）
_DR_BODY_NAMES = [
    "left_shoulder_pitch_link",
    "left_shoulder_roll_link",
    "left_shoulder_yaw_link",
    "left_elbow_link",
    "left_wrist_roll_link",
    "left_wrist_pitch_link",
]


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
    """目标位姿命令（决策 8/14 + 跳变课程 ADR 0004，训练期按全局步数渐进）。"""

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
        curriculum_enable=True,             # 训练开课程；Play 配置关（口径可复现）
        follow_curriculum=mdp.default_follow_curriculum(),
    )


@configclass
class ActionsCfg:
    """动作空间：Δq 增量（决策 9）+ 动作延迟 DR（ADR 0004，模拟真机 DDS 滞后）。"""

    joint_delta_pos = mdp.DelayedJointDeltaPositionActionCfg(
        asset_name="robot",
        joint_names=G1D_JOINT_ORDER,
        scale=_DQ_MAX,
        delay_max_steps=2,  # U{0,1,2} 控制步延迟 @50Hz；Play 配置置 0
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
    """事件：关节初始化 + DR 全家桶 + push（ADR 0004；Play 配置统一关）。"""

    reset_arm_joints = EventTerm(
        func=mdp.reset_arm_joints, mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot"),
                "std": 0.02, "randomize": True, "mode": "full"},
    )
    # 保真初始复位：保持关节当前位形仅清速度（对应真机执行中切目标；让策略学到
    # episode 中途位形变化下的连续控制）。默认关闭（与全随机二选一，见事件注释）；
    # Play/eval 必须关（否则覆盖 home 复位 → eval 起始位形不可复现）。
    hold_state_on_reset = EventTerm(
        func=mdp.hold_joint_state, mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot"), "enable": False},
    )
    # -- DR 质量：全身非腕 link ×0.8~1.2（inertia 同比例重算，保持惯量/质量比）--
    rand_mass = EventTerm(
        func=mdp.GatedRandomizeMass, mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=_DR_BODY_NAMES),
                "mass_distribution_params": (0.8, 1.2), "operation": "scale",
                "recompute_inertia": True, "enable": True},
    )
    # -- DR 腕部质量独立宽区间：真机夹爪 0.3~0.5kg 真实附加，全局倍率盖不住。
    #    参考项目是「全局×腕部」级联乘积，此处单区间近似产品分布
    #   （IsaacLab 质量项内部先重置 default 再随机化，两次调用不叠加，无法直接级联）--
    rand_wrist_mass = EventTerm(
        func=mdp.GatedRandomizeMass, mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=[_EE_FRAME]),
                "mass_distribution_params": (0.8, 3.0), "operation": "scale",
                "recompute_inertia": True, "enable": True},
    )
    # -- DR PD 增益：kp/kd 同 scale ±20%（真机执行器公差；隐式 PD 经 write_*_to_sim 生效）--
    rand_gains = EventTerm(
        func=mdp.GatedRandomizeActuatorGains, mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot"),
                "stiffness_distribution_params": (0.8, 1.2),
                "damping_distribution_params": (0.8, 1.2),
                "operation": "scale", "enable": True},
    )
    # -- DR 摩擦：USD 基线为 0，scale 无效 → abs 绝对采样 U(0, 0.5) N·m（库仑摩擦阈值量级，
    #    对齐参考项目「真机摩擦随温度/磨损变化」动机）--
    rand_friction = EventTerm(
        func=mdp.GatedRandomizeJointParameters, mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot"),
                "friction_distribution_params": (0.0, 0.5), "operation": "abs",
                "enable": True},
    )
    # -- push 关节力矩冲量：间隔触发，强度/开关实时读 target_pose 当前课程阶段
    #   （stage 表内 push_scale 门控 → 课程前期自动不推）；40ms 短时冲量 --
    push_arm = EventTerm(
        func=mdp.PushJointTorque, mode="interval", interval_range_s=(5.0, 8.0),
        params={"asset_cfg": SceneEntityCfg("robot"), "command_name": _CMD,
                "push_max_joints": 2, "duration_steps": 2},
    )
    # 重置清力矩缓冲（防上一 episode 的 push 残留推力带入新 episode）
    zero_effort_on_reset = EventTerm(
        func=mdp.zero_joint_effort, mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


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
        # 课程阈值缩放（冒烟快速跨阶段用：G1D_CURRICULUM_SCALE=1e-6 → 500 iter 走完全部阶段；
        # 默认 1.0 = 原课程表）
        scale = float(os.environ.get("G1D_CURRICULUM_SCALE", "1.0"))
        for st in self.commands.target_pose.follow_curriculum:
            st.step = int(st.step * scale)
        # 目标可视球由 TargetPoseCommand.debug_vis 驱动（commands.py _debug_vis_callback
        # 每帧把红球摆到采样目标 world 位姿；原静态占位球 8-25 已移除）


@configclass
class G1DArmPlayEnvCfg(G1DArmReachCfg):
    """回放/评估：关课程关 DR 保证可复现 + 小批量（口径与 ≥90% 基线定义一致）。"""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        # 回放固定初始位形（关随机化，选可复现）
        self.events.reset_arm_joints.params["randomize"] = False
        self.events.reset_arm_joints.params["mode"] = "home"
        # 保真复位旁路：保持当前位形会覆盖 home 复位 → eval 起始位形不可复现，必须关
        self.events.hold_state_on_reset.params["enable"] = False
        # -- ADR 0004：训练期课程/DR 全部旁路 --
        self.commands.target_pose.curriculum_enable = False  # 目标 episode 内固定
        self.actions.joint_delta_pos.delay_max_steps = 0      # 无动作延迟
        self.events.rand_mass.params["enable"] = False
        self.events.rand_wrist_mass.params["enable"] = False
        self.events.rand_gains.params["enable"] = False
        self.events.rand_friction.params["enable"] = False
        # push 由课程阶段门控（stage0 push_scale=0 → 自动不推），无需额外开关