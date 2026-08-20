"""
G1D 机械臂任务环境配置（占位骨架）。

参照 unitree_rl_lab 的 tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py 的
ManagerBasedRLEnv 组织方式。这是一个可编译的结构模板，具体数值/项待需求明确后填充。

结构（自底向上）：
    SceneCfg       场景（机械臂 + 地面/目标体）
    ActionsCfg     动作空间（如关节位置增量 Δq 或绝对角度）
    ObservationsCfg 观测组（policy/critic）
    RewardsCfg     奖励项
    TerminationsCfg 终止条件
    EventCfg       随机化事件（初始化、域随机化）
    RobotEnvCfg    汇总（继承 ManagerBasedRLEnvCfg）
    RobotPlayEnvCfg 回放用配置（关闭随机化）
"""
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from g1d_rl.assets.robots.unitree_g1d import G1D_ARM_CFG  # TODO: 资产配置待明确
from g1d_rl.tasks.manipulation import mdp


@configclass
class RobotSceneCfg(InteractiveSceneCfg):
    """场景：G1D 机械臂 + 地面（+ 目标物体，任务而定）。"""

    # 机械臂
    robot: ArticulationCfg = G1D_ARM_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # 地面
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
    )

    # 目标物体（reaching/grasp 任务）— TODO 按任务填充
    # target = RigidObjectCfg(
    #     prim_path="{ENV_REGEX_NS}/Target",
    #     spawn=...,
    #     init_state=RigidObjectCfg.InitialStateCfg(pos=..., rot=...),
    # )

    # 灯光
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=1000.0, color=(0.75, 0.75, 0.75)),
    )


@configclass
class ActionsCfg:
    """动作空间（占位，示例关节位置增量）。动作空间大小 = num_actions，待任务定。"""

    # joint_pos = mdp.ActionsCfg.JointPosActionCfg(
    #     asset_name="robot",
    #     joint_names=[...],  # 待定
    #     scale=0.1,
    #     use_default_offset=True,
    # )
    pass


@configclass
class ObservationsCfg:
    """观测组：policy + critic（示例结构，项待任务定）。"""

    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos, params={"asset_cfg": SceneEntityCfg("robot")})
        joint_vel = ObsTerm(func=mdp.joint_vel, params={"asset_cfg": SceneEntityCfg("robot")})
        # 末端位姿 / 目标位姿等，待任务定
        actions = ObsTerm(func=mdp.last_action)

    @configclass
    class CriticCfg(PolicyCfg):
        """critic 常含额外遮蔽信息；若无差异可省略（继承 policy）。"""

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class RewardsCfg:
    """奖励项（占位，具体权重/项待任务定，参考 unitree_lab RewardsCfg）。"""

    # 示例（reaching）：
    # end_effector_pos_tracking = RewTerm(
    #     func=mdp.end_effector_pos_tracking, weight=1.0,
    #     params={"asset_cfg": SceneEntityCfg("robot"), "command_name": "target_pose"},
    # )
    pass


@configclass
class TerminationsCfg:
    """终止条件（占位）。"""

    # time_out = DoneTerm(func=mdp.time_out, time_out=True)  # 默认都有
    pass


@configclass
class EventCfg:
    """随机化事件（占位）：重置机械臂位形、目标采样、域随机化等，待任务定。"""

    pass


@configclass
class RobotEnvCfg(ManagerBasedRLEnvCfg):
    """汇总配置，继承 ManagerBasedRLEnvCfg。"""

    # 场景
    scene: RobotSceneCfg = RobotSceneCfg(num_envs=4096, env_spacing=2.5)

    # 基础配置
    decimation = 4  # 控制频率 = sim dt 倒数 / decimation（示例，待定）
    episode_length_s = 10.0

    # managers
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()


@configclass
class RobotPlayEnvCfg(RobotEnvCfg):
    """回放/推理配置：关闭随机化，保证可复现。"""

    # events: EventCfg = EventCfg()  # 关闭随机化事件（按需要覆盖为空）
    pass
