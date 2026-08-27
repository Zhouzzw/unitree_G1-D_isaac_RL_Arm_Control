"""
事件（随机化）：关节初始化 + DR 全家桶 + push 力矩冲量（ADR 0004）。

DR 全家桶（每次 reset 采一套新物理参数；Play 配置统一关）：
    质量（全身非腕 ×0.8~1.2 / 腕部独立宽区间近似夹爪附加质量）
    PD 增益（kp/kd 同 scale ±20%，真机执行器公差）
    关节摩擦（USD 基线 0 → abs 绝对采样 U(0,0.5) N·m）
    动作延迟（在 actions.DelayedJointDeltaPositionAction 内实现，非事件项）
push：关节力矩冲量（复刻参考项目决策 21），强度/开关实时读目标命令项当前课程阶段，
与跳变课程同步渐进（stage 表内 push_scale 门控）。
"""
from __future__ import annotations

import torch

from isaaclab.envs.mdp.events import (  # noqa: F401
    apply_external_force_torque,
    randomize_actuator_gains,
    randomize_joint_parameters,
    randomize_rigid_body_mass,
)
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

__all__ = [
    "apply_external_force_torque",
    "reset_arm_joints",
    "zero_joint_effort",
    "PushJointTorque",
    "GatedRandomizeMass",
    "GatedRandomizeActuatorGains",
    "GatedRandomizeJointParameters",
]


def reset_arm_joints(env, env_ids, asset_cfg: SceneEntityCfg, std: float = 0.02, randomize: bool = True):
    """重置关节：零位 + 高斯扰动 N(0, std)（对齐参考 _reset_state init_q_std=0.02）。

    完全对称零位 → 失败；加小幅扰动打破对称（决策 15 初始化语义）。
    0.54 EventTerm 对 reset 事件以 func(env, env_ids, **params) 调用，故须显式 `env_ids` 参数。

    2026-08-22 修正：不复用 `find_joints(".*")` —— 0.54 对全匹配返回 `slice(None)`，
    `torch.as_tensor` 直接报 "Could not infer dtype of slice"；改用 `torch.arange` 全关节。
    env_ids 兼容 slice（PhysX 后端不接受 slice 作为 env 索引，统一转 int 张量）。
    """
    robot = env.scene[asset_cfg.name]
    # 关节索引：显式指定优先（兼容 int 列表/切片），否则取全部关节
    if asset_cfg.joint_ids is not None:
        ids = asset_cfg.joint_ids
        idx = torch.arange(robot.num_joints, device=robot.device)[ids] \
            if isinstance(ids, slice) else torch.as_tensor(ids, device=robot.device)
    else:
        idx = torch.arange(robot.num_joints, device=robot.device)
    # env 索引：slice → 全量序列（int 张量统一）
    if isinstance(env_ids, slice):
        env_idx = torch.arange(env.num_envs, device=robot.device)
    else:
        env_idx = torch.as_tensor(env_ids, device=robot.device)
    default_pos = robot.data.default_joint_pos[:, idx][env_idx].clone()
    if randomize and std > 0.0:
        default_pos = default_pos + torch.randn_like(default_pos) * std
    robot.write_joint_state_to_sim(position=default_pos, velocity=torch.zeros_like(default_pos), joint_ids=idx, env_ids=env_idx)


def _resolve_env_ids(env, env_ids, device) -> "torch.Tensor":
    """env_ids 防御性归一化为 int64 索引张量（slice→全量 / bool 掩码→nonzero 索引）。

    ⚠️ 实测踩坑：interval/reset 路径传入的 env_ids 形态不保证是索引（曾出现
    「值 [512,7]、索引结果 [1,7]」崩溃 = 布尔掩码语义）；统一转索引后再做缓冲行写。
    """
    if isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=device)
    if env_ids is None:
        return torch.empty(0, dtype=torch.long, device=device)
    if env_ids.dtype == torch.bool:
        return env_ids.nonzero(as_tuple=True)[0].to(device)
    return env_ids.to(device)


def zero_joint_effort(env, env_ids, asset_cfg: SceneEntityCfg):
    """episode 重置时清零力矩缓冲（防 push 残留跨 episode；set_dof_actuation_forces 每步都发缓冲）。

    ⚠️ 直接行写 data.joint_effort_target：set_joint_effort_target 的双索引广播分支
    对「tensor env_ids × slice」组合形状语义脆弱。
    """
    robot = env.scene[asset_cfg.name]
    ids = _resolve_env_ids(env, env_ids, robot.device)
    if ids.numel() > 0:
        robot.data.joint_effort_target[ids] = 0.0


class PushJointTorque(ManagerTermBase):
    """关节力矩冲量 push（复刻参考项目决策 21，仿 unitree push_robot interval 模式）。

    mode="interval"，触发节奏由 EventTermCfg.interval_range_s 控制（随机间隔到点调用）；
    强度与开关**实时读**目标命令项当前课程阶段（follow_curriculum[stage].push_scale，
    0=本阶段不推），与跳变课程同步渐进——先学会跟跳变，再加抗扰。
    注入路径：set_joint_effort_target 写力矩缓冲 → PhysX 隐式 PD 外加性力
    （ImplicitActuator.compute 纯透传 → 缓冲持久到覆写 → 到期必须显式写零）。
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._robot = None
        self._remaining = None  # per-env 冲量剩余控制步数
        self._dbg_printed = False

    def __call__(
        self,
        env,
        env_ids,
        asset_cfg: SceneEntityCfg,
        command_name: str = "target_pose",
        push_max_joints: int = 2,
        duration_steps: int = 2,
    ):
        if self._robot is None:  # 惰性初始化（构造时 scene 尚未构建）
            self._robot = env.scene[asset_cfg.name]
            self._remaining = torch.zeros(env.num_envs, device=self._robot.device, dtype=torch.long)
        robot = self._robot
        env_ids = _resolve_env_ids(env, env_ids, robot.device)
        # -- 到期冲量清零（直接行写缓冲，形状语义确定；见 _resolve_env_ids 注释）--
        just_expired = (self._remaining == 1).nonzero(as_tuple=True)[0]
        if just_expired.numel() > 0:
            robot.data.joint_effort_target[just_expired] = 0.0
        self._remaining = (self._remaining - 1).clamp(min=0)
        # -- 课程阶段门控（scale=0 的阶段不推）--
        stage = env.command_manager.get_term(command_name).current_stage
        scale = stage.push_scale
        if scale <= 0.0 or env_ids.numel() == 0:
            return
        # -- 随机选 1~push_max_joints 个关节 + 随机方向，τ = scale × effort_limit --
        #   ⚠️ joint_effort_limits 是每环境张量 (num_envs, num_joints)，须按触发行索引
        #   （曾误当全局 (7,) 用 unsqueeze → τ 多一维 512 致广播崩溃）
        n = env_ids.shape[0]
        num_joints = robot.num_joints
        effort_limit = robot.data.joint_effort_limits.to(robot.device)[env_ids]  # (n, 7)
        k = torch.randint(1, push_max_joints + 1, (n,), device=robot.device)
        order = torch.argsort(torch.rand(n, num_joints, device=robot.device), dim=-1)
        col = torch.arange(num_joints, device=robot.device).unsqueeze(0)
        picked = torch.zeros(n, num_joints, dtype=torch.bool, device=robot.device)
        picked.scatter_(1, order, col < k.unsqueeze(1))  # 按 rand 序取前 k 个关节
        sign = torch.where(torch.rand(n, num_joints, device=robot.device) < 0.5, -1.0, 1.0)
        tau = picked.float() * sign * (scale * effort_limit)
        if not self._dbg_printed:  # 一次性现场打印（首次 push 的形状/设备核对）
            print(
                f"[PushJointTorque] 首推: env_ids={tuple(env_ids.shape)}/{env_ids.dtype} "
                f"buf={tuple(robot.data.joint_effort_target.shape)} tau={tuple(tau.shape)} "
                f"scale={scale} k_mean={k.float().mean():.2f}",
                flush=True,
            )
            self._dbg_printed = True
        robot.data.joint_effort_target[env_ids] = tau
        self._remaining[env_ids] = duration_steps


class GatedRandomizeMass(randomize_rigid_body_mass):
    """enable 门控包装（Play/回放关 DR 用）：params["enable"]=False 时跳过随机化。

    ⚠️ 显式签名透传：ManagerBase 静态校验不支持 **kwargs（VAR_KEYWORD 参数名会参与
    签名匹配导致 ValueError），须逐一镜像父类 __call__ 参数。
    """

    def __call__(
        self,
        env,
        env_ids,
        asset_cfg: SceneEntityCfg,
        mass_distribution_params: tuple[float, float],
        operation: str,
        distribution: str = "uniform",
        recompute_inertia: bool = True,
        min_mass: float = 1e-6,
        enable: bool = True,
    ):
        if not enable:
            return
        super().__call__(
            env, env_ids,
            asset_cfg=asset_cfg,
            mass_distribution_params=mass_distribution_params,
            operation=operation,
            distribution=distribution,
            recompute_inertia=recompute_inertia,
            min_mass=min_mass,
        )


class GatedRandomizeActuatorGains(randomize_actuator_gains):
    """enable 门控包装（同上），kp/kd scale 随机化。"""

    def __call__(
        self,
        env,
        env_ids,
        asset_cfg: SceneEntityCfg,
        stiffness_distribution_params: tuple[float, float] | None = None,
        damping_distribution_params: tuple[float, float] | None = None,
        operation: str = "abs",
        distribution: str = "uniform",
        enable: bool = True,
    ):
        if not enable:
            return
        super().__call__(
            env, env_ids,
            asset_cfg=asset_cfg,
            stiffness_distribution_params=stiffness_distribution_params,
            damping_distribution_params=damping_distribution_params,
            operation=operation,
            distribution=distribution,
        )


class GatedRandomizeJointParameters(randomize_joint_parameters):
    """enable 门控包装（同上），关节摩擦/armature 随机化。"""

    def __call__(
        self,
        env,
        env_ids,
        asset_cfg: SceneEntityCfg,
        friction_distribution_params: tuple[float, float] | None = None,
        armature_distribution_params: tuple[float, float] | None = None,
        lower_limit_distribution_params: tuple[float, float] | None = None,
        upper_limit_distribution_params: tuple[float, float] | None = None,
        operation: str = "abs",
        distribution: str = "uniform",
        enable: bool = True,
    ):
        if not enable:
            return
        super().__call__(
            env, env_ids,
            asset_cfg=asset_cfg,
            friction_distribution_params=friction_distribution_params,
            armature_distribution_params=armature_distribution_params,
            lower_limit_distribution_params=lower_limit_distribution_params,
            upper_limit_distribution_params=upper_limit_distribution_params,
            operation=operation,
            distribution=distribution,
        )