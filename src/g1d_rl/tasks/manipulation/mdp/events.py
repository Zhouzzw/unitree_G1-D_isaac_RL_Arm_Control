# SPDX-License-Identifier: Apache-2.0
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
    "hold_joint_state",
    "zero_joint_effort",
    "PushJointTorque",
    "GatedRandomizeMass",
    "GatedRandomizeActuatorGains",
    "GatedRandomizeJointParameters",
]


def reset_arm_joints(
    env, env_ids, asset_cfg: SceneEntityCfg,
    std: float = 0.02, randomize: bool = True, mode: str = "full",
    limit_margin: float = 0.08,
):
    """重置关节初始位形（三种模式，ADR 0004 升级）。

    mode:
      "full"    默认｜训练：限位**安全子空间**内均匀采样任意位形（拉起鲁棒性）——
                安全子空间 = 限位两侧各内缩 `limit_margin × 跨度`（默认 8% → 覆盖 84%
                区间），避免采到极限边缘触发 `joint_out_of_bound` 数值误判。
      "full_half" 探索辅助｜全随机里混「限位前半程」域（≤midpoint），制造中位域样本——
                纯 full 分布 EE 在中间球带概率低，策略会依赖 EE 初始观测；混后半程
                域样本教它不依赖。仅与 mode="full" 配套用。
      "home"     旧语义｜零位 + 高斯 N(0, std)（Play/eval 复现用，可复现基线）。
    速度恒清零。
    ⚠️ 限位本身 = 机械安全空间（限位内连杆不相碰 + sim filter_collisions），全限位采样
    不会产生「插穿身体」的不可达位形；余量主要是规避极限边缘的数值陷阱。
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
    if randomize and mode != "home":
        # 安全子空间：每侧内缩 margin×跨度（lim 为每 env 张量 (num_envs, num_joints, 2)）
        limits = robot.data.joint_pos_limits[:, idx]
        lo, hi = limits[..., 0], limits[..., 1]
        span = hi - lo
        lo_safe, hi_safe = lo + limit_margin * span, hi - limit_margin * span
        q = lo_safe + torch.rand_like(lo) * (hi_safe - lo_safe)  # 全域 U(lo_safe,hi_safe)
        if mode == "full_half":
            # 限位前半程域 [lo_safe, midpoint]（混合均匀采样，制造中位 EE 样本）
            q = lo_safe + torch.rand_like(lo) * (hi_safe - lo_safe) * 0.5
        init_pos = q[env_idx]
    else:
        default_pos = robot.data.default_joint_pos[:, idx][env_idx].clone()
        if randomize and std > 0.0:  # mode="home" + randomize=True：旧小噪声语义
            default_pos = default_pos + torch.randn_like(default_pos) * std
        init_pos = default_pos
    robot.write_joint_state_to_sim(position=init_pos, velocity=torch.zeros_like(init_pos), joint_ids=idx, env_ids=env_idx)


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


def hold_joint_state(env, env_ids, asset_cfg: SceneEntityCfg, enable: bool = True):
    """保真初始复位：仅清速度、保持关节当前位形（不采样新位置）。

    ⚠️ 替换 `reset_arm_joints` 用（mode="reset" 的 term 会互相覆盖 joint_pos）：
    同一事件里两个写位形函数并存 → 后写者胜出 → 「全随机 + 保真」组合会退化成全随机。
    用保真复位时把 reset_arm_joints 的随机化关掉（std=0/mode="home"）或二选一。

    对应真机「执行中切目标」（保持当前位形继续追），与课程跳变配合可让策略学到
    episode 中途位形变化下的连续控制，等价于把「任意初始位形」扩展进训练分布。

    enable 门控：Play/eval 须传 False（否则每次 reset 把「当前位形」写回，覆盖
    reset_arm_joints 的 home 复位 → eval 起始位形不可复现）。
    """
    if not enable:
        return
    robot = env.scene[asset_cfg.name]
    ids = _resolve_env_ids(env, env_ids, robot.device)
    q = robot.data.joint_pos[:, :][ids].clone()
    robot.write_joint_state_to_sim(
        position=q, velocity=torch.zeros_like(q), joint_ids=slice(None), env_ids=ids
    )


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