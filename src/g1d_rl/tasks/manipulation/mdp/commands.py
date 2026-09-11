# SPDX-License-Identifier: Apache-2.0
"""
目标位姿命令（决策 8/13/14 采样语义，忠实复刻参考项目 _sample_goal）。

每个 episode 开始时，在相对底座的区间内随机采样目标位姿：
    位置      pos  = ranges.mode 分支：                          (3,)
                "box"    uniform(target_x/y/z)                    （旧盒语义，留档可回滚）
                "sphere" center + r·[cos(el)cos(az), cos(el)sin(az), sin(el)]
                         以肩为心球形厚壳 ∩ 角度扇带（可达空间重塑，ADR 0003）
    姿态      quat = Rx(roll)·Rz(theta)，四元数 w>0 归一化     (4,)
目标内部表示统一为 [pos(3), quat(4)]（7 维命令，obs/reward 按此切分）。

语义：目标 reset 时全域采样；episode 内是否固定由课程决定（ADR 0004）——
curriculum_enable=True 时按 follow_curriculum 表以全局步数推进阶段：
静态到位 → 相邻跳变跟随（幅度/频率渐进）→ 全范围转移；push 强度随阶段门控
（events.PushJointTorque 实时读 current_stage）。False 时 = 原静态任务（回放/评估）。

✅ 状态（8-25）：CommandTerm 接口已随完整训练实战验证；debug_vis 目标红球已接
  （VisualizationMarkers 每帧同步到采样目标 world 位姿，修复 GUI 里目标钉死问题）。
"""
from __future__ import annotations

from dataclasses import MISSING, dataclass

import torch

from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import SPHERE_MARKER_CFG
from isaaclab.utils import configclass
from isaaclab.utils.math import combine_frame_transforms, quat_mul


def quat_from_rx_rz(roll: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """目标姿态四元数 = Rx(roll)·Rz(theta)（世界轴组合，参考项目语义）。

    四元数乘法 q = qz(θ) ⊗ qx(φ)（Hamilton 右乘）：
        w = cos(θ/2)cos(φ/2)
        x = cos(θ/2)sin(φ/2)
        y = +sin(θ/2)sin(φ/2)   # 符号已按参考项目核正（曾写负 → 水平角偏 8°）
        z = sin(θ/2)cos(φ/2)
    theta: 指向角（绕宏观 Z）；roll: 开合角（绕宏观 X，夹爪开合方向）。
    返回四元数已翻转使 w>0（消除 q/-q 双覆盖）。输入 shape (...,)。
    """
    half_theta = theta * 0.5
    half_roll = roll * 0.5
    q = torch.stack(
        [
            torch.cos(half_theta) * torch.cos(half_roll),  # w
            torch.cos(half_theta) * torch.sin(half_roll),  # x
            torch.sin(half_theta) * torch.sin(half_roll),  # y
            torch.sin(half_theta) * torch.cos(half_roll),  # z
        ],
        dim=-1,
    )
    # 归一化 + 翻转使 w>0
    q = q / (torch.norm(q, dim=-1, keepdim=True) + 1e-9)
    w = q[..., 0:1]
    q = torch.where(w < 0, -q, q)
    return q


@configclass
class ReachGoalRanges:
    """目标采样区间（相对 torso_link，决策 14；单位 m / rad）。

    mode="box"    轴向 uniform（旧语义，默认参数即历史盒值，留档可回滚）。
    mode="sphere" 以肩关节为心球形厚壳 ∩ 角度扇带（可达空间重塑，ADR 0003）：
                      pos = center + r·[cos(el)cos(az), cos(el)sin(az), sin(el)]
                  el=仰角(+上) / az=方位角(+x→+y 左)，各自 uniform；
                  局部扇带内极点聚集可忽略，直接均匀采。
    """

    # -- 模式与球域参数（sphere；r 已按 IK 校准 docs/workspace_calibration.md 定稿 2026-08-26）
    mode: str = "box"
    center: tuple[float, float, float] = (0.0039563, 0.10022, 0.24778)
    # shoulder_pitch 关节在 torso 系位置（g1_left_arm.xml body pos）
    r: tuple[float, float] = (0.11, 0.37)  # 定稿：r_max P5 / r_min P95（校准报告 §5）
    elevation: tuple[float, float] = (-1.0472, 1.0472)  # ≈ (-60°, +60°)
    azimuth: tuple[float, float] = (-0.52, 1.75)  # ≈ (-30°, +100°)，左前半球

    # -- 盒参数（box；默认=2026-08-26 弃用前的历史值：远角距肩 0.586m > 臂展 0.41m）
    x: tuple[float, float] = (0.10, 0.43)
    y: tuple[float, float] = (0.05, 0.45)  # 左臂 Y 正区
    z: tuple[float, float] = (0.05, 0.35)

    theta: tuple[float, float] = MISSING
    roll: tuple[float, float] = MISSING


@dataclass
class FollowStage:
    """跳变课程单阶段（步数驱动，移植参考项目 L2Stage；单位 m / rad / Hz，ADR 0004）。

    step:                  进入本阶段的全局控制步数（每 env 步数；超过末阶段阈值则停在末阶段）
    jump_delta_m:          目标位置跳变幅度（球参数域内扰动，天然不越界）
    jump_freq_hz:          跳变频率（0=本阶段不跳变，静态任务）
    jump_delta_quat_angle: 单次姿态跳变旋转角上限（随机轴）
    full_range:            True=全范围重采样（跨区域长距离转移，课程末阶段）
    push_scale:            push 力矩相对关节 effort_limit 倍率（0=本阶段不推）
    """

    step: int
    jump_delta_m: float = 0.02
    jump_freq_hz: float = 0.5
    jump_delta_quat_angle: float = 0.3
    full_range: bool = False
    push_scale: float = 0.0


def default_follow_curriculum() -> list[FollowStage]:
    """默认课程表：50k iter × 24 步/env = 1.2M 预算铺排，阶段比例对齐参考项目 60M 表。

    映射到迭代（÷24）：8333 / 20833 / 33333 / 41666。
    设计原则（参考项目血泪教训）：小幅跟随先保住静态精调能力，push 只在跟得上后加；
    全范围重采样放最后（会把已学的精确到位冲刷掉，故前期一律相邻小扰动）。
    """
    return [
        FollowStage(step=0),  # 静态到位（=原任务）
        FollowStage(step=200_000, jump_delta_m=0.02, jump_freq_hz=0.5, jump_delta_quat_angle=0.3),
        FollowStage(step=500_000, jump_delta_m=0.05, jump_freq_hz=0.67, jump_delta_quat_angle=0.4),
        FollowStage(
            step=800_000,
            jump_delta_m=0.15,
            jump_freq_hz=0.83,
            jump_delta_quat_angle=0.5,
            push_scale=0.15,
        ),
        # 全范围长距离转移 + 正常强度 push；2s 周期给足转移时间
        FollowStage(step=1_000_000, full_range=True, jump_freq_hz=0.5, jump_delta_quat_angle=0.5, push_scale=0.30),
    ]


class TargetPoseCommand(CommandTerm):
    """目标位姿命令：reset 时 uniform 采样 [pos(3), quat(4)]，episode 内固定。"""

    cfg: "TargetPoseCommandCfg"
    """The configuration of the command term."""

    def __init__(self, cfg: "TargetPoseCommandCfg", env: object):
        CommandTerm.__init__(self, cfg, env)
        # 命令缓冲 (num_envs, 7)：[pos(3), quat(4)]；重采样计时由基类 time_left 维护
        self._command = torch.zeros((env.num_envs, 7), device=self.device, dtype=torch.float32)
        # 机器人引用：debug_vis 每帧把目标变换到世界系需要 root 位姿
        self.robot = env.scene[cfg.asset_name]
        # -- 跳变课程状态（ADR 0004；curriculum_enable=False 时全部旁路）--
        self._global_steps = 0
        self._stage_idx = -1  # -1=未进入 → 首次 update 打印 stage0 并初始化倒计时
        self._jump_countdown = torch.zeros(env.num_envs, device=self.device)

    """
    Properties.
    """

    @property
    def command(self) -> torch.Tensor:
        """目标位姿命令 (num_envs, 7)。"""
        return self._command

    @property
    def current_stage(self) -> FollowStage:
        """当前课程阶段（push 事件查询用；未启动时恒 stage0 = 静态无 push）。"""
        return self.cfg.follow_curriculum[max(self._stage_idx, 0)]

    """
    Operations.
    """

    def _stage_for_steps(self, steps: int) -> int:
        """按全局步数查课程阶段索引（移植参考 stage_for_steps）。"""
        idx = 0
        for i, st in enumerate(self.cfg.follow_curriculum):
            if steps >= st.step:
                idx = i
        return idx

    def _sample_goal_uniform(self, env_ids) -> None:
        """全域 uniform 采样目标位姿（episode reset 与课程 full_range 阶段共用）。"""
        r = self.cfg.ranges
        # 位置：按 mode 分支采样（box=轴向 uniform / sphere=肩心球壳）
        if r.mode == "sphere":
            rad = self._rand_uniform(env_ids, r.r)
            az = self._rand_uniform(env_ids, r.azimuth)
            el = self._rand_uniform(env_ids, r.elevation)
            center = torch.tensor(r.center, device=self.device, dtype=torch.float32)
            pos = center + torch.stack(
                [
                    rad * torch.cos(el) * torch.cos(az),
                    rad * torch.cos(el) * torch.sin(az),
                    rad * torch.sin(el),
                ],
                dim=-1,
            )  # (n, 3)，torso 系
        else:
            pos = torch.stack(
                [
                    self._rand_uniform(env_ids, r.x),
                    self._rand_uniform(env_ids, r.y),
                    self._rand_uniform(env_ids, r.z),
                ],
                dim=-1,
            )  # (n, 3)
        # 姿态：Rx(roll)·Rz(theta)，w>0 归一化
        theta = self._rand_uniform(env_ids, r.theta)
        roll = self._rand_uniform(env_ids, r.roll)
        quat = quat_from_rx_rz(roll, theta)  # (n, 4)
        # 目标命令 = [pos(3), quat(4)]，位置按 obs 段后续在观测除 pos_obs_scale
        self._command[env_ids] = torch.cat([pos, quat], dim=-1)

    def _resample_command(self, env_ids) -> None:
        """CommandManager reset 回调 → 完整重采样目标位姿。"""
        self._sample_goal_uniform(env_ids)

    def _reload_jump_countdown(self, st: FollowStage) -> None:
        """按阶段频率重排跳变倒计时（首周期 U[0.5,1.5]×周期，去多 env 同步）。"""
        if st.jump_freq_hz <= 0.0:
            return
        period = round(1.0 / (st.jump_freq_hz * self._env.step_dt))
        self._jump_countdown[:] = float(period) * (0.5 + torch.rand_like(self._jump_countdown))

    def _jitter_goal(self, env_ids: torch.Tensor, st: FollowStage) -> None:
        """当前阶段的相邻跳变（移植参考 _jitter_goal；球参数域内扰动天然不越界）。"""
        r = self.cfg.ranges
        if st.full_range:
            # 全范围重采样（课程末阶段，旧 L4 语义）：位置全域 + 姿态全域
            self._sample_goal_uniform(env_ids)
            return
        # 球参数反解：pos-center → (r, el, az)；笛卡尔幅度换算为参数域扰动
        center = torch.tensor(r.center, device=self.device, dtype=torch.float32)
        p = self._command[env_ids, :3] - center
        rad = torch.norm(p, dim=-1)
        el = torch.asin(torch.clamp(p[:, 2] / rad, -1.0, 1.0))
        az = torch.atan2(p[:, 1], p[:, 0])
        u = torch.rand(3, env_ids.shape[0], device=self.device) * 2.0 - 1.0  # U(-1,1)^3
        mid_r = 0.5 * (r.r[0] + r.r[1])
        # Δel/Δaz 由 δ/r_mid 换算（cos(el)≥cos60°=0.5，并入常数近似足够）
        rad = (rad + u[0] * st.jump_delta_m).clamp(*r.r)
        el = (el + u[1] * st.jump_delta_m / mid_r).clamp(*r.elevation)
        az = (az + u[2] * st.jump_delta_m / mid_r).clamp(*r.azimuth)
        pos = center + torch.stack(
            [
                rad * torch.cos(el) * torch.cos(az),
                rad * torch.cos(el) * torch.sin(az),
                rad * torch.sin(el),
            ],
            dim=-1,
        )
        quat = self._jitter_quat(self._command[env_ids, 3:], st.jump_delta_quat_angle)
        self._command[env_ids, :3] = pos
        self._command[env_ids, 3:] = quat

    def _jitter_quat(self, quat: torch.Tensor, max_ang: float) -> torch.Tensor:
        """绕随机轴小旋转（移植参考 _jitter_quat：q_new = δq⊗q_old，w>0 归一，无万向锁）。"""
        n = quat.shape[0]
        ang = torch.rand(n, device=self.device) * max_ang
        axis = torch.randn(n, 3, device=self.device)
        axis = axis / (torch.norm(axis, dim=-1, keepdim=True) + 1e-12)  # 球面均匀随机轴
        half = 0.5 * ang
        q_delta = torch.stack(
            [
                torch.cos(half),
                torch.sin(half) * axis[:, 0],
                torch.sin(half) * axis[:, 1],
                torch.sin(half) * axis[:, 2],
            ],
            dim=-1,
        )
        q_new = quat_mul(q_delta, quat)
        q_new = q_new / (torch.norm(q_new, dim=-1, keepdim=True) + 1e-9)
        return torch.where(q_new[:, 0:1] < 0, -q_new, q_new)

    def _update_command(self) -> None:
        """每控制步钩子：课程推进 + 目标跳变（curriculum_enable=False 时目标 episode 内固定）。"""
        if not self.cfg.curriculum_enable:
            return
        self._global_steps += 1
        idx = self._stage_for_steps(self._global_steps)
        if idx != self._stage_idx:
            self._stage_idx = idx
            st = self.cfg.follow_curriculum[idx]
            print(
                f"[TargetPoseCommand] 课程阶段 {idx} @ global_step={self._global_steps}: "
                f"delta={st.jump_delta_m:.3f}m freq={st.jump_freq_hz:.2f}Hz "
                f"quat_jump={st.jump_delta_quat_angle:.2f}rad "
                f"full_range={st.full_range} push={st.push_scale}",
                flush=True,
            )
            self._reload_jump_countdown(st)
            return  # 切换当步不跳，下个周期开始
        st = self.cfg.follow_curriculum[idx]
        if st.jump_freq_hz <= 0.0:
            return  # 静态阶段（stage0）
        self._jump_countdown -= 1.0
        due = (self._jump_countdown <= 0.0).nonzero(as_tuple=True)[0]
        if due.numel() > 0:
            self._jitter_goal(due, st)
            period = round(1.0 / (st.jump_freq_hz * self._env.step_dt))
            self._jump_countdown[due] = float(period)

    def _update_metrics(self) -> None:
        """无额外命令指标（基类 metrics 为空即可）。"""

    def _set_debug_vis_impl(self, debug_vis: bool) -> None:
        """创建/隐藏目标可视化球（框架 CommandTerm debug_vis 钩子）。"""
        if debug_vis:
            if not hasattr(self, "goal_pose_visualizer"):
                self.goal_pose_visualizer = VisualizationMarkers(self.cfg.goal_pose_visualizer_cfg)
            self.goal_pose_visualizer.set_visibility(True)
        else:
            if hasattr(self, "goal_pose_visualizer"):
                self.goal_pose_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event) -> None:
        """每帧把目标红球摆到当前采样目标的 world 位姿（root 系 → 世界系）。"""
        if not self.robot.is_initialized:
            return
        # 命令 = root 相对 pos + world 系 quat（obs/reward 同语义）；root_quat≈identity（fix-base 正立）
        pos_w, quat_w = combine_frame_transforms(
            self.robot.data.root_pos_w,
            self.robot.data.root_quat_w,
            self._command[:, :3],
            self._command[:, 3:],
        )
        self.goal_pose_visualizer.visualize(pos_w, quat_w)

    def _rand_uniform(self, env_ids, interval: tuple[float, float]) -> torch.Tensor:
        """在 [lo, hi] 内按 env_ids 采样。"""
        lo, hi = interval
        return torch.rand(env_ids.shape[0], device=self.device) * (hi - lo) + lo


@configclass
class TargetPoseCommandCfg(CommandTermCfg):
    """目标位姿命令配置。"""

    class_type: type = TargetPoseCommand
    asset_name: str = "robot"
    ranges: ReachGoalRanges = MISSING
    resampling_time_range: tuple[float, float] = MISSING
    num_commands: int = 7  # [pos(3), quat(4)]
    # -- 跳变课程（ADR 0004）：训练开（步数驱动渐进），回放/评估关（目标 episode 内固定）--
    curriculum_enable: bool = True
    follow_curriculum: list[FollowStage] = MISSING
    debug_vis: bool = False  # 目标可视球（GUI/回放验收时开；headless 训练开销可忽略）
    goal_pose_visualizer_cfg: VisualizationMarkersCfg = SPHERE_MARKER_CFG.replace(
        prim_path="/Visuals/Command/goal_pose"
    )