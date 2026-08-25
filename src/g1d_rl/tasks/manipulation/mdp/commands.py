"""
目标位姿命令（决策 8/13/14 采样语义，忠实复刻参考项目 _sample_goal）。

每个 episode 开始时，在相对底座（左臂 Y 正区）的区间内随机采样目标位姿：
    位置      pos  = uniform(target_x/y/z)                     (3,)
    姿态      quat = Rx(roll)·Rz(theta)，四元数 w>0 归一化     (4,)
目标内部表示统一为 [pos(3), quat(4)]（7 维命令，obs/reward 按此切分）。

语义：目标「每次 reset 采样一次，episode 内固定」（基础 reaching，决策「随机目标」）。
故 resampling_time_range 取 = episode 时长 → CommandManager 只在 reset 时重采样。

✅ 状态（8-25）：CommandTerm 接口已随完整训练实战验证；debug_vis 目标红球已接
  （VisualizationMarkers 每帧同步到采样目标 world 位姿，修复 GUI 里目标钉死问题）。
"""
from __future__ import annotations

from dataclasses import MISSING

import torch

from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import SPHERE_MARKER_CFG
from isaaclab.utils import configclass
from isaaclab.utils.math import combine_frame_transforms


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
    """目标采样区间（相对 torso_link，决策 14；单位 m / rad）。"""

    x: tuple[float, float] = MISSING
    y: tuple[float, float] = MISSING
    z: tuple[float, float] = MISSING
    theta: tuple[float, float] = MISSING
    roll: tuple[float, float] = MISSING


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

    """
    Properties.
    """

    @property
    def command(self) -> torch.Tensor:
        """目标位姿命令 (num_envs, 7)。"""
        return self._command

    """
    Operations.
    """

    def _resample_command(self, env_ids) -> None:
        """CommandManager reset 回调 → 完整重采样目标位姿。"""
        r = self.cfg.ranges
        # 位置：uniform 采样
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

    def _update_command(self) -> None:
        """episode 内目标固定，无需中途重采样（保留钩子供课程跳变扩展）。"""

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
    debug_vis: bool = False  # 目标可视球（GUI/回放验收时开；headless 训练开销可忽略）
    goal_pose_visualizer_cfg: VisualizationMarkersCfg = SPHERE_MARKER_CFG.replace(
        prim_path="/Visuals/Command/goal_pose"
    )