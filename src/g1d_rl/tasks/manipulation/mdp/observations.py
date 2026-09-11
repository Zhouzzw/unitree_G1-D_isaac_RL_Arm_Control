# SPDX-License-Identifier: Apache-2.0
"""
观测（决策 12 四元数化，28 维，顺序对齐参考项目 _get_obs）：
    q_norm(7) + dq(7) + ee_pos(3) + ee_quat(4) + goal_pos(3) + goal_quat(4)
位置量（ee_pos、goal_pos）统一 / pos_obs_scale 归一化到 ~±1.6 同量纲（平台根因修复）。
姿态量四元数统一 w>0 归一化（消除 q/-q 双覆盖）。
"""
from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg

# 末端 / 底座 link 名（单臂 reaching：torso 锚定世界，末端取 wrist_yaw）
_TERM_SUFFIX_TO_CMD = None  # placeholder, 无多 term 聚合


def _frame_indices(env, asset_cfg: SceneEntityCfg, frame: str) -> torch.Tensor:
    """取 link 在 body_w 张量中的索引。"""
    robot = env.scene[asset_cfg.name]
    indices, _ = robot.find_bodies(frame)
    return indices[0]


def quat_normalize_pos_w(q: torch.Tensor) -> torch.Tensor:
    """四元数归一化 + 翻转使 w>0（同一姿态唯一表示）。q 输入 (...,4)。"""
    q = q / (torch.norm(q, dim=-1, keepdim=True) + 1e-9)
    return torch.where(q[..., 0:1] < 0, -q, q)


def quat_shortest_angle(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """四元数最短旋转角（0~π rad）：2·arccos(|dot|)。q (...,4)。"""
    dot = (q1 * q2).sum(dim=-1).abs().clamp(0.0, 1.0)
    return 2.0 * torch.acos(dot)


# --------------------------------------------------------------------------
# 观测项（每项返回 (num_envs, d)）
# --------------------------------------------------------------------------


def joint_pos_norm(env, asset_cfg: SceneEntityCfg):
    """q 归一化 [0,1]（对齐参考 q_norm）。"""
    robot = env.scene[asset_cfg.name]
    q = robot.data.joint_pos[:, asset_cfg.joint_ids]
    limits = robot.data.joint_pos_limits[:, asset_cfg.joint_ids]
    span = (limits[:, :, 1] - limits[:, :, 0]).clamp_min(1e-6)
    return (q - limits[:, :, 0]) / span


def joint_vel(env, asset_cfg: SceneEntityCfg):
    """关节速度 rad/s（依赖 AssetInverseKinematics? 直接 dq）。"""
    robot = env.scene[asset_cfg.name]
    return robot.data.joint_vel[:, asset_cfg.joint_ids]


def ee_pos_torso(env, asset_cfg: SceneEntityCfg, frame="left_wrist_yaw_link", scale=0.5):
    """末端位置（root 系）/scale。

    root = fix_base 的底座锚定点（≈ 参考项目 torso_link 世界位置），恒定。
    """
    robot = env.scene[asset_cfg.name]
    ee_idx = robot.body_names.index(frame)
    ee_w = robot.data.body_pos_w[:, ee_idx]
    root_w = robot.data.root_pos_w  # (num_envs, 3) fix_base 锚定点
    return (ee_w - root_w) / scale


def ee_quat(env, asset_cfg: SceneEntityCfg, frame="left_wrist_yaw_link"):
    """末端姿态四元数（w>0 归一化）。"""
    robot = env.scene[asset_cfg.name]
    ee_idx = robot.body_names.index(frame)
    return quat_normalize_pos_w(robot.data.body_quat_w[:, ee_idx])


def goal_command(env, command_name="target_pose"):
    """目标位姿命令 [pos(3), quat(4)] → 拆成 pos/scale 与 quat。"""
    command = env.command_manager.get_term(command_name).command  # (num_envs, 7)
    return command


def goal_pos(env, command_name="target_pose", scale=0.5):
    """目标位置（torso 系）/scale。"""
    return goal_command(env, command_name)[:, 0:3] / scale


def goal_quat(env, command_name="target_pose"):
    """目标姿态四元数（命令生成时已 w>0 归一化）。"""
    return goal_command(env, command_name)[:, 3:7]