# SPDX-License-Identifier: Apache-2.0
"""
奖励（决策 13，8 项，权重对齐参考项目 config.py）：
    位置误差² (w=-1.0) / 姿态误差² (w=-0.3) / 动作惩罚 mean(act²) (w=-0.01)
    / 动作变化率 mean(Δact²) (w=-0.6) / 路径惩罚 Σ|Δq|·(1-success) (w=-0.01)
    / 关节超限 -5 (w=-5.0) / 接近奖励 (5.0-tol)·(tol-pos) (w=+5.0) / 到位奖励 +2 (w=+2.0)
每个函数返回 (num_envs,) 标量，权重由 RewTermCfg.weight 承载，env 求和。
"""
from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg

from .observations import quat_shortest_angle, quat_normalize_pos_w


def _ee_pos_goal(env, asset_cfg: SceneEntityCfg, frame: str, command_name: str):
    """末端位置（root 系）与目标位置。返回 (ee_pos, goal_pos)。"""
    robot = env.scene[asset_cfg.name]
    ee_idx = robot.body_names.index(frame)
    ee_pos = robot.data.body_pos_w[:, ee_idx] - robot.data.root_pos_w
    goal_pos = env.command_manager.get_term(command_name).command[:, 0:3]
    return ee_pos, goal_pos


def _ee_quat_goal(env, asset_cfg: SceneEntityCfg, frame: str, command_name: str):
    """末端四元数（w>0）与目标四元数。返回 (ee_quat, goal_quat)。"""
    robot = env.scene[asset_cfg.name]
    ee_idx = robot.body_names.index(frame)
    ee_quat = quat_normalize_pos_w(robot.data.body_quat_w[:, ee_idx])
    goal_quat = env.command_manager.get_term(command_name).command[:, 3:7]
    return ee_quat, goal_quat


def ee_pos_err(env, asset_cfg: SceneEntityCfg, frame="left_wrist_yaw_link", command_name="target_pose"):
    """末端位置误差 ‖e_pos‖ (m)。"""
    ee, goal = _ee_pos_goal(env, asset_cfg, frame, command_name)
    return torch.norm(ee - goal, dim=-1)


def ee_orient_err(env, asset_cfg: SceneEntityCfg, frame="left_wrist_yaw_link", command_name="target_pose"):
    """姿态误差 = 四元数最短旋转角 (rad)。"""
    ee_q, goal_q = _ee_quat_goal(env, asset_cfg, frame, command_name)
    return quat_shortest_angle(ee_q, goal_q)


def success(env, asset_cfg: SceneEntityCfg, frame, command_name, pos_tol, orient_tol):
    """到位判定：pos_err < pos_tol 且 orient_err < orient_tol（决策 13）。"""
    pos_err = ee_pos_err(env, asset_cfg, frame, command_name)
    orient_err = ee_orient_err(env, asset_cfg, frame, command_name)
    return (pos_err < pos_tol) & (orient_err < orient_tol)


# --- 8 项奖励（函数返回原始量，权重在 RewTermCfg） ---


def reach_pos_l2(env, asset_cfg: SceneEntityCfg, frame="left_wrist_yaw_link", command_name="target_pose"):
    """位置误差平方（主项）。"""
    return ee_pos_err(env, asset_cfg, frame, command_name) ** 2


def reach_orient_l2(env, asset_cfg: SceneEntityCfg, frame="left_wrist_yaw_link", command_name="target_pose"):
    """姿态误差平方（次项）。"""
    return ee_orient_err(env, asset_cfg, frame, command_name) ** 2


def action_l2(env):
    """动作惩罚：mean(act²)，act≈actions(∈[-1,1])≈Δq/dq_max（参考语义）。"""
    act = env.action_manager.action
    return torch.mean(act * act, dim=-1)


def action_rate_l2(env):
    """动作变化率惩罚：mean((Δaction)²)，抖动治理（Kd 类比）。"""
    act = env.action_manager.action
    prev = env.action_manager.prev_action
    return torch.mean((act - prev) * (act - prev), dim=-1)


def path_penalty(env, asset_cfg: SceneEntityCfg, frame, command_name, pos_tol, orient_tol, dq_max):
    """路径惩罚：Σ|Δq|·(1-success)，到位豁免（防抽搐教训，只罚途中绕路）。"""
    suc = success(env, asset_cfg, frame, command_name, pos_tol, orient_tol).float()
    action = env.action_manager.action
    path = dq_max * torch.abs(action).sum(dim=-1)  # Σ|Δq| = dq_max·Σ|action|
    return path * (1.0 - suc)


def joint_out_of_bound(env, asset_cfg: SceneEntityCfg):
    """关节超限（bool，weight -5 可标量化）。any 归约到每 env 一标量。"""
    robot = env.scene[asset_cfg.name]
    q = robot.data.joint_pos[:, asset_cfg.joint_ids]
    limits = robot.data.joint_pos_limits[:, asset_cfg.joint_ids]
    lo = limits[:, :, 0] - 1e-3
    hi = limits[:, :, 1] + 1e-3
    return ((q < lo) | (q > hi)).any(dim=-1)


def near_bonus(env, asset_cfg: SceneEntityCfg, frame, command_name, near_tol):
    """接近奖励：(near_tol - pos_err) 线性，破「3cm 平台」（平方误差近场梯度弱）。"""
    pos_err = ee_pos_err(env, asset_cfg, frame, command_name)
    return (near_tol - pos_err).clamp(min=0.0)


def success_bonus(env, asset_cfg: SceneEntityCfg, frame, command_name, pos_tol, orient_tol):
    """到位 bonus（bool，weight +2；四元数稀疏任务强化到位信号）。"""
    return success(env, asset_cfg, frame, command_name, pos_tol, orient_tol)