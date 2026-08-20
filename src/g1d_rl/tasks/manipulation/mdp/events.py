"""
事件（随机化）：关节初始化 + 目标采样（命令在 CommandManager reset 自动触发）+ push 预留。
首版基础 reaching：仅关节位形初始化（决策 1 全量复刻，DR/push 默认关，开关预留）。
"""
from __future__ import annotations

import torch

from isaaclab.envs.mdp.events import apply_external_force_torque
from isaaclab.managers import SceneEntityCfg

__all__ = ["apply_external_force_torque", "reset_arm_joints"]


def reset_arm_joints(env, asset_cfg: SceneEntityCfg, std: float = 0.02, randomize: bool = True):
    """重置关节：零位 + 高斯扰动 N(0, std)（对齐参考 _reset_state init_q_std=0.02）。

    完全对称零位 → 失败；加小幅扰动打破对称（决策 15 初始化语义）。
    """
    robot = env.scene[asset_cfg.name]
    indices = robot.joint_pos_ids if asset_cfg.joint_ids is None else asset_cfg.joint_ids
    # 关闭 playwright，用底层直接置位形
    default_pos = robot.data.default_joint_pos[:, indices]
    if randomize and std > 0.0:
        default_pos = default_pos + torch.randn_like(default_pos) * std
    indices = torch.as_tensor(indices, device=robot.device)
    zero_vel = torch.zeros_like(default_pos)
    robot.write_joint_state_to_sim(default_pos, joint_vel=zero_vel, joint_ids=indices)