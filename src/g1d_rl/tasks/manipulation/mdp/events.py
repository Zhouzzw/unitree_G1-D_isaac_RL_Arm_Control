"""
事件（随机化）：关节初始化 + 目标采样（命令在 CommandManager reset 自动触发）+ push 预留。
首版基础 reaching：仅关节位形初始化（决策 1 全量复刻，DR/push 默认关，开关预留）。
"""
from __future__ import annotations

import torch

from isaaclab.envs.mdp.events import apply_external_force_torque
from isaaclab.managers import SceneEntityCfg

__all__ = ["apply_external_force_torque", "reset_arm_joints"]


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