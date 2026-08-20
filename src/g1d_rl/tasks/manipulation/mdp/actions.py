"""
动作空间：Δq 关节位置增量（决策 9，忠实复刻参考项目）。

参考单元 ~/G1D_Arm_RL_ws/src/envs/g1_reach_env.py step()：
    dq = dq_max * action            # action ∈ [-1, 1]^7
    q_target = clip(q_target + dq, q_low, q_high)   # PD 位置控制器追踪

Isaac Lab 标准 JointPositionActionCfg 输出「绝对位置」或「相对 default 偏移」，
语义 ≠ Δq 增量（恒定 0 会漂回 default，而非保持原位）。故自建 ActionTerm，
每步基于「当前关节角 current_q」加增量（target = clip(current_q + dq_max·a)）：
比 mujoco 版累积 q_target 更贴合真机控制端「读当前角 + 加增量喂 PD」，稳定且无跨步状态。

⚠️ 零资源阶段未编译验证：需在 Isaac Lab 环境编译核对 ActionTerm 接口
  （processed_actions / reset / num_actions 字段名）。
"""
from __future__ import annotations

import torch

from isaaclab.envs import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass


class JointDeltaPositionAction(ActionTerm):
    """Δq 增量位置动作：target = current_q + scale·action（clamp 到限位）。"""

    _asset: object  # Articulation
    _joint_ids: torch.Tensor
    _num_joints: int

    def __init__(self, cfg: "JointDeltaPositionActionCfg", env: object):
        ActionTerm.__init__(self, cfg, env)
        self._asset = env.scene[cfg.asset_name]
        if cfg.joint_names:
            self._joint_ids, _ = self._asset.find_joints(cfg.joint_names)
        else:
            self._joint_ids = self._asset.joint_ids
        self._num_joints = len(self._joint_ids)
        # 原始动作 / 处理后动作（喂给 manager/PD），shape (num_envs, num_actions)
        self._raw_actions = torch.zeros((env.num_envs, self._num_joints), device=env.device)
        self.processed_actions = torch.zeros_like(self._raw_actions)

    @property
    def num_actions(self) -> int:
        """动作维度 = 受控关节数。"""
        return self._num_joints

    def process_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Δq 增量：target = clip(current_joint_pos + scale·action, 限位)。"""
        self._raw_actions = actions
        current = self._asset.data.joint_pos[:, self._joint_ids]
        limits = self._asset.data.joint_pos_limits[:, self._joint_ids]
        self.processed_actions[:] = (current + self.cfg.scale * actions).clamp_(
            limits[:, 0], limits[:, 1]
        )
        return self.processed_actions

    def reset(self, env_ids: torch.Tensor) -> None:
        """重置时目标对齐当前关节位形（无残留增量）。"""
        self._raw_actions[env_ids] = 0.0
        current = self._asset.data.joint_pos[env_ids][:, self._joint_ids]
        self.processed_actions[env_ids] = current


@configclass
class JointDeltaPositionActionCfg(ActionTermCfg):
    """Δq 增量动作配置。scale = dq_max（单步增量上限 rad，决策 9）。"""

    asset_name: str = "robot"
    joint_names: list[str] = None
    scale: float = 1.0  # = dq_max
    class_type: type = JointDeltaPositionAction