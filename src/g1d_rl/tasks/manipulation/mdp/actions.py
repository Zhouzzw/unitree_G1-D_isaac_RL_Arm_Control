"""
动作空间：Δq 关节位置增量（决策 9，忠实复刻参考项目）。

参考单元 ~/G1D_Arm_RL_ws/src/envs/g1_reach_env.py step()：
    dq = dq_max * action            # action ∈ [-1, 1]^7
    q_target = clip(q_target + dq, q_low, q_high)   # PD 位置控制器追踪

Isaac Lab 标准 JointPositionActionCfg 输出「绝对位置」或「相对 default 偏移」，
语义 ≠ Δq 增量（恒定 0 会漂回 default，而非保持原位）。故自建 ActionTerm，
每步基于「当前关节角 current_q」加增量（target = clip(current_q + dq_max·a)）：
比 mujoco 版累积 q_target 更贴合真机控制端「读当前角 + 加增量喂 PD」，稳定且无跨步状态。

✅ 2026-08-21 编译验证修正：对齐 IsaacLab 0.54 ActionTerm 接口
  （补 action_dim/raw_actions/processed_actions property 与 apply_actions；
  自建时误用旧版 num_actions/实例属性 processed_actions，0.54 为抽象 property）。
"""
from __future__ import annotations

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass


class JointDeltaPositionAction(ActionTerm):
    """Δq 增量位置动作：target = current_q + scale·action（clamp 到限位）。"""

    cfg: "JointDeltaPositionActionCfg"
    """The configuration of the action term."""

    _asset: Articulation
    """The articulation asset on which the action term is applied."""

    _joint_ids: list[int]
    """The joint ids over which the action term is applied."""

    _num_joints: int
    """Number of actuated joints."""

    def __init__(self, cfg: "JointDeltaPositionActionCfg", env: object):
        ActionTerm.__init__(self, cfg, env)
        # 解析受控关节（cfg.joint_names → ids），基类 __init__ 已注册 self._asset
        self._joint_ids, self._joint_names = self._asset.find_joints(cfg.joint_names)
        self._num_joints = len(self._joint_ids)
        # 原始动作 / 处理后动作（喂给 PD），shape (num_envs, num_actions)
        self._raw_actions = torch.zeros(self.num_envs, self.action_dim, device=self.device)
        self._processed_actions = torch.zeros_like(self._raw_actions)

    """
    Properties.
    """

    @property
    def action_dim(self) -> int:
        """动作维度 = 受控关节数。"""
        return self._num_joints

    @property
    def raw_actions(self) -> torch.Tensor:
        """原始动作（规范 [-1,1]）。"""
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        """处理后动作 = Δq 目标位置（本 term 语义：下一步 PD 位置目标）。"""
        return self._processed_actions

    """
    Operations.
    """

    def process_actions(self, actions: torch.Tensor):
        """Δq 增量：target = clip(current_joint_pos + scale·action, 限位)。"""
        self._raw_actions[:] = actions
        current = self._asset.data.joint_pos[:, self._joint_ids]
        limits = self._asset.data.joint_pos_limits[:, self._joint_ids]  # (n, njoints, 2)
        self._processed_actions[:] = (current + self.cfg.scale * actions).clamp_(
            limits[..., 0], limits[..., 1]
        )

    def apply_actions(self):
        """每 sim step 把位置目标写入 PD。"""
        self._asset.set_joint_position_target(self._processed_actions, joint_ids=self._joint_ids)

    def reset(self, env_ids):
        """重置时目标对齐当前关节位形（无残留增量）。"""
        self._raw_actions[env_ids] = 0.0
        current = self._asset.data.joint_pos[:, self._joint_ids]
        self._processed_actions[env_ids] = current[env_ids]


@configclass
class JointDeltaPositionActionCfg(ActionTermCfg):
    """Δq 增量动作配置。scale = dq_max（单步增量上限 rad，决策 9）。"""

    asset_name: str = "robot"
    joint_names: list[str] = None
    scale: float = 1.0  # = dq_max
    class_type: type = JointDeltaPositionAction