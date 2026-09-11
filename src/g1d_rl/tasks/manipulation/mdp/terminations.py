# SPDX-License-Identifier: Apache-2.0
"""
终止条件（决策 13：固定 episode 时长，无提前终止，对齐参考 terminated=False）。
仅 time_out 一项。
"""
from __future__ import annotations

import torch

from isaaclab.envs.mdp.terminations import time_out
from isaaclab.managers import SceneEntityCfg

__all__ = ["time_out"]


def out_of_reach(env, asset_cfg: SceneEntityCfg, tol: float = 0.05):
    """（预留）末端长时间远离目标提前终止——首版不用，与参考一致无提前终止。"""
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)