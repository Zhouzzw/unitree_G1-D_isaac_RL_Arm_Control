# SPDX-License-Identifier: Apache-2.0
"""
终止条件（决策 13：固定 episode 时长，无提前终止，对齐参考 terminated=False）。
仅 time_out 一项。
"""
from __future__ import annotations

from isaaclab.envs.mdp.terminations import time_out

__all__ = ["time_out"]