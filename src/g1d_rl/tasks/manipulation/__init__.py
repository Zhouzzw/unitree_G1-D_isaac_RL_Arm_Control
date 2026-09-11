# SPDX-License-Identifier: Apache-2.0
"""
操控（manipulation）任务域：G1D 机械臂单臂任务。

参考 unitree_rl_lab 的 tasks/locomotion 组织：
- robots/   各机器人任务环境配置（*_env_cfg.py，含 gym.register）
- mdp/      观测/奖励/终止/事件等 manager 函数
- agents/   rsl_rl PPO 超参
- imitations/ 模仿参考（可选）
"""

from . import robots  # noqa: F401
from .agents import *  # noqa: F401, F403
from .mdp import *  # noqa: F401, F403
