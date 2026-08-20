"""
事件（Events）：重置、域随机化、命令采样。

参照 unitree_rl_lab 的 tasks/locomotion/mdp/events.py，
- reset（机械臂位形/速度随机化、目标采样）
- 域随机化（质量、摩擦、执行器增益 + 噪声等）
- 命令生成（目标位姿序列等）

待需求明确后填充。
"""
from isaaclab.envs.mdp import *  # noqa: F401, F403  # 复用现成事件函数
