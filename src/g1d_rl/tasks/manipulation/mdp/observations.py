"""
观测函数（Observations）。

参照 unitree_rl_lab 的 tasks/locomotion/mdp/observations.py，
用 isaaclab.envs.mdp 的现成函数即可满足大部分需求：
    from isaaclab.envs.mdp import joint_pos, joint_vel, last_action, ...  # noqa
任务特定的观测（如末端世界位姿、目标相对位姿、距离）在此补充实现。

待需求明确后填充。
"""
from isaaclab.envs.mdp import *  # noqa: F401, F403  # 复用现成观测函数
