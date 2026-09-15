# SPDX-License-Identifier: Apache-2.0
"""G1D 机械臂 reaching 任务注册（gym.register）。

任务名：G1DArm-Reach（单臂末端到位，决策 1 首版唯一任务）。
entry_point 用 isaaclab 的 ManagerBasedRLEnv，经 env_cfg 承载任务。

外部 unitree train.py 的 --task choices 仅为 Unitree-* 白名单，故训练走自建入口
（g1d_rl.train.train，已打通）；本注册使 gym 可以发现该任务。
"""
import gymnasium as gym

gym.register(
    id="G1DArm-Reach",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.default_env_cfg:G1DArmReachCfg",
        "play_env_cfg_entry_point": f"{__name__}.default_env_cfg:G1DArmPlayEnvCfg",
        "rsl_rl_cfg_entry_point": "g1d_rl.tasks.manipulation.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
    },
)