import gymnasium as gym

# 占位任务注册。任务类型/命名待 /grill-with-docs 明确后替换，例如：
#   id="G1DArm-Reach"      # 单臂 reaching
#   id="G1DArm-Grasp"      # 抓取
#   entry_point 指向 env_cfg 中的 RobotEnvCfg / RobotPlayEnvCfg
gym.register(
    id="G1DArm-Default",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.default_env_cfg:RobotEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.default_env_cfg:RobotPlayEnvCfg",
        "rsl_rl_cfg_entry_point": "g1d_rl.tasks.manipulation.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
    },
)
