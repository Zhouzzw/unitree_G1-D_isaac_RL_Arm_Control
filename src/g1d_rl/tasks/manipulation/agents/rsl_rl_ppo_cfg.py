"""
rsl_rl PPO 超参配置（对齐官方 isaaclab_tasks manager_based 的 rsl_rl_ppo_cfg.py 新格式）。

rsl-rl>=5 契约：`RslRlOnPolicyRunnerCfg` 的 `policy`（RslRlPpoActorCriticCfg）已 deprecated，
须用 `actor`+`critic`（RslRlMLPModelCfg 分离）+ 必填 `obs_groups`。否则 OnPolicyRunner 构造报
`KeyError: 'class_name'`（cfg["actor"] 不存在）。参照 anymal_d 官方 cfg。
"""
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class BasePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """默认 PPO 超参（占位，待任务定后调整）。"""

    num_steps_per_env = 24
    max_iterations = 50000
    save_interval = 100
    experiment_name = "G1DArm-Reach"  # 日志目录 logs/rsl_rl/<experiment_name>，与任务名一致
    empirical_normalization = False
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}

    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
    )

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
