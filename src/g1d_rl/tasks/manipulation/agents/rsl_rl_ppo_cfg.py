# SPDX-License-Identifier: Apache-2.0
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
    """G1DArm-Reach PPO 超参（与 50k 训练实际使用一致）。"""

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
        value_loss_coef        = 1.0,        # 评委网络的损失权重
        use_clipped_value_loss = True,       # 使用截断的值损失（PPO算法稳定训练的核心技巧之一）
        clip_param             = 0.2,        # 限制每次更新策略的幅度
        entropy_coef           = 0.01,       # 熵系数，鼓励机器人探索新动作
        num_learning_epochs    = 5,          # 把收集到的数据重复学习5遍
        num_mini_batches       = 4,          # 把一批数据切成4个小块分别学习
        learning_rate          = 1.0e-3,     # 学习率（步长）
        schedule               = "adaptive", # 自适应调整学习率
        gamma                  = 0.99,       # 折扣因子，越接近1越看重长远利益
        lam                    = 0.95,       # GAE参数，平衡偏差和方差
        desired_kl             = 0.01,       # 期望的KL散度，用于自适应学习率调整
        max_grad_norm          = 1.0,        # 梯度裁剪，防止梯度爆炸
    )
