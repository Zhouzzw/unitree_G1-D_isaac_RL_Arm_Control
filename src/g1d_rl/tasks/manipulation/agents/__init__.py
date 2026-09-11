# SPDX-License-Identifier: Apache-2.0
"""
rsl_rl PPO 超参配置（对齐 unitree_rl_lab 的 agents/rsl_rl_ppo_cfg.py）。

待需求明确后填充具体超参，参照：
```python
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)

@configclass
class PpoRunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = ...
    max_iterations = ...
    policy = RslRlPpoActorCriticCfg(
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(...)
```
"""
