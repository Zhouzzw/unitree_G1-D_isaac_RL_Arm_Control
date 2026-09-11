# SPDX-License-Identifier: Apache-2.0
"""
G1D 机械臂资产配置（URDF/USD + ArticulationCfg）。

参照 unitree_rl_lab 的 assets/robots/unitree.py：
```python
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.utils import configclass

@configclass
class G1DArmArticulationCfg(ArticulationCfg):
    ...

G1D_ARM_CFG = G1DArmArticulationCfg(
    meta_info=...,  # joint 名称、sdk 名称、阻尼等
    init_state=...,  # 初始位形
    actuator_control=...,  # 执行器（位置/力控）
    spawn=...,  # USD 或 URDF 路径
)
```

> G1D 单臂资产来源待明确：
> - Method 1: unitree 官方 USD（unitree_model, HuggingFace）
> - Method 2 (推荐, IsaacSim>=5.0): unitree_ros URDF
> 需配置 `UNITREE_MODEL_DIR` / `UNITREE_ROS_DIR` 后再填充本文件。
"""
