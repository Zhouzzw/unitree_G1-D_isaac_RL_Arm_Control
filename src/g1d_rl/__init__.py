# SPDX-License-Identifier: Apache-2.0
"""G1D 机械臂 Isaac Lab 环境包。

参照 unitree_rl_lab（https://github.com/unitreerobotics/unitree_rl_lab）的组织方式：
- assets/       机器人 URDF/USD 资产配置
- tasks/        Gym 环境注册（import_packages 自动发现）
- utils/        导出/解析等工具

可编辑安装（打包定义在 src/setup.py）：
    cd <repo> && pip install -e src
"""
