# SPDX-License-Identifier: Apache-2.0
"""Installation script for the 'g1d_rl' python package.

G1D 单臂机械臂 Isaac Lab RL 环境包。
参照 external/unitree_rl_lab/source/unitree_rl_lab/setup.py 的组织方式，
用 find_packages 收集子包（tasks/manipulation/... 多层结构），
使 Isaac Lab 的 import_packages 能发现 gym 注册任务。
"""

import os

from setuptools import find_packages, setup

# 包根路径
ROOT = os.path.dirname(os.path.realpath(__file__))

# 仅需极少的强制依赖（isaacsim/isaaclab 由 Isaac Lab 环境提供）
INSTALL_REQUIRES = ["psutil"]

setup(
    name="g1d_rl",
    packages=find_packages(include=["g1d_rl", "g1d_rl.*"]),
    version="0.1.0",
    description="G1D single-arm dexterous manipulator Isaac Lab RL environment",
    python_requires=">=3.10",
    install_requires=INSTALL_REQUIRES,
    include_package_data=True,
    zip_safe=False,
)
