# SPDX-License-Identifier: Apache-2.0
"""
Register Gym environments.
"""

from isaaclab_tasks.utils import import_packages

# 用于禁止从子包导入 configs 的黑名单
_BLACKLIST_PKGS = []
# 导入本包下所有子包（触发 gym.register）
import_packages(__name__, _BLACKLIST_PKGS)
