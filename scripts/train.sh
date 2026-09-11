#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# G1D Isaac RL 训练入口（自建 train.py，绕过 external 的 Unitree-* 任务白名单）。
# 用法：
#   bash scripts/train.sh --task G1DArm-Reach              # 训练（headless）
#   bash scripts/train.sh --task G1DArm-Reach --num_envs 1024 --max_iterations 50000
set -e
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." &> /dev/null && pwd)"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH}"
if [ -z "${CONDA_PREFIX}" ]; then
    echo "[Warning] 未激活 conda 环境，请先 conda activate env_isaaclab" >&2
fi
# 用 isaaclab.sh -p 拉起 Kit：train.py 深层 import isaaclab 需 pxr/omni（Kit 运行时注入），
# 裸 python 会报 "No module named 'pxr'"（冒烟已验证）。传脚本路径（train.py 有 __main__ 块），
# cwd 保持调用目录（isaaclab.sh -p 的 python 启动目录 = 调用目录，verify_compile 已实证）。
cd "${REPO_DIR}"
./external/IsaacLab/isaaclab.sh -p src/g1d_rl/train/train.py --headless "$@"