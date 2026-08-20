#!/usr/bin/env bash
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
PYTHON="${CONDA_PREFIX:+${CONDA_PREFIX}/bin/}python"
cd "${REPO_DIR}"
${PYTHON} -m g1d_rl.train.train --headless "$@"