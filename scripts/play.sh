#!/usr/bin/env bash
# G1D Isaac RL 回放/可视化入口（对齐 unitree_rl_lab.sh 的 -p）。
# 用法：bash scripts/play.sh --task XXX [其他参数]
set -e

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." &> /dev/null && pwd)"
UT_RL_LAB="${REPO_DIR}/external/unitree_rl_lab"

if [ ! -f "${UT_RL_LAB}/scripts/rsl_rl/play.py" ]; then
    echo "[Error] 未找到 external/unitree_rl_lab" >&2
    exit 1
fi

if [ -z "${CONDA_PREFIX}" ]; then
    echo "[Warning] 未激活 conda 环境，请先 conda activate env_isaaclab" >&2
fi

PYTHON="${CONDA_PREFIX:+${CONDA_PREFIX}/bin/}python"

cd "${UT_RL_LAB}"
${PYTHON} scripts/rsl_rl/play.py "$@"
