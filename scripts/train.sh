#!/usr/bin/env bash
# G1D Isaac RL 训练入口（对齐 unitree_rl_lab.sh 的 -t / -l）。
# 用法：
#   bash scripts/train.sh --task XXX            # 训练指定任务（headless）
#   bash scripts/train.sh --list                # 列出可用任务
#   bash scripts/train.sh --task XXX [其他参数] # 透传给 train.py
set -e

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." &> /dev/null && pwd)"
UT_RL_LAB="${REPO_DIR}/external/unitree_rl_lab"

if [ ! -f "${UT_RL_LAB}/scripts/rsl_rl/train.py" ]; then
    echo "[Error] 未找到 external/unitree_rl_lab（请先 clone 参考仓库）" >&2
    exit 1
fi

if [ -z "${CONDA_PREFIX}" ]; then
    echo "[Warning] 未激活 conda 环境，请先 conda activate env_isaaclab" >&2
fi

PYTHON="${CONDA_PREFIX:+${CONDA_PREFIX}/bin/}python"

case "$1" in
    -l|--list)
        shift
        ${PYTHON} "${UT_RL_LAB}/scripts/list_envs.py" "$@"
        ;;
    -t|--train|--task)
        # 直接透传给官方 train.py，并在 scripts/rsl_rl 下执行
        shift
        cd "${UT_RL_LAB}"
        ${PYTHON} scripts/rsl_rl/train.py --headless "$@"
        ;;
    *)
        echo "用法: bash scripts/train.sh (-l|--list) | (--task TASK [参数])" >&2
        exit 1
        ;;
esac
