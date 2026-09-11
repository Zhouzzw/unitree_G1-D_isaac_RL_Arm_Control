#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# G1D Isaac RL 回放/评估入口（自建 eval_reach.py，跑首版验收指标）。
#   回放可视化：暂用 --num_envs 小批量 + 弹出窗口（去掉 --headless）。
#   验收评估：bash scripts/play.sh --headless --num_episodes 200
set -e
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." &> /dev/null && pwd)"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH}"
if [ -z "${CONDA_PREFIX}" ]; then
    echo "[Warning] 未激活 conda 环境，请先 conda activate env_isaaclab" >&2
fi
cd "${REPO_DIR}"
./external/IsaacLab/isaaclab.sh -p src/g1d_rl/eval/eval_reach.py "$@"