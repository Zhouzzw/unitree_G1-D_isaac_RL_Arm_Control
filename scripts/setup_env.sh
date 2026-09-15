#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# G1D Isaac 环境安装脚本（骨架占位）。
# 实际安装步骤以 external/unitree_rl_lab/README.md 为准（首次需手动装 Isaac Lab）。
set -e

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." &> /dev/null && pwd)"
UT_RL_LAB="${REPO_DIR}/external/unitree_rl_lab"

echo "=== 1. 检查 conda 环境 ==="
if [ -z "${CONDA_PREFIX}" ]; then
    echo "[Error] 未激活 conda 环境。请先安装并激活 Isaac Lab 环境："
    echo "  conda create -n env_isaaclab ...   # 参见官方安装指南"
    echo "  conda activate env_isaaclab"
    exit 1
fi
echo "使用 conda env: ${CONDA_PREFIX}"

echo "=== 2. 安装本工作空间的 g1d_rl 包（可编辑，打包定义在 src/setup.py） ==="
pip install -e "${REPO_DIR}/src/"

echo "=== 3. 安装 unitree_rl_lab 参考包 ==="
if [ -f "${UT_RL_LAB}/unitree_rl_lab.sh" ]; then
    ( cd "${UT_RL_LAB}" && ./unitree_rl_lab.sh -i )
else
    pip install -e "${UT_RL_LAB}/source/unitree_rl_lab/"
fi

echo "=== 4. 校验 ==="
python -c "import isaaclab, isaaclab_tasks; print('isaaclab OK')" || echo "[Warning] isaaclab 未就绪"

echo "完成。记得配置 G1D 资产路径（assets/robots/）后再训练。"
