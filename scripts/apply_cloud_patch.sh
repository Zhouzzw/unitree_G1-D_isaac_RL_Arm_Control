#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# ============================================================
# apply_cloud_patch.sh — 云端 IsaacLab rsl_rl 配置 API 补丁
#
# 为什么需要：云端 IsaacSim5.1+IsaacLab2.3.2 是 pip 版，其 isaaclab_rl/rsl_rl
# 的 rl_cfg/utils 比本地 git main 旧，缺 rsl_rl 5.x 新格式配置类（RslRlMLPModelCfg）
# 与 deprecated cfg 迁移函数（handle_deprecated_rsl_rl_cfg）。不补则训练崩：
#   - ImportError: cannot import name 'RslRlMLPModelCfg'
#   - TypeError: MLPModel.__init__() got an unexpected keyword argument 'stochastic'
# 详见 docs/cloud_4090_pitfalls.md（坑 2/3）。
#
# 用法：
#   bash scripts/apply_cloud_patch.sh          # 自动定位云端 isaaclab_rl/rsl_rl 并覆盖
#   bash scripts/apply_cloud_patch.sh --dry    # 只打印目标路径不覆盖
# ============================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
PATCH_DIR="${SCRIPT_DIR}/cloud_patch"

# 云端 isaaclab_rl/rsl_rl 的可能路径（pip 版 IsaacLab 结构）
TARGETS=(
    "/opt/conda/envs/isaaclab/lib/python3.11/site-packages/isaaclab/source/isaaclab_rl/isaaclab_rl/rsl_rl"
    "${CONDA_PREFIX}/lib/python3.11/site-packages/isaaclab/source/isaaclab_rl/isaaclab_rl/rsl_rl"
)

FILES=(__init__.py rl_cfg.py rnd_cfg.py symmetry_cfg.py utils.py)

say()  { echo -e "\033[1;32m[PATCH]\033[0m $*"; }
die()  { echo -e "\033[1;31m[FAIL]\033[0m $*" >&2; exit 1; }

DRY=0
[ "$1" = "--dry" ] && DRY=1

# 1. 定位目标目录
TARGET=""
for t in "${TARGETS[@]}"; do
    if [ -f "${t}/rl_cfg.py" ]; then
        TARGET="${t}"
        break
    fi
done
if [ -z "${TARGET}" ]; then
    warn() { echo -e "\033[1;33m[WARN]\033[0m $*"; }
    warn "未找到云端 isaaclab_rl/rsl_rl 目录（应含 rl_cfg.py）—— 跳过补丁（本地开发环境无此目录，正常）"
    exit 0
fi
say "目标目录: ${TARGET}"

# 2. 校验补丁文件齐全
for f in "${FILES[@]}"; do
    [ -f "${PATCH_DIR}/${f}" ] || die "补丁文件缺失: ${PATCH_DIR}/${f}"
done

if [ "${DRY}" -eq 1 ]; then
    say "dry-run：将覆盖以下文件（先备份）:"
    for f in "${FILES[@]}"; do
        echo "  ${TARGET}/${f}  <-  ${PATCH_DIR}/${f}"
    done
    exit 0
fi

# 3. 备份 + 覆盖
say "备份现有文件为 .bak ..."
for f in "${FILES[@]}"; do
    [ -f "${TARGET}/${f}" ] && cp "${TARGET}/${f}" "${TARGET}/${f}.bak"
done

say "覆盖云端文件 ..."
for f in "${FILES[@]}"; do
    cp "${PATCH_DIR}/${f}" "${TARGET}/${f}"
    echo "  ✓ ${TARGET}/${f}"
done

# 4. 验证 rl_cfg.py 是本地版（13412 字节）
SIZE=$(wc -c < "${TARGET}/rl_cfg.py")
[ "${SIZE}" -eq 13412 ] || die "rl_cfg.py 大小 ${SIZE} ≠ 13412（覆盖异常？）"
say "rl_cfg.py 覆盖成功（${SIZE} 字节 = 本地版）✓"

# 5. 提示
say "补丁完成。重跑训练："
echo "  python src/g1d_rl/train/train.py --headless --task G1DArm-Reach --num_envs 128 --max_iterations 500"
