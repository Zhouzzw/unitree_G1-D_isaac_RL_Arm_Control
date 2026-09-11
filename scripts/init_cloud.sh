#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# ============================================================
# init_cloud.sh — G1D Isaac RL 云端 4090 初始化脚本
#
# 用途：在算力自由平台的 IsaacSim5.1+IsaacLab2.3.2 镜像上，
#       完成「解包 → 定位 IsaacLab → 装包 → 冒烟验证」全流程。
# 设计：适配平台社区镜像（conda 环境名/IsaacLab 路径未知，自动探测）。
#
# 用法：
#   bash scripts/init_cloud.sh                 # 全自动初始化
#   bash scripts/init_cloud.sh --skip-smoke    # 跳过冒烟（仅装包）
#   bash scripts/init_cloud.sh --verbose       # 打印详细探测信息
#
# 前置：
#   - 已将 g1d_rl_upload.tar.gz 解压到项目根目录（本脚本所在 ../）
#   - 已激活含 isaacsim 的 conda 环境（未激活则自动探测）
# ============================================================
set -e

# --- 路径定位 --------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." &> /dev/null && pwd)"
cd "${REPO_DIR}"

SKIP_SMOKE=0
VERBOSE=0
for arg in "$@"; do
    case "${arg}" in
        --skip-smoke) SKIP_SMOKE=1 ;;
        --verbose)    VERBOSE=1 ;;
        *) echo "[WARN] 未知参数: ${arg}（忽略）" ;;
    esac
done

say()  { echo -e "\033[1;32m[INIT]\033[0m $*"; }
warn() { echo -e "\033[1;33m[WARN]\033[0m $*"; }
die()  { echo -e "\033[1;31m[FAIL]\033[0m $*" >&2; exit 1; }

# --- 0. 环境探测 ------------------------------------------------
say "=== 0. 环境探测 ==="

# 0.1 目录自检：关键文件必须在
[ -f "src/setup.py" ] || die "未找到 src/setup.py —— 请确认已把 g1d_rl_upload.tar.gz 解压到当前目录"
[ -f "assets/robots/g1d/g1d_left_arm.usd" ] || die "未找到 USD 资产 —— 包内容不完整"
[ -f "scripts/train.sh" ] || die "未找到 scripts/train.sh"

# 0.2 conda 环境探测：当前激活环境优先，否则自动找含 isaacsim 的环境
CONDA_EXE="$(command -v conda || true)"
if [ -z "${CONDA_EXE}" ]; then
    die "未找到 conda —— 云端镜像应自带 conda，请检查镜像选择"
fi

# 当前是否已激活含 isaacsim 的环境
CUR_ENV="$(basename "${CONDA_DEFAULT_ENV:-}")"
if [ -n "${CUR_ENV}" ] && python -c "import isaacsim" &> /dev/null; then
    ACTIVE_ENV="${CUR_ENV}"
    say "已激活环境 ${ACTIVE_ENV} 含 isaacsim ✓"
else
    # 探测所有 conda 环境里哪个含 isaacsim
    CANDIDATE=""
    for env in $(conda env list | awk 'NR>2 && $0 !~ /^#/ {print $1}'); do
        ENV_BIN="$(conda env list | awk -v e="$env" '$1==e {print $NF}')"
        ENV_BIN="${ENV_BIN:-$(conda info --base)/envs/${env}}"
        if [ -x "${ENV_BIN}/bin/python" ]; then
            if "${ENV_BIN}/bin/python" -c "import isaacsim" &> /dev/null; then
                CANDIDATE="${env}"
                break
            fi
        fi
    done
    if [ -n "${CANDIDATE}" ]; then
        ACTIVE_ENV="${CANDIDATE}"
        say "自动探测到含 isaacsim 的环境: ${ACTIVE_ENV}（激活）"
        source "$(conda info --base)/etc/profile.d/conda.sh"
        conda activate "${ACTIVE_ENV}"
    else
        warn "未探测到含 isaacsim 的 conda 环境 —— 请手动 conda activate 镜像自带的 Isaac 环境后重跑"
        exit 1
    fi
fi

# 0.3 验证版本（关键：IsaacLab 必须 ≥2.3 且 IsaacSim ≥5.1，与本地一致）
if [ "${VERBOSE}" -eq 1 ]; then
    say "--- 版本信息 ---"
    python -c "import isaacsim; print('  IsaacSim :', open(__import__('os').path.join(__import__('os').path.dirname(isaacsim.__file__),'VERSION')).read().strip())" 2>/dev/null || true
    python -c "import torch; print('  torch    :', torch.__version__, '| CUDA:', torch.version.cuda, '| 可用:', torch.cuda.is_available())"
    python -c "import rsl_rl; print('  rsl_rl   :', rsl_rl.__version__ if hasattr(rsl_rl,'__version__') else 'unknown')" 2>/dev/null || true
    # IsaacLab 权威版本 = VERSION 文件（python 包版本号是 0.54.x，易误导）
    if [ -f "${REPO_DIR}/external/IsaacLab/VERSION" ]; then
        echo "  IsaacLab : $(cat ${REPO_DIR}/external/IsaacLab/VERSION)（VERSION 文件）"
    else
        python -c "import isaaclab, importlib.metadata as m; print('  IsaacLab :', m.version('isaaclab'))" 2>/dev/null || true
    fi
fi

# --- 1. 定位 IsaacLab 并建立 symlink ----------------------------
say "=== 1. 定位 IsaacLab ==="

# 1.1 找镜像自带的 IsaacLab（含 isaaclab.sh 的目录）
ISAACLAB_DIR=""
for cand in \
    "${REPO_DIR}/external/IsaacLab" \
    "/root/IsaacLab" \
    "${HOME}/IsaacLab" \
    "/root/isaaclab" \
    "${HOME}/isaaclab" \
    "/workspace/IsaacLab" \
    ; do
    if [ -f "${cand}/isaaclab.sh" ]; then
        ISAACLAB_DIR="${cand}"
        break
    fi
done

# 1.2 若没找到，从 python 包路径反推（isaaclab editable 安装时源目录）
if [ -z "${ISAACLAB_DIR}" ]; then
    PY_ISAACLAB="$(python -c "import isaaclab, os; print(os.path.dirname(isaaclab.__file__))" 2>/dev/null || true)"
    if [ -n "${PY_ISAACLAB}" ]; then
        # editable 安装时 __file__ 指向 source/isaaclab，isaaclab.sh 在 repo 根
        for cand in "${PY_ISAACLAB}/../.." "${PY_ISAACLAB}" ; do
            if [ -f "${cand}/isaaclab.sh" ]; then
                ISAACLAB_DIR="$(cd "${cand}" && pwd)"
                break
            fi
        done
    fi
fi

[ -n "${ISAACLAB_DIR}" ] || die "未找到 IsaacLab 目录（需含 isaaclab.sh）—— 请确认镜像为 IsaacSim5.1+IsaacLab2.3.2"
say "镜像 IsaacLab 位于: ${ISAACLAB_DIR}"
cat "${ISAACLAB_DIR}/VERSION" 2>/dev/null && echo "" || true

# 1.3 建立 external/IsaacLab -> 镜像 IsaacLab 的 symlink（train.sh 依赖此路径）
if [ -f "external/IsaacLab/isaaclab.sh" ]; then
    # 已存在且有效（本地开发环境或有 symlink）→ 保留，不重建
    say "external/IsaacLab 已存在且有效（$(readlink external/IsaacLab || echo '本地目录')），保留 ✓"
else
    [ -e "external/IsaacLab" ] && rm -f "external/IsaacLab"
    mkdir -p external
    ln -s "${ISAACLAB_DIR}" "external/IsaacLab"
    say "已建立 symlink: external/IsaacLab -> ${ISAACLAB_DIR}"
fi

# --- 1.5 打 rsl_rl 配置补丁（云端 pip 版 IsaacLab 必需） ----------
# pip 版 isaaclab_rl/rsl_rl 缺 rsl_rl 5.x 新格式配置类（RslRlMLPModelCfg）与
# deprecated cfg 迁移函数，不打补丁训练崩（详见 docs/cloud_4090_pitfalls.md）。
if [ -f "scripts/apply_cloud_patch.sh" ]; then
    say "=== 1.5 应用 rsl_rl 配置补丁 ==="
    bash scripts/apply_cloud_patch.sh
fi

# --- 2. 安装 g1d_rl 包 ------------------------------------------
say "=== 2. 安装 g1d_rl 包 ==="
pip install -e src --quiet
say "g1d_rl 安装完成 ✓"

# --- 3. 冒烟验证（可选 --skip-smoke 跳过） ----------------------
if [ "${SKIP_SMOKE}" -eq 1 ]; then
    say "已跳过冒烟（--skip-smoke）"
    say "=== 初始化完成 ==="
    exit 0
fi

say "=== 3. 冒烟验证 ==="

# 3.1 任务可发现性（不必拉起 Kit，只查 gym 注册表导入）
python - <<'PY'
import gym
import g1d_rl.tasks  # 触发 import_packages → gym.register
tasks = sorted({t for t in gym.registry if t.startswith("G1DArm")})
print("[SMOKE] 已注册 G1D 任务:", tasks)
assert "G1DArm-Reach" in tasks, "G1DArm-Reach 未注册！"
print("[SMOKE] G1DArm-Reach 任务可发现 ✓")
PY

# 3.2 短冒烟训练（500 iter，验证零 NaN + 能拉起 Kit）
say "短冒烟训练 500 iter（拉起 Kit，验证版本兼容 + 零 NaN）..."
bash scripts/train.sh --task G1DArm-Reach --num_envs 128 --max_iterations 500

say "=== 初始化完成：环境就绪，可执行全量训练 ==="
echo
echo "下一步："
echo "  bash scripts/train_cloud.sh --num_envs 1024 --max_iterations 50000"
