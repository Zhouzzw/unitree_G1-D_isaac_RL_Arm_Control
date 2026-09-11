#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# ============================================================
# train_cloud.sh — G1D Isaac RL 云端 4090 全量训练脚本
#
# 用途：在算力自由平台 4090 实例（IsaacSim5.1+IsaacLab2.3.2 pip 版）上
#       跑全量训练。pip 版 IsaacLab 无 isaaclab.sh，直接 conda python 启动。
#
# 用法：
#   bash scripts/train_cloud.sh                          # 默认 1024 envs × 50000 iter（前台）
#   bash scripts/train_cloud.sh --num_envs 2048          # 显存允许时加大批量
#   bash scripts/train_cloud.sh --max_iterations 50000
#   bash scripts/train_cloud.sh --background             # 后台跑 + nohup 日志
#   bash scripts/train_cloud.sh --dry-run                # 只做预检不训练
#   bash scripts/train_cloud.sh --smoke                  # 只跑 500 iter 冒烟
#
# 前置：已解压 g1d_rl_upload.tar.gz 到当前目录，已 conda activate isaaclab
# ============================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." &> /dev/null && pwd)"
cd "${REPO_DIR}"

NUM_ENVS=1024
MAX_ITERS=50000
BACKGROUND=0
DRY_RUN=0
SMOKE=0
while [ $# -gt 0 ]; do
    case "$1" in
        --num_envs)       NUM_ENVS="$2"; shift 2 ;;
        --max_iterations) MAX_ITERS="$2"; shift 2 ;;
        --background)     BACKGROUND=1; shift ;;
        --dry-run)        DRY_RUN=1; shift ;;
        --smoke)          SMOKE=1; shift ;;
        *) echo "[WARN] 未知参数: $1（忽略）"; shift ;;
    esac
done

say()  { echo -e "\033[1;32m[TRAIN]\033[0m $*"; }
warn() { echo -e "\033[1;33m[WARN]\033[0m $*"; }
die()  { echo -e "\033[1;31m[FAIL]\033[0m $*" >&2; exit 1; }

# --- 0. 前置检查 ------------------------------------------------
say "=== 0. 前置检查 ==="
[ -f "src/setup.py" ] || die "src/setup.py 缺失 —— 未解压项目包？"
[ -f "assets/robots/g1d/g1d_left_arm.usd" ] || die "USD 资产缺失"
[ -f "src/g1d_rl/train/train.py" ] || die "train.py 缺失"
python -c "import g1d_rl" 2>/dev/null || { echo "  g1d_rl 未装 → 安装"; pip install -e src --quiet; }

# --- 1. GPU 验证 ------------------------------------------------
say "=== 1. GPU 验证 ==="
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    echo "   → 显存: ${GPU_MEM} MB"
    if [ "${GPU_MEM}" -lt 20000 ]; then
        warn "显存 ${GPU_MEM}MB < 20GB —— 4090 应为 24576MB，确认机型"
        if [ "${NUM_ENVS}" -gt 512 ]; then
            warn "num_envs ${NUM_ENVS} 在 <20GB 显存上可能超，建议降至 512"
        fi
    fi
else
    die "未找到 nvidia-smi —— 确认租的是 GPU 实例"
fi

python - <<'PY'
import torch
print(f"   → torch {torch.__version__} | CUDA {torch.version.cuda} | cuda_available={torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("torch CUDA 不可用！")
PY

# --- 2. 训练命令组装 --------------------------------------------
# pip 版 IsaacLab：无 isaaclab.sh，直接用 conda python 跑（AppLauncher 内部初始化 Kit）
PYTHON="$(command -v python)"
if [ "${SMOKE}" -eq 1 ]; then NUM_ENVS=128; MAX_ITERS=500; fi
CMD="${PYTHON} src/g1d_rl/train/train.py --headless --task G1DArm-Reach --num_envs ${NUM_ENVS} --max_iterations ${MAX_ITERS}"

say "=== 2. 训练配置 ==="
echo "   任务     : G1DArm-Reach"
echo "   num_envs : ${NUM_ENVS}"
echo "   iters    : ${MAX_ITERS}${SMOKE:+（冒烟）}"
echo "   命令     : ${CMD}"

if [ "${DRY_RUN}" -eq 1 ]; then
    say "dry-run：预检通过，未执行训练"
    exit 0
fi

# --- 3. 执行训练 ------------------------------------------------
say "=== 3. 开始训练 ==="
TS="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="logs/cloud_${TS}"
mkdir -p "${LOG_DIR}"

if [ "${BACKGROUND}" -eq 1 ]; then
    LOG_FILE="${LOG_DIR}/train.log"
    say "后台运行 → 日志: ${LOG_FILE}"
    nohup bash -c "cd ${REPO_DIR} && ${CMD}" > "${LOG_FILE}" 2>&1 &
    PID=$!
    echo "   PID: ${PID}"
    echo "   查看进度: tail -f ${LOG_FILE}"
    echo "   停止: kill ${PID}"
    echo "   训练产物: logs/rsl_rl/G1DArm-Reach/<时间戳>/model_best.pt"
else
    LOG_FILE="${LOG_DIR}/train.log"
    say "前台运行 → 日志: ${LOG_FILE}（Ctrl+C 中断）"
    bash -c "${CMD}" 2>&1 | tee "${LOG_FILE}"
    echo
fi

say "=== 完成 ==="
echo "   产物目录: logs/rsl_rl/G1DArm-Reach/"
echo "   best 模型: logs/rsl_rl/G1DArm-Reach/<时间戳>/model_best.pt"
echo "   打包下载: tar czf train_out.tar.gz logs/"
