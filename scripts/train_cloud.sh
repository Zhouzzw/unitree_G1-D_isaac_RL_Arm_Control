#!/usr/bin/env bash
# ============================================================
# train_cloud.sh — G1D Isaac RL 云端 4090 全量训练脚本
#
# 用途：在算力自由平台 4090 实例上跑全量训练，带 GPU/显存
#       预检 + 日志重定向 + 失败快照，避免白烧算力钱。
#
# 用法：
#   bash scripts/train_cloud.sh                          # 默认 1024 envs × 50000 iter（前台）
#   bash scripts/train_cloud.sh --num_envs 2048          # 显存允许时加大批量
#   bash scripts/train_cloud.sh --max_iterations 50000
#   bash scripts/train_cloud.sh --background             # 后台跑 + nohup 日志
#   bash scripts/train_cloud.sh --dry-run                # 只做预检不训练
#
# 前置：已跑过 scripts/init_cloud.sh（symlink + 装包完成）
# ============================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." &> /dev/null && pwd)"
cd "${REPO_DIR}"

NUM_ENVS=1024
MAX_ITERS=50000
BACKGROUND=0
DRY_RUN=0
while [ $# -gt 0 ]; do
    case "$1" in
        --num_envs)      NUM_ENVS="$2"; shift 2 ;;
        --max_iterations) MAX_ITERS="$2"; shift 2 ;;
        --background)    BACKGROUND=1; shift ;;
        --dry-run)       DRY_RUN=1; shift ;;
        *) echo "[WARN] 未知参数: $1（忽略）"; shift ;;
    esac
done

say()  { echo -e "\033[1;32m[TRAIN]\033[0m $*"; }
warn() { echo -e "\033[1;33m[WARN]\033[0m $*"; }
die()  { echo -e "\033[1;31m[FAIL]\033[0m $*" >&2; exit 1; }

# --- 0. 前置检查 ------------------------------------------------
say "=== 0. 前置检查 ==="
{ [ -L "external/IsaacLab" ] || [ -d "external/IsaacLab" ]; } && [ -f "external/IsaacLab/isaaclab.sh" ] \
    || die "external/IsaacLab 缺失或无效 —— 请先跑 scripts/init_cloud.sh"
[ -f "assets/robots/g1d/g1d_left_arm.usd" ] || die "USD 资产缺失"
[ -f "scripts/train.sh" ] || die "scripts/train.sh 缺失"
# g1d_rl 包检查（需在已激活的 Isaac conda 环境内）
if ! python -c "import g1d_rl" &> /dev/null; then
    if [ -n "${CONDA_DEFAULT_ENV}" ]; then
        die "g1d_rl 未安装 —— 请先跑 scripts/init_cloud.sh"
    else
        die "未激活 conda 环境 —— 请先 conda activate 镜像的 Isaac 环境，或跑 scripts/init_cloud.sh"
    fi
fi

# --- 1. GPU 验证 ------------------------------------------------
say "=== 1. GPU 验证 ==="
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    echo "   → GPU: ${GPU_NAME} | 显存: ${GPU_MEM} MB"
    # 4090 应 ≥ 20GB；显存太小提示调低 num_envs
    if [ "${GPU_MEM}" -lt 20000 ]; then
        warn "显存 ${GPU_MEM}MB < 20GB —— 4090 应为 24576MB，确认选的机型"
        if [ "${NUM_ENVS}" -gt 512 ]; then
            warn "num_envs ${NUM_ENVS} 在 <20GB 显存上可能超，建议降至 512"
        fi
    fi
else
    die "未找到 nvidia-smi —— 确认租的是 GPU 实例"
fi

# 从镜像附带的 python 检查 torch CUDA 可用
python - <<'PY'
import torch
print(f"   → torch {torch.__version__} | CUDA {torch.version.cuda} | cuda_available={torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("torch CUDA 不可用！请确认实例 GPU 驱动正常")
PY

# --- 2. 训练命令组装 --------------------------------------------
CMD="bash scripts/train.sh --task G1DArm-Reach --num_envs ${NUM_ENVS} --max_iterations ${MAX_ITERS}"
say "=== 2. 训练配置 ==="
echo "   任务     : G1DArm-Reach"
echo "   num_envs : ${NUM_ENVS}"
echo "   iters    : ${MAX_ITERS}"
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
    nohup bash -c "${CMD}" > "${LOG_FILE}" 2>&1 &
    PID=$!
    echo "   PID: ${PID}"
    echo "   查看进度: tail -f ${LOG_FILE}"
    echo "   停止: kill ${PID}"
    echo "   训练产物: logs/rsl_rl/<exp>/<时间戳>/model_best.pt"
else
    LOG_FILE="${LOG_DIR}/train.log"
    say "前台运行 → 日志: ${LOG_FILE}（Ctrl+C 中断）"
    # tee 同时打到终端和日志
    bash -c "${CMD}" 2>&1 | tee "${LOG_FILE}"
    echo
    say "训练结束（exit=$?）"
fi

say "=== 完成 ==="
echo "   产物目录: logs/rsl_rl/"
echo "   best 模型: logs/rsl_rl/<exp>/<时间戳>/model_best.pt"
echo "   打包下载: tar czf train_out.tar.gz logs/"
