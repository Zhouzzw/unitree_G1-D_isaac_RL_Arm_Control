#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# ============================================================
# demo_goals.sh — 单臂 RL reaching · 定点序列演示（逐点串行 /arm_move）
#
# 定位：固定 SEQ 表 → 可复现、可上镜的展示流程。
#       要「随机采样 + 到位率统计」用 target_publisher.py --action，二者互补。
#
# 用法:
#   bash demo_goals.sh              # 下发 SEQ 全部点（等到位结果再发下一个）
#   bash demo_goals.sh 1-5          # 只跑第 1~5 行（试跑 / 分段录制）
#   bash demo_goals.sh --check      # 只校验 SEQ 不发目标：域外(FAIL) / 仅pad放行·角±90°(注意)
#
# 前置（NX 真机）:
#   conda deactivate
#   source ~/qs_arm_vision/src/G1D_Arm_isaac_RL_ws/install/setup.bash
#   ros2 launch g1_arm_controller_rl real_robot.launch.py robot_mode:=real
#   等日志出现 "ArmMoveActionServer ready" + "DDS link established" 后再跑本脚本
#
# 改点：只改下面的 SEQ 表 —— 每行 `x y z roll° theta°`，行尾写备注
#   position = torso 系下末端（left_wrist_yaw_link 本体原点）目标，X 前 / Y 左 / Z 上
#   姿态四元数 = Rx(roll)·Rz(theta)，roll=开合角 / theta=指向角；0/0 → 单位四元数（朝前）
#   ⚠ 三条硬约束（改完先跑 `bash demo_goals.sh --check`）:
#     ① 位置必须在训练球域内（包 README §4.4）——域外会被 action server 的球域预检
#        立即拒成 result_code=1（不执行、也不必等超时）；「仅靠 ws_pad_m 外扩才放行」
#        的点虽能通过预检，但落在校准的低可达带（外圈 [0.37,0.43) 仅 35.4%），
#        实测多半执行超时 → --check 会标「注意」；
#     ② roll/theta 限 ±90°，且角度越大「位置+姿态联合可达率」越低（校准报告：
#        ±90° 联合可行率均值仅 28%），演示建议 ≤±45°；
#     ③ 四元数由 deploy_contract.quat_from_rx_rz 现算，**不要手写四元数** —— 本项目
#        朝向约定不是 tesseract 的 q_base（见包 README §4）。
#
# 到位口径：打 result_code —— 0=到位 / 1=未进入执行(策略未启动 或 目标超球域) /
#           2=取消 / 3=执行超时。
# ⚠ 每点耗时含 ros2 CLI 进程启动 + DDS 发现开销（~1s），只作粗略参考；
#   精确耗时看 NX 端 [arm_move_action_server] 的到位日志。
# ============================================================
set -u

ACTION="/arm_move"
TYPE="g1_arm_controller_rl/action/ArmMove"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # deploy_contract.py 同目录
PY="${PY:-python3}"            # 只用到 numpy + deploy_contract，conda python 亦可
WS_PAD_M="${WS_PAD_M:-0.05}"   # 与 launch 的 ws_pad_m 默认值保持一致

SEQ=(
  # x      y      z      roll°  theta°   场景
  "0.25  0.15  0.05    0      0"     # 01 home
  "0.35  0.05  0.12    0      0"     # 02 前伸
  "0.35  0.20  0.30    0      0"     # 03 上抬
  "0.15  0.10  0.15    0     -90"    # 04 近身
  "0.10  0.44  0.20    0      90"    # 05 外展
  "0.28  0.15  0.20   -90     0"     # 06 roll -90
  "0.25  0.15  0.05    0      0"     # 07 回home
)

# ============================================================
# 契约换算 / 校验（deploy_contract 单一定义源：不手写四元数，不自造球域判据）
# ============================================================

dc_quat() {  # $1..$3=xyz  $4=roll°  $5=theta°  → 打印 "w x y z"
  "$PY" - "$HERE" "$@" <<'PY'
import math, sys
sys.path.insert(0, sys.argv[1])
import deploy_contract as dc
x, y, z, roll, theta = (float(v) for v in sys.argv[2:7])
q = dc.quat_from_rx_rz(math.radians(roll), math.radians(theta))
print(" ".join("%.6f" % v for v in q))
PY
}

dc_check() {  # $1..$3=xyz  $4=roll°  $5=theta°  → 打印 "<OK|WARN|FAIL> <球域> <姿态>"
  "$PY" - "$HERE" "$WS_PAD_M" "$@" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import deploy_contract as dc
pad = float(sys.argv[2])                      # 与 launch 的 ws_pad_m 一致
x, y, z, roll, theta = (float(v) for v in sys.argv[3:8])
p = np.array([x, y, z])
# ① 位置：训练原域（r/el/az 都在采样区间内）→ OK；只有加上 ws_pad_m 才成立 → WARN
#    （校准报告：外圈 [0.37,0.43) 可达率仅 35.4%，pad 放行的点大概率到不了位）
if dc.in_target_shell(p, pad_m=0.0):
    env, verdict = "原域内", "OK"
elif dc.in_target_shell(p, pad_m=pad):
    env, verdict = "仅pad放行", "WARN"
else:
    env, verdict = "域外", "FAIL"
# ② 姿态：±90° 是采样上限，但位置+姿态联合可行率均值仅 28% → 极限角只提示不拦
amax = max(abs(roll), abs(theta))
if amax > 90.0:
    ang, verdict = "角>±90°", "FAIL"
elif amax >= 89.5:
    ang = "角±90°(极限)"
    if verdict == "OK":
        verdict = "WARN"
elif amax > 45.0:
    ang = "角45~90°"
else:
    ang = "角≤45°"
print(f"{verdict} {env} {ang}")
PY
}

label_of() {
  case "$1" in
    0) echo "到位" ;;
    1) echo "未进入执行（策略未启动 / 目标超出球域）" ;;
    2) echo "取消" ;;
    3) echo "执行超时" ;;
    *) echo "未知" ;;
  esac
}

# 依赖自检：NX 上 conda base 常抢 python3（py3.13 无 numpy），会以难懂的 ImportError 收场
if ! "$PY" -c "import numpy" >/dev/null 2>&1; then
  printf '[ERR  ] %s 无法 import numpy —— 多为 conda base 抢了 python3\n' "$PY"
  printf '        处理: conda deactivate，或 PY=/usr/bin/python3 bash %s\n' "$(basename "$0")"
  exit 1
fi

# ============================================================
# 参数解析
# ============================================================
MODE="send"; RANGE=""; START=0; END=0
case "${1:-}" in
  --check|-c) MODE="check" ;;
  "")         ;;
  [0-9]*-[0-9]*) RANGE="$1" ;;
  [0-9]*)        RANGE="$1" ;;
  *) printf '[ERR  ] 未知参数: %s（用法: bash %s [--check] [起-止行号]）\n' \
            "$1" "$(basename "$0")"; exit 2 ;;
esac
if [ -n "$RANGE" ]; then
  if [[ "$RANGE" == *-* ]]; then START="${RANGE%%-*}"; END="${RANGE##*-}"
  else START="$RANGE"; END="$RANGE"; fi
fi

n=${#SEQ[@]}

# ============================================================
# --check：只校验 SEQ（域外 / 角超界都会导致白跑一趟）
# ============================================================
if [ "$MODE" = "check" ]; then
  bad=0; warn=0
  for i in "${!SEQ[@]}"; do
    set -- ${SEQ[$i]}
    read -r verdict env_lbl ang_lbl <<< "$(dc_check "$1" "$2" "$3" "$4" "$5")"
    case "$verdict" in
      OK)   mark="[OK  ]" ;;
      WARN) mark="[注意]"; warn=$((warn + 1)) ;;
      *)    mark="[FAIL]"; bad=$((bad + 1)) ;;
    esac
    printf '%s #%02d  pos(%s, %s, %s)  roll %s° theta %s°  → %-10s %s\n' \
           "$mark" $((i + 1)) "$1" "$2" "$3" "$4" "$5" "$env_lbl" "$ang_lbl"
  done
  printf '\n[CHECK] 不合格 %d / 注意 %d / 共 %d 点（球域判据 pad=%sm）\n' \
         "$bad" "$warn" "$n" "$WS_PAD_M"
  printf '        FAIL(域外) → 预检立即拒成 result_code=1\n'
  printf '        注意(仅pad放行 / 角±90°) → 校准可达率低，容易执行超时(code=3)，建议改到原域内且 |角|≤45°\n'
  exit $((bad > 0))
fi

# ============================================================
# 启动门禁：action server 不在就别白跑一遍序列
# ============================================================
if ! ros2 action list 2>/dev/null | tr -d '\r' | grep -qx "$ACTION"; then
  printf '[ERR  ] 未发现 %s —— 请先执行:\n' "$ACTION"
  printf '        conda deactivate\n'
  printf '        ros2 launch g1_arm_controller_rl real_robot.launch.py robot_mode:=real\n'
  exit 1
fi

# ============================================================
# 主循环：逐点串行下发（等 result 再发下一个 = 单臂原子语义）
# ============================================================
ok=0; ran=0
for i in "${!SEQ[@]}"; do
  idx=$((i + 1))
  if [ "$START" != "0" ] && { [ "$idx" -lt "$START" ] || [ "$idx" -gt "$END" ]; }; then
    continue
  fi

  set -- ${SEQ[$i]}                       # $1..$3=xyz  $4=roll  $5=theta
  x=$1; y=$2; z=$3; roll=$4; theta=$5
  read -r qw qx qy qz <<< "$(dc_quat "$x" "$y" "$z" "$roll" "$theta")"

  printf '\n[TGT  ] #%02d/%02d  pos(%s, %s, %s)  roll %s° theta %s° → quat(%s, %s, %s, %s)\n' \
         "$idx" "$n" "$x" "$y" "$z" "$roll" "$theta" "$qw" "$qx" "$qy" "$qz"

  t0=$SECONDS
  out=$(ros2 action send_goal "$ACTION" "$TYPE" \
    "{target_pose: {header: {frame_id: torso_link}, pose: {position: {x: $x, y: $y, z: $z}, orientation: {x: $qx, y: $qy, z: $qz, w: $qw}}}}" 2>&1)
  dt=$((SECONDS - t0))

  code=$(sed -n 's/.*result_code: *\([0-9]*\).*/\1/p' <<< "$out" | tail -1); code=${code:-?}
  ran=$((ran + 1))
  if [ "$code" = "0" ]; then
    ok=$((ok + 1))
    printf '[DONE ] ✓ 到位（≈%ss，含 CLI 启动开销）\n' "$dt"
  else
    printf '[DONE ] ✗ code=%s（%s）（≈%ss）\n' "$code" "$(label_of "$code")" "$dt"
  fi
done

printf '\n[SUMMARY] %d/%d 到位（本次运行 %d 点 / 表内 %d 点）\n' \
       "$ok" "$ran" "$ran" "$n"
