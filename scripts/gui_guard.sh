#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# 内存看门狗：在独立会话中启动目标命令，MemAvailable 低于阈值时整组击杀。
# 背景：本机 15.6GB RAM + 2GB swap，Kit GUI 首次着色器编译曾把整机抖到强制重启
# （2026-08-22，详见 PROGRESS.md）。所有带窗口的 Isaac Lab 启动都应套本脚本。
#
# 用法：
#   bash scripts/gui_guard.sh [--threshold-mb 1500] -- <command...>
# 退出码：42 = 看门狗触发击杀；其他 = 目标命令自身退出码
set -u

THR_MB=1500   # 可用内存低于此值(MB)即击杀，留足给内核/桌面合成器的余量
INTERVAL_S=1  # 轮询间隔

if [ "${1:-}" = "--threshold-mb" ]; then
    THR_MB="$2"; shift 2
fi
[ "${1:-}" = "--" ] && shift

# setsid 使目标成为新会话首进程 → 整组可一锅端（Kit/python 子进程全在内）
setsid "$@" &
PGID=$!
echo "[guard] started pgid=$PGID threshold=${THR_MB}MB interval=${INTERVAL_S}s"

while kill -0 -- -"$PGID" 2>/dev/null || kill -0 "$PGID" 2>/dev/null; do
    AVAIL=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    if [ "$AVAIL" -lt "$THR_MB" ]; then
        echo "[guard] !!! MemAvailable ${AVAIL}MB < ${THR_MB}MB → KILL process group $PGID"
        kill -KILL -- -"$PGID" 2>/dev/null
        # Kit 内部会自建进程组，纯组杀可能漏（2026-08-22 实测残留占 2GB 显存）——按脚本名补刀。
        # 注意：模式只匹配本评估脚本，勿放宽到通用 python（防误伤并行训练）
        pkill -KILL -f "eval_reach\.py" 2>/dev/null
        exit 42
    fi
    sleep "$INTERVAL_S"
done

wait "$PGID" 2>/dev/null
exit $?
