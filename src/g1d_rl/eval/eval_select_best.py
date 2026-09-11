# SPDX-License-Identifier: Apache-2.0
"""训练完一次性 Play-eval 挑选 best（ADR 0005 最小落地）。

在给定 run 目录下遍历全部 model_*.pt（数值排序），逐个用 Play 版干净配置评估，
按「成功率优先、并列看 mean reward」挑出最优 checkpoint，复制为 model_best.pt。

复用：eval_reach.evaluate_checkpoint（Play cfg 加载 + 确定性推理 + obs 精确解包指标）；
单个 Play env + 单个 OnPolicyRunner 反复 load 不同 checkpoint（rsl_rl load 只换 alg 权重，
env 可复用，无需每 ckpt 重建 → 省 Kit 冷启动与显存峰值）。

用法：
    conda activate env_isaaclab
    # 挑最新 run 的 best
    python src/g1d_rl/eval/eval_select_best.py --headless
    # 挑指定 run / 限 iter 区间 / 更多 episodes
    python src/g1d_rl/eval/eval_select_best.py --headless \
        --run 2026-08-29_09-14-34 --num_episodes 200

产物：<run>/model_best.pt（= eval 最优 checkpoint 的拷贝）+ 终端排行榜。
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil

import numpy as np

import gymnasium as gym

from importlib import metadata

from isaaclab.app import AppLauncher

_EXPERIMENT = "G1DArm-Reach"


def _iter_of(path: str) -> int:
    """从 model_<iter>.pt 提取迭代号（数值比较用，勿用字典序——model_9900>model_49999）。"""
    return int(os.path.basename(path).split("_")[1].split(".")[0])


def _list_checkpoints(run_dir: str, iters=None):
    """列出 run_dir 下全部数值迭代 checkpoint（排除 model_best.pt），按 iter 升序。"""
    models = [
        p for p in glob.glob(os.path.join(run_dir, "model_*.pt"))
        if os.path.basename(p).split("_")[1][0].isdigit()  # 排除 model_best.pt
    ]
    models.sort(key=_iter_of)
    if iters is not None:
        lo, hi = iters
        models = [p for p in models if lo <= _iter_of(p) <= hi]
    return models


def _summary_bins(env, records):
    """失败分箱文本（复用 eval_reach 诊断逻辑的轻量版，供排行榜展示）。"""
    if not records:
        return {}
    ok_arr = np.array([r["success"] for r in records])
    goals = np.array([r["goal"] for r in records])
    bins = {}
    rng_cfg = env.unwrapped.command_manager.get_term("target_pose").cfg.ranges
    if getattr(rng_cfg, "mode", "box") == "sphere":
        cen = np.asarray(rng_cfg.center)
        d = goals - cen
        dims = {
            "r": (np.linalg.norm(d, axis=1), rng_cfg.r),
            "el": (np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1]))),
                   tuple(map(np.degrees, rng_cfg.elevation))),
            "az": (np.degrees(np.arctan2(d[:, 1], d[:, 0])),
                   tuple(map(np.degrees, rng_cfg.azimuth))),
        }
    else:
        dims = {ax: (goals[:, i], (getattr(rng_cfg, ax)[0], getattr(rng_cfg, ax)[1]))
                for i, ax in enumerate("xyz")}
    for name, (vals, (lo, hi)) in dims.items():
        edges = np.linspace(lo, hi, 4)
        idx = np.clip(np.searchsorted(edges[1:-1], vals), 0, 2)
        cells = []
        for b in range(3):
            m = idx == b
            rate = (1 - ok_arr[m].mean()) * 100 if m.any() else float("nan")
            cells.append(f"[{edges[b]:.2f},{edges[b+1]:.2f}):{rate:.0f}%(n={m.sum()})")
        bins[name] = " ".join(cells)
    return bins


def main():
    parser = argparse.ArgumentParser(description="G1DArm-Reach 训练后按 Play-eval 挑 best")
    parser.add_argument("--run", type=str, default=None,
                        help="run 目录名（logs/rsl_rl/G1DArm-Reach/<run>）；缺省取最新")
    parser.add_argument("--iters", type=str, default=None,
                        help="iter 闭区间过滤 'lo,hi'（含两端，如 '45000,50000'；缺省评估全部）")
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--num_episodes", type=int, default=200,
                        help="每个 checkpoint 评估的 episode 总数（跨所有 env）")
    parser.add_argument("--task", type=str, default=_EXPERIMENT)
    AppLauncher.add_app_launcher_args(parser)
    args_cli = parser.parse_args()
    args_cli.enable_cameras = False

    app_launcher = AppLauncher(args_cli)
    simulation_app = app_launcher.app

    import g1d_rl.tasks  # noqa: F401  App 启动后注册任务
    from rsl_rl.runners import OnPolicyRunner
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from g1d_rl.eval.eval_reach import evaluate_checkpoint

    # --- 定位 run ---
    root = os.path.abspath(os.path.join("logs", "rsl_rl", _EXPERIMENT))
    if args_cli.run:
        run_dir = os.path.join(root, args_cli.run)
        if not os.path.isdir(run_dir):
            print(f"[Error] run 不存在: {run_dir}")
            return
    else:
        runs = sorted(glob.glob(os.path.join(root, "*", "")))
        if not runs:
            print(f"[Error] 未找到 {root}/*/，请先训练或 --run 指定")
            return
        run_dir = runs[-1]
    print(f"[INFO] run: {run_dir}")

    iters = None
    if args_cli.iters:
        lo, hi = map(int, args_cli.iters.split(","))
        iters = (lo, hi)
    ckpts = _list_checkpoints(run_dir, iters)
    if not ckpts:
        print("[Error] run 下无 model_*.pt（或 --iters 过滤为空）")
        return
    print(f"[INFO] 待评估 {len(ckpts)} 个 checkpoint: iter "
          f"{_iter_of(ckpts[0])} ~ {_iter_of(ckpts[-1])}（step 100）")

    # --- 建单个 Play env + runner（跨 ckpt 复用，只换权重）---
    env_cfg = load_cfg_from_registry(args_cli.task, "play_env_cfg_entry_point")
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    env_cfg.viewer.eye = (1.4, 1.4, 1.1)
    env_cfg.viewer.lookat = (0.0, 0.0, 0.45)
    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    device = agent_cfg.device
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=".", device=device)

    # --- 逐个评估 ---
    results = []
    for path in ckpts:
        it = _iter_of(path)
        print(f"\n===== eval iter {it} =====", flush=True)
        try:
            runner.load(os.path.abspath(path))
            policy = runner.get_inference_policy(device=device)
            summary = evaluate_checkpoint(
                env, policy, args_cli.num_episodes, device, print_summary=True)
        except Exception as e:  # checkpoint 损坏/半截/结构不符 → 跳过不中断
            print(f"[WARN] iter {it} 评估失败，跳过: {e}", flush=True)
            continue
        summary["iter"] = it
        summary["bins"] = _summary_bins(env, summary["records"])
        results.append(summary)
        print(f"[INFO] iter {it}: success={summary['success_rate']*100:.1f}% "
              f"reward={summary['mean_reward']:.2f}", flush=True)

    if not results:
        print("[Error] 所有 checkpoint 均评估失败")
        return

    # --- 排行榜 + 挑 best（成功率优先，并列看 mean reward）---
    print(f"\n================  排行榜（按 iter）  ================", flush=True)
    print(f"{'iter':>6} {'succ%':>6} {'mean_rew':>9} {'pos_cm':>7} {'ori_deg':>8}", flush=True)
    for r in sorted(results, key=lambda r: r["iter"]):
        print(f"{r['iter']:>6} {r['success_rate']*100:>6.1f} {r['mean_reward']:>9.2f} "
              f"{r['mean_pos_err']*100:>7.2f} {np.degrees(r['mean_orient_err']):>8.2f}", flush=True)

    best = max(results, key=lambda r: (r["success_rate"], r["mean_reward"]))
    print(f"\n🎯 best = iter {best['iter']}: success={best['success_rate']*100:.1f}% "
          f"reward={best['mean_reward']:.2f}", flush=True)
    print(f"   失败分箱: {best.get('bins', {})}", flush=True)

    best_src = next(p for p in ckpts if _iter_of(p) == best["iter"])
    best_dst = os.path.join(run_dir, "model_best.pt")
    shutil.copy(best_src, best_dst)
    print(f"已复制 {os.path.basename(best_src)} → {best_dst}", flush=True)


if __name__ == "__main__":
    # 对齐 eval_reach：close() 优雅关闭会挂死，结果已落盘后 os._exit 硬退
    main()
    os._exit(0)
