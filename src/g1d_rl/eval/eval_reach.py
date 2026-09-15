# SPDX-License-Identifier: Apache-2.0
"""G1D reaching 评估束（首版验收指标，决策 1：模拟内收敛 + 首次成功率 90%+）。

加载已训练 policy，在随机采样目标上评估到位判据（决策 13）：
    pos_err < 3cm 且 orient_err < 5°（四元数最短旋转角）

指标从 **观测张量** 精确解包（obs 协议见 mdp/observations.py，28 维）：
    [0:7]  q_norm    [7:14] dq      [14:17] ee_pos/scale
    [17:21] ee_quat  [21:24] goal_pos/scale  [24:28] goal_quat
故 ee_pos = obs[14:17]*pos_obs_scale，goal_pos = obs[21:24]*scale，姿态同理。
首次成功率：每个 episode 内首次达到到位判据即计成功（决策 1「首次成功率」）。

用法：
    conda activate env_isaaclab
    python src/g1d_rl/eval/eval_reach.py --headless --num_episodes 200
    python src/g1d_rl/eval/eval_reach.py --task G1DArm-Reach --num_envs 2   # GUI 回放可视化
    # 或指定 checkpoint：--checkpoint logs/rsl_rl/G1DArm-Reach/run/model_5000.pt
"""
from __future__ import annotations

import argparse
import glob
import os
import time

import numpy as np
import torch

import gymnasium as gym

from importlib import metadata

from isaaclab.app import AppLauncher

from g1d_rl.deploy import deploy_contract as dc

# 到位容差 / obs 归一化常数：单一来源 = deploy_contract（训练 / 部署 / 评估同口径）
_POS_TOL = dc.POS_TOL_M
_ORIENT_TOL = dc.ORIENT_TOL_RAD
_OBS_SCALE = dc.POS_OBS_SCALE

# obs 段位（观测组件定义顺序即段位）
_SL = {"ee_pos": slice(14, 17), "ee_quat": slice(17, 21),
       "goal_pos": slice(21, 24), "goal_quat": slice(24, 28)}


def _quat_angle(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """四元数最短旋转角 (rad)，批量 (N,4)。"""
    dot = np.clip(np.abs(np.einsum("ij,ij->i", q1, q2)), 0.0, 1.0)
    return 2.0 * np.arccos(dot)


def _collect_records(env, policy, num_episodes, device,
                     gui_beat=None, should_continue=None):
    """在已建 env 上以确定性推理跑 num_episodes，返回 records。

    从 obs 精确解包到位判据（见模块 docstring 的 28 维协议），首个命中/结束时记一条 record。
    gui_beat: 非 None 时每步 sleep 到该周期（GUI 匀速播放）；should_continue: 非 None 时每步
    检查是否继续（GUI 点 X 中断）。headless 纯评估两者都不传。

    ⚠️ reset 与 step 须在同一 inference_mode 块内（对齐 rsl_rl rollout）：否则单 env 多次评估
    （eval_select_best 换 ckpt）时，上次 step 产出的 inference buffer 被下次 reset 在 inference_mode
    外 inplace → 报 "Inplace update to inference tensor outside InferenceMode"。实测 49600 成功、
    49700 起全失败的根因（2026-09-05）。
    """
    n_env = env.num_envs if hasattr(env, "num_envs") else env.unwrapped.num_envs
    first_hit = np.zeros(n_env, dtype=bool)
    ep_reward = np.zeros(n_env, dtype=np.float64)  # 每 env 当前 episode 累计 reward
    records = []
    total_episodes = 0
    step_of_ep = np.zeros(n_env, dtype=int)

    # reset 与 step 统一包在 inference_mode 内（对齐 rsl_rl rollout）。关键：若 reset 在
    # inference_mode 外执行，会对上次 step（inference_mode 内）产出的 inference buffer inplace
    # （如 events.reset_arm_joints → write_joint_state_to_sim → velocity buffer），报
    # "Inplace update to inference tensor outside InferenceMode"。单跑一次不炸（buffer 全新），
    # 但 eval_select_best 同 env 连续评估多个 ckpt 时第二个起必炸（实测 2026-09-05）。
    with torch.inference_mode():
        obs, _ = env.reset()
        obs = obs.to(device=device)
        while total_episodes < num_episodes:
            t_start = time.time()
            if should_continue is not None and not should_continue():
                break
            actions = policy(obs)
            obs, reward, dones, infos = env.step(actions)
            obs = obs.to(device=device)
            obs_np = obs["policy"].cpu().numpy()
            reward_np = reward.cpu().numpy() if hasattr(reward, "cpu") else np.asarray(reward)

            ee_pos = obs_np[:, _SL["ee_pos"]] * _OBS_SCALE
            goal_pos = obs_np[:, _SL["goal_pos"]] * _OBS_SCALE
            ee_q = obs_np[:, _SL["ee_quat"]]
            goal_q = obs_np[:, _SL["goal_quat"]]
            pos_err = np.linalg.norm(ee_pos - goal_pos, axis=1)
            orient_err = _quat_angle(ee_q, goal_q)
            hit = (pos_err < _POS_TOL) & (orient_err < _ORIENT_TOL)

            newly = hit & (~first_hit)
            for i in np.where(newly)[0]:
                records.append({
                    "success": True, "pos_err": float(pos_err[i]),
                    "orient_err": float(orient_err[i]), "hit_step": int(step_of_ep[i]),
                    "goal": goal_pos[i].tolist(), "reward": float(ep_reward[i]),
                })
                first_hit[i] = True

            ep_reward += reward_np
            step_of_ep += 1

            done_ids = np.where(dones.cpu().numpy())[0]
            for i in done_ids:
                total_episodes += 1
                if not first_hit[i]:
                    records.append({
                        "success": False, "pos_err": float(pos_err[i]),
                        "orient_err": float(orient_err[i]), "hit_step": int(step_of_ep[i]),
                        "goal": goal_pos[i].tolist(), "reward": float(ep_reward[i]),
                    })
                first_hit[i] = False
                step_of_ep[i] = 0
                ep_reward[i] = 0.0

            if gui_beat is not None:
                time.sleep(max(0.0, gui_beat - (time.time() - t_start)))

    return records


def evaluate_checkpoint(env, policy, num_episodes, device, print_summary=True,
                        gui_beat=None, should_continue=None):
    """在已建 Play env 上评估一个确定性 policy，返回指标 dict（供挑选器/单跑共用）。

    Args:
        env: 已构建的 RslRlVecEnvWrapper（Play cfg，旁路课程/DR）。
        policy: 确定性推理 policy（get_inference_policy 产出，eval_mode）。
        num_episodes: 评估的 episode 总数（跨所有 env）。
        device: obs 所在设备。
        print_summary: 是否打印汇总（单跑 True；挑选器逐 ckpt 评估可关）。
        gui_beat: GUI 匀速播放节拍秒数（None=headless 纯评估不节拍）。
        should_continue: 可选 callable，每步询问是否继续（GUI 点 X 中断）。

    Returns:
        dict: 含 success_rate / mean_reward / mean_pos_err / mean_orient_err /
              mean_hit_step / n_episodes / records。
    """
    records = _collect_records(env, policy, num_episodes, device,
                               gui_beat=gui_beat, should_continue=should_continue)
    ok = sum(r["success"] for r in records)
    n = len(records)
    succ_rate = ok / n if n else 0.0
    avg_pos = np.mean([r["pos_err"] for r in records]) if records else float("nan")
    avg_orient = np.mean([r["orient_err"] for r in records]) if records else float("nan")
    hits = [r["hit_step"] for r in records if r["success"]]
    avg_hit_step = np.mean(hits) if hits else float("nan")

    if print_summary:
        print(f"\n================  G1DArm-Reach 评估  ================", flush=True)
        print(f"episodes : {n}", flush=True)
        print(f"首次成功率: {succ_rate*100:.1f} %   (验收 ≥90%)", flush=True)
        print(f"mean pos_err   : {avg_pos*100:.2f} cm   (容差 3cm)", flush=True)
        print(f"mean orient_err: {np.degrees(avg_orient):.2f} °    (容差 5°)", flush=True)
        print(f"mean 到位步数  : {avg_hit_step:.1f} 步 @20ms", flush=True)
        print(f"成功率{'达成 ✅' if succ_rate >= 0.9 else '未达成 ❌'}", flush=True)

    return {
        "success_rate": succ_rate,
        "mean_reward": float(np.mean([r.get("reward", 0.0) for r in records])) if records else 0.0,
        "mean_pos_err": float(avg_pos),
        "mean_orient_err": float(avg_orient),
        "mean_hit_step": float(avg_hit_step),
        "n_episodes": n,
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description="Eval G1DArm-Reach trained policy.")
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--num_episodes", type=int, default=200, help="评估的 episode 总数（跨所有 env）")
    parser.add_argument("--task", type=str, default="G1DArm-Reach")
    parser.add_argument("--checkpoint", type=str, default=None, help="显式 checkpoint；缺省取最新")
    AppLauncher.add_app_launcher_args(parser)
    # 无 hydra 装饰器：直接解析全部自定义参数（不再需要 parse_known_args + sys.argv 重写）
    args_cli = parser.parse_args()
    args_cli.enable_cameras = False

    app_launcher = AppLauncher(args_cli)
    simulation_app = app_launcher.app

    # 诊断钩子：G1D_EVAL_DUMP_STACK=1 时 120s 后自 dump Python 栈（不退出），
    # 用于定位 headless env 创建卡死点（卡在 C 扩展调用时栈仍会打印调用帧）。
    import faulthandler
    import os

    if os.environ.get("G1D_EVAL_DUMP_STACK"):
        print("[INFO] faulthandler armed: dump stack after 120s", flush=True)
        faulthandler.dump_traceback_later(120, exit=False)

    import g1d_rl.tasks  # noqa: F401  App 启动后注册任务
    from rsl_rl.runners import OnPolicyRunner
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    def run_eval():
        """评估主体（无 hydra 装饰器）。

        官方 play.py 范式（unitree_rl_lab/scripts/rsl_rl/play.py:70）：用
        `load_cfg_from_registry(task, "play_env_cfg_entry_point")` 显式加载 **Play 版** cfg
        （旁路课程/DR），而非 hydra_task_config 硬编码的 env_cfg_entry_point（训练版）。
        否则 eval 会在课程/DR 全开下测，口径不可复现。
        """
        env_cfg = load_cfg_from_registry(args_cli.task, "play_env_cfg_entry_point")
        agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
        # 参数覆写（对齐 parse_env_cfg + play.py）
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.sim.device = args_cli.device
        # 近机位相机：默认 (7.5,7.5,7.5) 看 0.6m 臂太小；对准臂工作空间中心
        env_cfg.viewer.eye = (1.4, 1.4, 1.1)
        env_cfg.viewer.lookat = (0.0, 0.0, 0.45)
        env = gym.make(args_cli.task, cfg=env_cfg)
        # clip_actions 必须与训练侧一致（agent_cfg 提供，None/float）；
        # 硬编码 True 会进 gym.spaces.Box(high=bool) 被 gymnasium 拒收（对齐 train.py）
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

        # 定位 checkpoint
        if args_cli.checkpoint:
            ckpt = args_cli.checkpoint
        else:
            runs = sorted(glob.glob("logs/rsl_rl/G1DArm-Reach/*/"))
            if not runs:
                print("[Error] 未找到 logs/rsl_rl/G1DArm-Reach/*/，请先训练或 --checkpoint 指定")
                return
            # 优先取 best（由 eval_select_best.py 训练后 Play-eval 产出，见该脚本 / ADR 0005）；
            # 无 best 时数值排序取最新——lexicographic sort 会把 model_9900 排到
            # model_49999 之后（'9'>'4'），导致取到中途策略（8-25 曾误用 9900 算出 70.1%）。
            best_path = os.path.join(runs[-1], "model_best.pt")
            if os.path.isfile(best_path):
                ckpt = best_path
            else:
                models = sorted(
                    (p for p in glob.glob(os.path.join(runs[-1], "model_*.pt"))
                     if os.path.basename(p).split("_")[1][0].isdigit()),
                    key=lambda p: int(os.path.basename(p).split("_")[1].split(".")[0]),
                )
                if not models:
                    print(f"[Error] {runs[-1]} 下无 model_*.pt，请先训练或 --checkpoint 指定")
                    return
                ckpt = models[-1]
        print(f"[INFO] Checkpoint: {ckpt}", flush=True)

        device = agent_cfg.device
        # deprecated cfg 迁移（stochastic→distribution_cfg 等）：对齐 train.py:109，
        # 缺则 rsl_rl≥5 构造报 "unexpected keyword argument 'stochastic'"
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=".", device=device)
        runner.load(os.path.abspath(ckpt))
        # 推理入口：rsl_rl≥5 的 PPO.act 无 deterministic 参数（仅训练采样用），
        # 确定性推理走官方 play.py 范式 get_inference_policy（内部已 eval_mode）
        policy = runner.get_inference_policy(device=device)

        # --- 评估：复用模块级 evaluate_checkpoint（含确定性推理 + 从 obs 精确解包）---
        # GUI 下按 step_dt 匀速播放 + 支持点 X 中断；headless 纯评估不节拍
        step_dt = env.unwrapped.step_dt
        summary = evaluate_checkpoint(
            env, policy, args_cli.num_episodes, device,
            print_summary=True,
            gui_beat=step_dt if not args_cli.headless else None,
            should_continue=(simulation_app.is_running if not args_cli.headless else None),
        )
        records = summary["records"]

        # --- 失败模式诊断（8-25：71.1% 平台化——判「不可达目标子集」还是「姿态整形缺失」）---
        fails = [r for r in records if not r["success"]]
        if fails:
            fp = np.array([r["pos_err"] for r in fails])
            fo = np.array([r["orient_err"] for r in fails])
            pos_bad = fp >= _POS_TOL
            orient_bad = fo >= _ORIENT_TOL
            print(f"\n---- 失败细分（{len(fails)} 个）----", flush=True)
            print(f"失败组 mean pos_err   : {fp.mean()*100:.2f} cm", flush=True)
            print(f"失败组 mean orient_err: {np.degrees(fo.mean()):.2f} °", flush=True)
            print(f"双超(位+姿): {(pos_bad & orient_bad).sum()}"
                  f" | 仅位置超: {(pos_bad & ~orient_bad).sum()}"
                  f" | 仅姿态超: {(~pos_bad & orient_bad).sum()}", flush=True)
            goals = np.array([r["goal"] for r in records])
            ok_arr = np.array([r["success"] for r in records])
            dist = np.linalg.norm(goals, axis=1)
            print(f"目标距基座均值: 成功组 {dist[ok_arr].mean()*100:.1f} cm"
                  f" vs 失败组 {dist[~ok_arr].mean()*100:.1f} cm", flush=True)
            # 目标分箱失败率：失败聚在远半径带 → 几何不可达实锤；均匀分布 → 策略/奖励问题。
            # 区间从 env 实际 ranges 读（单一事实源，采样分布 box/sphere 改动自动跟随）
            rng_cfg = env.unwrapped.command_manager.get_term("target_pose").cfg.ranges
            if getattr(rng_cfg, "mode", "box") == "sphere":
                cen = np.asarray(rng_cfg.center)
                d = goals - cen
                dims = (
                    ("r(m)", np.linalg.norm(d, axis=1),
                     (float(rng_cfg.r[0]), float(rng_cfg.r[1]))),
                    ("el(°)", np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1]))),
                     (float(np.degrees(rng_cfg.elevation[0])),
                      float(np.degrees(rng_cfg.elevation[1])))),
                    ("az(°)", np.degrees(np.arctan2(d[:, 1], d[:, 0])),
                     (float(np.degrees(rng_cfg.azimuth[0])),
                      float(np.degrees(rng_cfg.azimuth[1])))),
                )
            else:
                dims = tuple(
                    (f"{ax}(m)", goals[:, ai],
                     (float(getattr(rng_cfg, ax)[0]), float(getattr(rng_cfg, ax)[1])))
                    for ai, ax in enumerate("xyz")
                )
            for name, vals, (lo, hi) in dims:
                edges = np.linspace(lo, hi, 4)
                idx = np.clip(np.searchsorted(edges[1:-1], vals), 0, 2)
                cells = [f"[{edges[b]:.2f},{edges[b+1]:.2f}):"
                         f"{(1 - ok_arr[idx == b].mean())*100 if (idx == b).any() else float('nan'):.0f}%"
                         f"(n={(idx == b).sum()})" for b in range(3)]
                print(f"  目标{name}三分箱失败率: {'  '.join(cells)}", flush=True)

        # 可视化检验核心 UX：仅 GUI 模式下跑完保持窗口可交互；headless 无窗口，
        # is_running() 永远 True 会无限空转（曾误判为卡死），故 headless 直接跳过。
        # GUI 下点 X → is_running() 翻 False → 循环退出 → __main__ os._exit 硬退
        if not args_cli.headless:
            print("\n[INFO] 评估完成——场景保持可交互，可自由拖动/缩放视角检查；点窗口 X 关闭", flush=True)
            while simulation_app.is_running():
                simulation_app.update()

    run_eval()
    return simulation_app


if __name__ == "__main__":
    simulation_app = main()
    # 本机实证 close() 优雅关闭会挂死（8-25：headless exit=124 被 timeout 杀；GUI 点 X 后
    # 同样卡死在关窗流程 → 窗体冻结、进程僵住，只能命令行杀）。结果在此之前已 flush 落盘，
    # 故直接 os._exit 硬退——进程一死窗口随之消失，点 X 即刻生效。
    os._exit(0)
