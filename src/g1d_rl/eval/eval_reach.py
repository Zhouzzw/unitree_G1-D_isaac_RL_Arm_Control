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
    # 或指定 checkpoint：--checkpoint logs/rsl_rl/G1DArm-Reach/run/model_5000.pt
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import torch

import gymnasium as gym

from isaaclab.app import AppLauncher

# 到位容差（与 default_env_cfg / 参考 config.py 对齐）
_POS_TOL = 0.03
_ORIENT_TOL = 0.0873  # ~5°
_OBS_SCALE = 0.5

# obs 段位（观测组件定义顺序即段位）
_SL = {"ee_pos": slice(14, 17), "ee_quat": slice(17, 21),
       "goal_pos": slice(21, 24), "goal_quat": slice(24, 28)}


def _quat_angle(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """四元数最短旋转角 (rad)，批量 (N,4)。"""
    dot = np.clip(np.abs(np.einsum("ij,ij->i", q1, q2)), 0.0, 1.0)
    return 2.0 * np.arccos(dot)


def main():
    parser = argparse.ArgumentParser(description="Eval G1DArm-Reach trained policy.")
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--num_episodes", type=int, default=200, help="评估的 episode 总数（跨所有 env）")
    parser.add_argument("--task", type=str, default="G1DArm-Reach")
    parser.add_argument("--checkpoint", type=str, default=None, help="显式 checkpoint；缺省取最新")
    AppLauncher.add_app_launcher_args(parser)
    args_cli = parser.parse_args()
    args_cli.enable_cameras = False

    app_launcher = AppLauncher(args_cli)
    simulation_app = app_launcher.app

    import g1d_rl.tasks  # noqa: F401  App 启动后注册任务
    from rsl_rl.runners import OnPolicyRunner
    from isaaclab.envs import ManagerBasedRLEnvCfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils.hydra import hydra_task_config

    @hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    def _make(env_cfg: ManagerBasedRLEnvCfg, agent_cfg):
        return env_cfg, agent_cfg

    env_cfg, agent_cfg = _make()
    env_cfg.scene.num_envs = args_cli.num_envs
    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=True)

    # 定位 checkpoint
    if args_cli.checkpoint:
        ckpt = args_cli.checkpoint
    else:
        runs = sorted(glob.glob("logs/rsl_rl/G1DArm-Reach/*/"))
        if not runs:
            print("[Error] 未找到 logs/rsl_rl/G1DArm-Reach/*/，请先训练或 --checkpoint 指定")
            return
        models = sorted(glob.glob(os.path.join(runs[-1], "model_*.pt")))
        ckpt = models[-1]
    print(f"[INFO] Checkpoint: {ckpt}")

    device = agent_cfg.device
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=".", device=device)
    runner.load(os.path.abspath(ckpt))

    # --- 评估循环，从 obs 解包精确指标 ---
    obs, _ = env.reset()
    obs = obs.to(device=device)
    n_env = env.num_envs if hasattr(env, "num_envs") else env.unwrapped.num_envs

    # 每 env 追踪：本 episode 是否已达成（首次）
    first_hit = np.zeros(n_env, dtype=bool)
    records = []  # 每个完成 episode: (success, pos_err@hit/first-hit-or-final, orient_err, hit_step)

    total_episodes = 0
    step_of_ep = np.zeros(n_env, dtype=int)

    while total_episodes < args_cli.num_episodes:
        with torch.no_grad():
            actions = runner.alg.act(obs, deterministic=True)
        obs, reward, dones, infos = env.step(actions)
        obs = obs.to(device=device)
        obs_np = obs.cpu().numpy()

        # 解包末端/目标位姿
        ee_pos = obs_np[:, _SL["ee_pos"]] * _OBS_SCALE
        goal_pos = obs_np[:, _SL["goal_pos"]] * _OBS_SCALE
        ee_q = obs_np[:, _SL["ee_quat"]]
        goal_q = obs_np[:, _SL["goal_quat"]]
        pos_err = np.linalg.norm(ee_pos - goal_pos, axis=1)
        orient_err = _quat_angle(ee_q, goal_q)
        hit = (pos_err < _POS_TOL) & (orient_err < _ORIENT_TOL)

        # 首次命中记录
        newly = hit & (~first_hit)
        for i in np.where(newly)[0]:
            records.append({
                "success": True, "pos_err": float(pos_err[i]),
                "orient_err": float(orient_err[i]), "hit_step": int(step_of_ep[i]),
            })
            first_hit[i] = True

        step_of_ep += 1

        # 处理 episode 结束（time_out）
        done_ids = np.where(dones.cpu().numpy())[0]
        for i in done_ids:
            total_episodes += 1
            if not first_hit[i]:
                records.append({
                    "success": False, "pos_err": float(pos_err[i]),
                    "orient_err": float(orient_err[i]), "hit_step": int(step_of_ep[i]),
                })
            first_hit[i] = False
            step_of_ep[i] = 0

    # --- 汇总验收指标 ---
    ok = sum(r["success"] for r in records)
    n = len(records)
    succ_rate = ok / n if n else 0.0
    avg_pos = np.mean([r["pos_err"] for r in records])
    avg_orient = np.mean([r["orient_err"] for r in records])
    hits = [r["hit_step"] for r in records if r["success"]]
    avg_hit_step = np.mean(hits) if hits else float("nan")

    print(f"\n================  G1DArm-Reach 评估  ================")
    print(f"episodes : {n}")
    print(f"首次成功率: {succ_rate*100:.1f} %   (验收 ≥90%)")
    print(f"mean pos_err   : {avg_pos*100:.2f} cm   (容差 3cm)")
    print(f"mean orient_err: {np.degrees(avg_orient):.2f} °    (容差 5°)")
    print(f"mean 到位步数  : {avg_hit_step:.1f} 步 @20ms")
    print(f"成功率{'达成 ✅' if succ_rate >= 0.9 else '未达成 ❌'}")


if __name__ == "__main__":
    main()