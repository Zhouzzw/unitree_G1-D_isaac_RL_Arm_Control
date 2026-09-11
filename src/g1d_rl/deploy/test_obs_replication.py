# SPDX-License-Identifier: Apache-2.0
"""部署 obs 组拼 vs 训练环境一致性验证（sim2real 链路守门员）。

对活环境（Isaac headless）逐步校验三件事：
    1. 契约常量：USD 关节限位 == deploy_contract.Q_LOW/Q_HIGH（限位漂移=q_norm 全错）
    2. obs 组拼：deploy_contract.compose_obs（部署公式）逐位 ==
       env.observation_manager 输出 obs["policy"]（训练真值）
    3. 动作语义：clip(current_q + DQ_MAX*act) == JointDeltaPositionAction.processed_actions

老项目同款测试思想（test_obs_replication.py）：部署侧常量/公式是手抄的，
必须用训练环境当「标准答案」定期对表——任何一侧改动漂移当场红。

用法:
    conda activate env_isaaclab
    python src/g1d_rl/deploy/test_obs_replication.py --headless --steps 300
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from isaaclab.app import AppLauncher

import deploy_contract as dc

# 解析 --headless 等 AppLauncher 参数后启动
parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=300, help="随机动作步数")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


def main():
    import gymnasium as gym

    import g1d_rl.tasks  # noqa: F401  App 启动后注册任务
    from g1d_rl.tasks.manipulation.robots.g1d.default_env_cfg import G1DArmPlayEnvCfg

    print("[1/4] 创建环境（G1DArm-Reach 回放配置 x4 envs）...", flush=True)
    env_cfg = G1DArmPlayEnvCfg()
    env_cfg.scene.num_envs = 4
    env = gym.make("G1DArm-Reach", cfg=env_cfg)
    robot = env.unwrapped.scene["robot"]
    joint_ids, _ = robot.find_joints(dc.JOINT_NAMES)
    ee_idx = robot.body_names.index(dc.EE_FRAME)

    # --- 校验 1：契约限位 vs USD 实际限位 ---
    print("[2/4] 契约常量校验（关节限位）...", flush=True)
    limits = robot.data.joint_pos_limits[:, joint_ids].cpu().numpy()  # (n, 7, 2)
    lo_err = np.abs(limits[:, :, 0] - dc.Q_LOW).max()
    hi_err = np.abs(limits[:, :, 1] - dc.Q_HIGH).max()
    print(f"      限位误差 low={lo_err:.2e} high={hi_err:.2e} (容差 2e-3)", flush=True)
    ok = lo_err < 2e-3 and hi_err < 2e-3

    # --- 随机滚动 + 逐步对表 ---
    print(f"[3/4] obs 组拼/动作语义对表 ({args_cli.steps} 步)...", flush=True)
    obs, _ = env.reset()
    max_obs_err = 0.0
    max_act_err = 0.0
    action_term = env.unwrapped.action_manager.get_term("joint_delta_pos")
    rng = np.random.default_rng(0)
    for step in range(args_cli.steps):
        act = torch.tensor(rng.uniform(-1, 1, (env.unwrapped.num_envs, dc.ACT_DIM)),
                           dtype=torch.float32, device=env.unwrapped.device)
        # 动作语义对表：process 后的期望值（部署公式）vs 实际 processed_actions
        with torch.inference_mode():
            current_q = robot.data.joint_pos[:, joint_ids]
            expected_target = torch.clamp(
                current_q + dc.DQ_MAX * act,
                min=torch.as_tensor(dc.Q_LOW, device=current_q.device),
                max=torch.as_tensor(dc.Q_HIGH, device=current_q.device),
            )
            obs, _, _, _, _ = env.step(act)  # 裸 ManagerBasedRLEnv 返回 5 元组 (obs, rew, term, trunc, extras)
        max_act_err = max(max_act_err, float(
            (expected_target - action_term.processed_actions).abs().max()))

        # obs 组拼对表：部署公式（从原始状态手组）vs 训练观测张量
        cmd = env.unwrapped.command_manager.get_term("target_pose").command.cpu().numpy()
        q = robot.data.joint_pos[:, joint_ids].cpu().numpy()
        dq = robot.data.joint_vel[:, joint_ids].cpu().numpy()
        ee_pos = ((robot.data.body_pos_w[:, ee_idx]
                   - robot.data.root_pos_w)).cpu().numpy()
        ee_quat = robot.data.body_quat_w[:, ee_idx].cpu().numpy()
        obs_train = obs["policy"].cpu().numpy()
        for i in range(obs_train.shape[0]):
            obs_deploy = dc.compose_obs(q[i], dq[i], ee_pos[i], ee_quat[i],
                                        cmd[i, :3], cmd[i, 3:7])
            max_obs_err = max(max_obs_err, float(np.abs(obs_deploy - obs_train[i]).max()))

    print(f"      obs 最大差 = {max_obs_err:.2e} (容差 1e-4)", flush=True)
    print(f"      动作目标最大差 = {max_act_err:.2e} (容差 1e-5)", flush=True)
    ok = ok and max_obs_err < 1e-4 and max_act_err < 1e-5

    # --- 汇总 ---
    print("[4/4] 结论:", flush=True)
    print(f"  契约限位:      {'PASS' if lo_err < 2e-3 and hi_err < 2e-3 else 'FAIL'}", flush=True)
    print(f"  obs 组拼一致:  {'PASS' if max_obs_err < 1e-4 else 'FAIL'}", flush=True)
    print(f"  动作语义一致:  {'PASS' if max_act_err < 1e-5 else 'FAIL'}", flush=True)
    env.close()
    if not ok:
        print("\n✗ 部署契约与训练环境不一致——禁止部署，先对表！", flush=True)
        return False
    print("\n✓✓ 部署组拼与训练环境逐位一致（限位/obs/动作语义全绿）", flush=True)
    return True


if __name__ == "__main__":
    import traceback

    ok = False
    try:
        ok = main()
    except Exception:
        # 先显式打栈再硬退——finally 里直接 os._exit 会吞掉异常栈（本次实测踩中）
        traceback.print_exc()
        ok = False
    finally:
        # 本机 close() 实证挂死（8-25 定案），结果已 flush，硬退保平安
        os._exit(0 if ok else 1)
