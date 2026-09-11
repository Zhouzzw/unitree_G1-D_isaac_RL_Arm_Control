# SPDX-License-Identifier: Apache-2.0
"""G1DArm-Reach obs NaN 诊断（isaaclab.sh -p 拉起 Kit 运行）。

打印 reset 后 obs 各段 + 物理量 + 命令的 NaN/min/max，定位训练 check_nan 报错来源。
用法：./external/IsaacLab/isaaclab.sh -p scripts/diag_obs.py
"""
from __future__ import annotations

import argparse
import os

import torch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="G1DArm-Reach obs NaN 诊断")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402

from g1d_rl.tasks.manipulation.robots.g1d.default_env_cfg import G1DArmReachCfg  # noqa: E402
import g1d_rl.tasks  # noqa: F401,E402


def dump(name, t):
    if not torch.is_tensor(t):
        print(f"  {name}: {type(t)}")
        return
    nan = torch.isnan(t).sum().item()
    inf = torch.isinf(t).sum().item()
    if t.numel() == 0:
        print(f"  {name}: shape={tuple(t.shape)} EMPTY")
        return
    print(f"  {name}: shape={tuple(t.shape)} nan={nan} inf={inf} min={t.min().item():.4g} max={t.max().item():.4g}")


def main():
    env_cfg = G1DArmReachCfg()
    env_cfg.scene.num_envs = 2
    env = gym.make("G1DArm-Reach", cfg=env_cfg)
    env_unw = env.unwrapped
    robot = env_unw.scene["robot"]
    n = env_unw.num_envs
    a = torch.zeros((n, env.action_space.shape[-1]), device=env_unw.device)

    for step in range(6):
        if step == 0:
            obs, _ = env.reset()
        else:
            obs, rew, term, trunc, info = env_unw.step(a)
        print(f"=== step {step} ===")
        if isinstance(obs, dict):
            for k, v in obs.items():
                dump(f"obs.{k}", v)
        # 物理量
        dump("joint_pos", robot.data.joint_pos)
        dump("joint_pos_limits", robot.data.joint_pos_limits)
        dump("soft_joint_pos_limits", robot.data.soft_joint_pos_limits)
        dump("default_joint_pos", robot.data.default_joint_pos)
        dump("joint_vel", robot.data.joint_vel)
        # NaN/爆发定位：逐关节 + 关节力矩（区分接触巨力 vs 驱动巨力）
        if torch.isnan(robot.data.joint_pos).any() or robot.data.joint_vel.abs().max() > 100:
            at = getattr(robot.data, "applied_torque", None)
            for j, name in enumerate(robot.joint_names):
                q = robot.data.joint_pos[:, j].cpu().tolist()
                dq = robot.data.joint_vel[:, j].cpu().tolist()
                tau = at[:, j].cpu().tolist() if at is not None else ["n/a"] * len(q)
                print(f"    [{name}] q={['%.3g' % v for v in q]} dq={['%.3g' % v for v in dq]} tau={tau}")
        ee_idx = robot.body_names.index("left_wrist_yaw_link")
        dump("ee body_pos_w", robot.data.body_pos_w[:, ee_idx])
        dump("ee body_quat_w", robot.data.body_quat_w[:, ee_idx])
        dump("root_pos_w", robot.data.root_pos_w)
        # 命令
        try:
            cmd = env_unw.command_manager.get_term("target_pose").command
            dump("target_pose cmd", cmd)
        except Exception as e:  # noqa: BLE001
            print(f"  cmd 读取失败: {e}")

    env.close()
    simulation_app.close()
    print("[DIAG] DONE")


if __name__ == "__main__":
    main()
