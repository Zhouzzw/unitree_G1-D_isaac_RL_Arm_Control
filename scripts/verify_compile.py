# SPDX-License-Identifier: Apache-2.0
"""G1DArm-Reach 编译验证脚本（isaaclab.sh -p 拉起 Kit 运行）。

三步逐步验证，每步有 clear marker，失败也能定位到具体环节：
  [M1] import g1d_rl.tasks → gym 注册 G1DArm-Reach 触发
  [M2] convert_arm_to_usd.py 生成单臂 USD（若不存在）
  [M3] gym.make G1DArm-Reach（num_envs=2）→ env 实例化 → reset/step 各一次
       打印 obs/action 维度、关节数、关节名、obs 段位。

用法：
    export TERM=xterm
    ./external/IsaacLab/isaaclab.sh -p scripts/verify_compile.py
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="G1DArm-Reach 编译验证")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402

# --------------------------------------------------------------------------
# M1: 任务注册
# --------------------------------------------------------------------------
print("\n[VERIFY][M1] import g1d_rl.tasks ...")
import g1d_rl.tasks  # noqa: F401,E402

ids = [spec.id for spec in gym.registry.values() if "G1D" in spec.id]
print(f"[VERIFY][M1] G1D 注册任务: {ids}")
assert "G1DArm-Reach" in ids, "[M1] FAIL: G1DArm-Reach 未注册"
print("[VERIFY][M1] PASS\n")

# --------------------------------------------------------------------------
# M2: 生成 USD
# --------------------------------------------------------------------------
from g1d_rl.assets.robots.g1d import convert_arm_to_usd  # noqa: E402
from g1d_rl.assets.robots.unitree_g1d import G1D_ARM_USD_PATH  # noqa: E402

usd_abs_path = os.path.abspath(G1D_ARM_USD_PATH)
os.makedirs(os.path.dirname(usd_abs_path), exist_ok=True)
if os.path.exists(usd_abs_path):
    print(f"[VERIFY][M2] USD 已存在，跳过生成: {usd_abs_path}")
else:
    print(f"[VERIFY][M2] 生成 USD: {usd_abs_path}")
    xml = os.path.join(os.path.dirname(convert_arm_to_usd.__file__), "g1_left_arm.xml")
    torso = convert_arm_to_usd.parse_xml(xml)
    convert_arm_to_usd.build_usd(
        torso, usd_abs_path,
        convert_arm_to_usd._KP, convert_arm_to_usd._KD,
    )
print("[VERIFY][M2] PASS\n")

# --------------------------------------------------------------------------
# M3: env 实例化 + step
# --------------------------------------------------------------------------
print("[VERIFY][M3] gym.make G1DArm-Reach (num_envs=2) ...")
from g1d_rl.tasks.manipulation.robots.g1d.default_env_cfg import G1DArmReachCfg  # noqa: E402

env_cfg = G1DArmReachCfg()
env_cfg.scene.num_envs = 2
env = gym.make("G1DArm-Reach", cfg=env_cfg)
obs, _ = env.reset()
print(f"[VERIFY][M3] obs 类型: {type(env.observation_space).__name__}")
if hasattr(env.observation_space, "spaces"):
    for k, sp in env.observation_space.spaces.items():
        print(f"[VERIFY][M3]    obs.{k}: {getattr(sp, 'shape', None)}")
else:
    print(f"[VERIFY][M3] obs space: {env.observation_space.shape}")
print(f"[VERIFY][M3] action space: {env.action_space.shape}")
robot = env.unwrapped.scene["robot"]
print(f"[VERIFY][M3] 关节数: {robot.num_joints}")
print(f"[VERIFY][M3] 关节名: {robot.joint_names}")
print(f"[VERIFY][M3] body 名(末端 5 个): {robot.body_names[-5:]}")
print(f"[VERIFY][M3] is_fixed_base: {robot.is_fixed_base}")
print(f"[VERIFY][M3] 关节限位[:2]: {robot.data.joint_pos_limits[0, :2].cpu().tolist()}")

# step 用 torch action（Isaac 需要 tensor；gym 的 action_space.sample() 返回 numpy）。
# env 为 gym.make 的包裹对象（OrderEnforcing 等），无 num_envs/device，须用 unwrapped：
env_unw = env.unwrapped
act = torch.randn((env_unw.num_envs, env.action_space.shape[-1]), device=env_unw.device)
obs, rew, terminated, truncated, info = env_unw.step(act)
obs_shape = {k: v.shape for k, v in obs.items()} if isinstance(obs, dict) else obs.shape
print(f"[VERIFY][M3] step OK, obs 形状 {obs_shape}, rew 形状 {rew.shape}")
print(f"[VERIFY][M3] terminated: {terminated.cpu().numpy().tolist()}")

# 5 步稳定性：torso 若被 weld 钉住应几乎不动（is_fixed_base 标志复核）
torso_idx = robot.body_names.index("torso_link")
wp0 = robot.data.body_pos_w[:, torso_idx]
for _ in range(5):
    env_unw.step(act)
wp1 = robot.data.body_pos_w[:, torso_idx]
print(f"[VERIFY][M3] torso 5 步位移: {(wp1 - wp0).norm(dim=-1).cpu().numpy().tolist()} m")
print("[VERIFY][M3] PASS\n")

env.close()
simulation_app.close()
print("[VERIFY] ALL PASS")