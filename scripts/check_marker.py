# SPDX-License-Identifier: Apache-2.0
"""诊断/验证用（非生产）：校验目标红球 world 位姿 == 采样命令目标 world 位姿。

8-25 修复 GUI 红球钉死 bug 的反馈回路：
    红球（/Visuals/Command/goal_pose_*）应每帧摆到 root_pos + 命令(root 相对) pos。
    |实际 - 期望| > 1cm → 修复失效（red）；否则通过（green）。
headless 跑（免窗口）：
    isaaclab.sh -p scripts/check_marker.py --headless --num_envs 4
"""
import argparse
import sys

import numpy as np

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=4)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
args_cli.enable_cameras = False

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import omni.usd  # noqa: E402  Kit 启动后可用
import gymnasium as gym  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

import g1d_rl.tasks  # noqa: F401,E402  App 启动后注册任务
from g1d_rl.tasks.manipulation.robots.g1d.default_env_cfg import G1DArmReachCfg  # noqa: E402

POS_TOL = 0.01  # 1cm


def main():
    env_cfg = G1DArmReachCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env = gym.make("G1DArm-Reach", cfg=env_cfg)
    env.reset()
    # 泵几个 app 事件，让 CommandTerm 的 post-update 回调写入红球位姿
    for _ in range(5):
        simulation_app.update()
    env = env.unwrapped  # 剥掉 gymnasium 包装器（OrderEnforcing 等）访问原生属性
    robot = env.scene["robot"]
    term = env.command_manager.get_term("target_pose")
    cmd = term.command
    expected_pos = robot.data.root_pos_w + cmd[:, :3]  # root_quat≈identity（fix-base 正立）

    stage = omni.usd.get_context().get_stage()
    goal_prim = stage.GetPrimAtPath("/Visuals/Command/goal_pose")
    if not goal_prim.IsValid():
        print("[FAIL] /Visuals/Command/goal_pose prim 不存在（debug_vis 未生效）", flush=True)
        env.close()
        simulation_app.close()
        sys.exit(1)

    actual_pos = []
    # VisualizationMarkers 用 PointInstancer：实例位置在 positions 属性（instancer 位于世界原点 → 世界系）
    pi = UsdGeom.PointInstancer(goal_prim)
    if pi.GetPositionsAttr().IsValid():
        positions = pi.GetPositionsAttr().Get()
        actual_pos = np.array(positions, dtype=float) if positions else np.zeros((0, 3))
    else:
        # 兜底：遍历 Xformable 子孙 prim
        def _collect(prim):
            for child in prim.GetChildren():
                if UsdGeom.Xformable(child):
                    xf = UsdGeom.Xformable(child).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                    actual_pos.append([xf[0][3], xf[1][3], xf[2][3]])
                _collect(child)

        _collect(goal_prim)
        actual_pos = np.array(actual_pos) if actual_pos else np.zeros((0, 3))
    if len(actual_pos) < args_cli.num_envs:
        print(f"[FAIL] 红球实例 {len(actual_pos)} < num_envs {args_cli.num_envs}（实例未生成？）", flush=True)
        env.close()
        simulation_app.close()
        sys.exit(1)
    actual_pos = np.array(actual_pos[: args_cli.num_envs])

    err = np.linalg.norm(actual_pos - expected_pos.cpu().numpy(), axis=1)
    print(f"红球 vs 目标期望误差: {np.round(err*100, 2)} cm (tol {POS_TOL*100:.0f}cm)", flush=True)
    ok = bool((err < POS_TOL).all())
    print(f"[{'PASS' if ok else 'FAIL'}] 红球是否钉在采样目标上", flush=True)
    env.close()
    simulation_app.close()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
