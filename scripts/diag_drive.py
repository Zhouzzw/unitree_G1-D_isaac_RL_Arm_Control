# SPDX-License-Identifier: Apache-2.0
"""逐帧诊断：隐式驱动的 pos_target 漂移来源（headless）。

现象：check_arm_pose 显示零 action 下 elbow 甩到 0.876 rad，pos_target 漂到 0.699，
说明目标不是恒定 0——本脚本逐帧打 joint_pos / pos_target / applied_torque 定位
漂移发生在 reset 后第几步、是否随关节位形跟踪（=保持机制）还是外力。

用法：
    export TERM=xterm PYTHONUNBUFFERED=1
    ./external/IsaacLab/isaaclab.sh -p scripts/diag_drive.py
"""
from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="G1D 驱动目标漂移诊断")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402


def main():
    from g1d_rl.tasks.manipulation.robots.g1d.default_env_cfg import G1DArmReachCfg  # noqa: E402

    env_cfg = G1DArmReachCfg()
    env_cfg.scene.num_envs = 1
    env_cfg.sim.gravity = (0.0, 0.0, 0.0)  # 实验 C：关重力，隔离驱动 vs 外力
    env = gym.make("G1DArm-Reach", cfg=env_cfg)
    env_unw = env.unwrapped
    robot = env_unw.scene["robot"]
    env.reset()
    idx_elbow = robot.joint_names.index("left_elbow_joint")
    idx_shp = robot.joint_names.index("left_shoulder_pitch_joint")
    # 运行时 PhysX 实际生效的刚度/阻尼/限位
    ks = robot.data.joint_stiffness[0].cpu().numpy()
    kd = robot.data.joint_damping[0].cpu().numpy()
    el = robot.data.joint_effort_limits[0].cpu().numpy()
    print(f"[DIAG] runtime stiffness={ks}")
    print(f"[DIAG] runtime damping  ={kd}")
    print(f"[DIAG] runtime effort_lim={el}")

    act = torch.zeros((1, env.action_space.shape[-1]), device=env_unw.device)
    # 实验 A：默认 delta 动作（目标=当前位置保持）
    print(f"{'step':>4} {'elbow_pos':>10} {'elbow_tgt':>10} {'elbow_tau':>10} {'sh_p_pos':>10} {'sh_p_tau':>10}")
    for i in range(8):
        q = robot.data.joint_pos[0, idx_elbow].item()
        t = robot.data.joint_pos_target[0, idx_elbow].item()
        tau = robot.data.applied_torque[0, idx_elbow].item()
        qs = robot.data.joint_pos[0, idx_shp].item()
        ts = robot.data.applied_torque[0, idx_shp].item()
        print(f"{i:>4} {q:>10.4f} {t:>10.4f} {tau:>10.2f} {qs:>10.4f} {ts:>10.2f}")
        env_unw.step(act)
    print("[DIAG] --- 实验 C：重力=0，绕过 action manager，直接写目标 elbow=0.5 ---")
    robot.set_joint_position_target(torch.tensor([[0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0]], device=env_unw.device))
    for i in range(12):
        robot.write_data_to_sim()
        env_unw.sim.step()
        env_unw.scene.update(env_cfg.sim.dt)
        q = robot.data.joint_pos[0, idx_elbow].item()
        v = robot.data.joint_vel[0, idx_elbow].item()
        # 求解器真实驱动力（无 get_dof_forces，正确名是 get_dof_actuation_forces）
        act_f = robot.root_physx_view.get_dof_actuation_forces().cpu().numpy()[0, idx_elbow]
        # 驱动性能包络 [speed_effort_gradient, max_actuator_velocity, velocity_resistance]
        # 若 max_actuator_velocity=0 → 速度被锁死 → 驱动失效假象
        dmp = robot.root_physx_view.get_dof_drive_model_properties().cpu().numpy().reshape(-1, 7, 3)[0, idx_elbow]
        tgt_sim = robot.root_physx_view.get_dof_position_targets().cpu().numpy()[0, idx_elbow]
        print(f"{i:>4} pos={q:>10.4f} vel={v:>10.3f}"
              f"  solver_tau={act_f:>7.2f}  tgt_physx={tgt_sim:>8.4f}"
              f"  drive_model=[{dmp[0]:.3g},{dmp[1]:.3g},{dmp[2]:.3g}]")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
