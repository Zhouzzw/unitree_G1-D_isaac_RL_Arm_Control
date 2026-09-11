# SPDX-License-Identifier: Apache-2.0
"""校验单臂 USD 关节帧：sim 实测 link 世界坐标 vs XML 零位 FK 期望值（headless）。

背景：8-22 现形关节帧 bug（joint prim 缺 localPos0/Rot0 → PhysX FK 把 link 全
塌缩进父级原点，臂嵌躯干）。修复 convert_arm_to_usd.py 后，用本脚本数值对照验收
——比肉眼更硬：torso 应稳在 z=0.837，各 link 世界坐标应≈XML 零位 FK。

用法（isaaclab.sh -p 拉起 Kit）：
    export TERM=xterm PYTHONUNBUFFERED=1
    ./external/IsaacLab/isaaclab.sh -p scripts/check_arm_pose.py
判据：每 link |sim - fk| < TOL（0.05m，含 PD 保持误差/物理沉降）即 PASS。
"""
from __future__ import annotations

import argparse

import numpy as np

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="G1D 臂 FK 数值校验")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from g1d_rl.assets.robots.g1d.convert_arm_to_usd import quat_mul, parse_xml  # noqa: E402

TOL = 0.05  # m


def qconj(q):
    return (q[0], -q[1], -q[2], -q[3])


def qrot(q, v):
    r = quat_mul(quat_mul(q, (0, v[0], v[1], v[2])), qconj(q))
    return r[1], r[2], r[3]


def fk_expected():
    """从参考 XML 算零位（全关节 0）各 link 世界坐标。"""
    import os

    from g1d_rl.assets.robots.g1d import convert_arm_to_usd

    xml = os.path.join(os.path.dirname(convert_arm_to_usd.__file__), "g1_left_arm.xml")
    root = parse_xml(xml)
    out = {}

    def walk(link, pos=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0)):
        p = tuple(pos[i] + qrot(quat, link.pos)[i] for i in range(3))
        q = quat_mul(quat, link.quat)
        out[link.name] = np.array(p, dtype=np.float32)
        for c in link.children:
            walk(c, p, q)

    walk(root)
    return out


def main():
    from g1d_rl.tasks.manipulation.robots.g1d.default_env_cfg import G1DArmReachCfg  # noqa: E402

    env_cfg = G1DArmReachCfg()
    env_cfg.scene.num_envs = 1
    env = gym.make("G1DArm-Reach", cfg=env_cfg)
    env_unw = env.unwrapped
    robot = env_unw.scene["robot"]
    body_names = list(robot.body_names)
    print(f"[FK] body 数: {len(body_names)}")

    env.reset()
    act = torch.zeros((1, env.action_space.shape[-1]), device=env_unw.device)

    def dump(tag):
        q = robot.data.joint_pos[0].cpu().numpy()
        qd = robot.data.joint_vel[0].cpu().numpy()
        tau = robot.data.applied_torque[0].cpu().numpy()
        tgt = robot.data.joint_pos_target[0].cpu().numpy()
        print(f"[FK] {tag} joint_pos=" + ", ".join(f"{v:.3f}" for v in q))
        print(f"[FK] {tag} joint_vel=" + ", ".join(f"{v:.3f}" for v in qd))
        print(f"[FK] {tag} joint_tau=" + ", ".join(f"{v:.2f}" for v in tau))
        print(f"[FK] {tag} pos_target=" + ", ".join(f"{v:.3f}" for v in tgt))

    dump("step0")
    sim_pos0 = robot.data.body_pos_w[0].cpu().numpy()
    for _ in range(10):
        env_unw.step(act)
    dump("step10")
    sim_pos = robot.data.body_pos_w[0].cpu().numpy()  # (num_bodies, 3)
    exp = fk_expected()
    names_order = [n for n in body_names if n in exp]
    print(f"{'link':28} {'sim_world':>22} {'xml_fk':>22} {'|Δ|m':>8}")
    worst = 0.0
    for n in names_order:
        idx = body_names.index(n)
        s = sim_pos[idx]
        e = exp[n]
        d = float(np.linalg.norm(s - e))
        worst = max(worst, d)
        print(f"{n:28} ({s[0]:+.4f},{s[1]:+.4f},{s[2]:+.4f})  "
              f"({e[0]:+.4f},{e[1]:+.4f},{e[2]:+.4f})  {d:.4f}")
    ok = worst < TOL
    print(f"[FK] {'PASS' if ok else 'FAIL'}  worst|Δ|={worst:.4f} m  (TOL={TOL})")
    assert ok, "FK 校验失败：关节帧仍不对（link 位置偏移 > TOL）"

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
