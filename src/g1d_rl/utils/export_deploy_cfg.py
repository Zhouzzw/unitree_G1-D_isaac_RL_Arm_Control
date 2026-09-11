# SPDX-License-Identifier: Apache-2.0
"""
部署配置导出（对齐 unitree_rl_lab/utils/export_deploy_cfg.py 的作用）。

从训练好的 env 提取 ONNX/部署侧必须与训练一致的固定契约（第二里程碑 sim2real 链路：
训练 → ONNX → C++/ROS2）。obs 归一化、Δq 增量、到位判据必须训练/部署完全一致，
本函数把这些「训练跑出来的常量」落盘为 json，供 C++ 复刻（避免硬编码漂移）。
"""
from __future__ import annotations

import json
import os

from isaaclab.envs import ManagerBasedRLEnv

# G1D reaching 任务关键常量（与 default_env_cfg / 参考 config.py 对齐）
_DQ_MAX = 0.15
_POS_OBS_SCALE = 0.5
_REACH_POS_TOL = 0.03
_REACH_ORIENT_TOL = 0.0873
_JOINT_ORDER = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
]


def export_deploy_cfg(env: "ManagerBasedRLEnv", log_dir: str) -> str:
    """导出部署契约到 log_dir/deploy_cfg.json，返回路径。

    Args:
        env: 已初始化的环境（含 action/obs manager）。
        log_dir: 训练日志目录（params/ 旁）。
    """
    # 从环境动态取维度（obs 取 policy 组）
    action_dim = env.action_manager.total_action_dim
    obs_dim = env.observation_manager.group_obs_dim["policy"][0]

    cfg = {
        "task": "G1DArm-Reach",
        "policy": {
            "obs_dim": int(obs_dim),
            "action_dim": int(action_dim),
        },
        "control": {
            "control_dt_s": float(env.cfg.sim.dt * env.cfg.decimation),
            "sim_dt_s": float(env.cfg.sim.dt),
            "decimation": int(env.cfg.decimation),
            "dq_max_rad": _DQ_MAX,
        },
        "observation": {
            "pos_obs_scale": _POS_OBS_SCALE,
            "joint_order": _JOINT_ORDER,
        },
        "success": {
            "pos_tol_m": _REACH_POS_TOL,
            "orient_tol_rad": _REACH_ORIENT_TOL,
        },
    }

    path = os.path.join(log_dir, "deploy_cfg.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    return path