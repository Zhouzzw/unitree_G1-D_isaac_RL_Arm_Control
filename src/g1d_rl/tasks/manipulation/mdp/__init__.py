# SPDX-License-Identifier: Apache-2.0
"""
mdp (Markov Decision Process) 组件：动作 / 观测 / 奖励 / 终止 / 事件 / 命令。

参照 unitree_rl_lab 的 tasks/locomotion/mdp。本域为自建 reaching，函数都在本域定义
（不依赖 isaaclab.envs.mdp 全套），仅 time_out 复用官方。
"""
from .actions import (  # noqa: F401
    DelayedJointDeltaPositionAction,
    DelayedJointDeltaPositionActionCfg,
    JointDeltaPositionAction,
    JointDeltaPositionActionCfg,
)
from .commands import (  # noqa: F401
    FollowStage,
    ReachGoalRanges,
    TargetPoseCommand,
    TargetPoseCommandCfg,
    default_follow_curriculum,
)
from .events import (  # noqa: F401
    GatedRandomizeActuatorGains,
    GatedRandomizeJointParameters,
    GatedRandomizeMass,
    PushJointTorque,
    apply_external_force_torque,
    hold_joint_state,
    reset_arm_joints,
    zero_joint_effort,
)
from .observations import (  # noqa: F401
    ee_pos_torso,
    ee_quat,
    goal_pos,
    goal_quat,
    joint_pos_norm,
    joint_vel,
    quat_shortest_angle,
)
from .rewards import (  # noqa: F401
    action_l2,
    action_rate_l2,
    ee_orient_err,
    ee_pos_err,
    joint_out_of_bound,
    near_bonus,
    path_penalty,
    reach_orient_l2,
    reach_pos_l2,
    success,
    success_bonus,
)
from .terminations import time_out  # noqa: F401