# RL 开源知识库 — G1D 机械臂 Isaac 训练（调研纪要）

> 调研时间：2026-08-20。目的：为 `/grill-with-docs` 明确需求提供输入。
> 结论速览：**unitree_rl_lab 无 manipulation 任务，需仿照其包结构自建**（骨架已按此搭建）；
> G1D = G1 人形**左臂单臂**（7 DOF + 软手，fix_base），资产取自 unitree 官方 G1 描述。

## 1. 核心结论

### 1.1 任务框架路径（已定）
- **unitree_rl_lab 官方仅含 locomotion（足式）与 mimic 任务，无单臂 manipulation。**
- 因此本项目在 unitree_rl_lab 的 Isaac Lab 包结构基础上**自建 `tasks/manipulation/`**（骨架已搭好），
  复用其 ManagerBasedRLEnv 组织方式 + rsl_rl PPO 训练链路 + assets/robots 资产模式。
- 训练入口需**自建**：官方 `scripts/rsl_rl/train.py` 的 task 过滤黑名单为 `"Unitree" in task_spec.id`，
  无法发现 `G1DArm-*` 任务（**不改 external 官方脚本**；入口自建 `src/g1d_rl/train/train.py`，2026-08-22 已打通冒烟）。

### 1.2 机器人定义（已从参考项目确认）
G1D 机械臂 = G1 人形机器人的**左臂**，作为单臂固定在 torso 上（`fix_base`），共 **7 自由度**：

| # | 关节 | 参考范围 (rad) | 说明 |
|---|------|---------------|------|
| 1 | `left_shoulder_pitch` | -3.09 ~ 2.67 | 参考 PD: kp=200 kv=5 |
| 2 | `left_shoulder_roll`  | -1.59 ~ 2.25 | kp=200 kv=5 |
| 3 | `left_shoulder_yaw`   | -2.62 ~ 2.62 | kp=80  kv=3 |
| 4 | `left_elbow`          | -1.05 ~ 2.09 | kp=120 kv=3 |
| 5 | `left_wrist_roll`     | -1.97 ~ 1.97 | kp=40  kv=1.5 |
| 6 | `left_wrist_pitch`    | -1.61 ~ 1.61 | kp=40  kv=1.5 |
| 7 | `left_wrist_yaw`      | -1.61 ~ 1.61 | kp=40  kv=1.5 |

- 末端带灵巧手（`left_rubber_hand`，参考项目中为软手 mesh）。
- 参考项目（mujoco）任务为 **reaching（含末端朝向）**；策略曾为达成大朝向目标调整 wrist_yaw。
- 参考 PD 参数可作为 Isaac 隐式执行器（stiffness/damping）初始值。

### 1.3 资产来源（三选一，待 grill 确认）
| 方式 | 来源 | 说明 |
|------|------|------|
| A. URDF（推荐，IsaacSim≥5.0） | `unitreerobotics/unitree_ros` → `robots/g1_description/`（`g1_29dof_with_hand_rev_1_0.urdf`） | 需裁剪出左臂链 + 固定 base |
| B. USD | `unitreerobotics/unitree_model`（HuggingFace） | 需保留目录结构，配 `UNITREE_MODEL_DIR` |
| C. 复用参考项目 mesh | `G1D_Arm_RL_ws/src/envs/assets/`（STL + g1_left_arm.xml） | 转为 URDF 或直接 UsdFileCfg，工作量最大 |

> 参考项目已有现成的 `g1_left_arm.xml`（mujoco 格式）+ STL meshes，
> 可作为 Isaac 资产的基础素材；但 Isaac 侧推荐 URDF（unitree_ros）以保证纹理/坐标系规范。
> **注意：Isaac 需要"全关节树"或明确的固定关节，G1 全身 29 DOF 需裁剪为左臂 7 DOF 链。**

## 2. 可参考的现成实现

### 2.1 单臂 manipulation 结构模板（obs/reward/action 参考）
| 参考 | 说明 | 可借鉴点 |
|------|------|---------|
| **Isaac Lab 官方 `Isaac-Lift-Cube-Franka-v0` 等** | 官方自带 franka 7 DOF（与 G1 左臂同为 7 DOF），manager-based | 动作空间（关节位置增量）、观测组（joint_pos/vel + 目标位姿）、奖励结构（位姿跟踪/逼近）、事件（重置/域随机化） |
| **`tommywu052/isaaclab_workshop`** | UR 单臂 reach 教学项目 | 结构几乎与我们骨架一致：`tasks/manager_based/reach/` = `__init__.py`(注册) + `reach_env_cfg.py` + `ur_gripper.py` + `mdp/rewards.py` + `agents/`；用 skrl（我们改用 rsl_rl） |
| **参考项目 `G1D_Arm_RL_ws`** | mujoco 单臂 reaching（含朝向） | reward 构成、目标采样、评估指标（reach_metrics.py）可平移为 Isaac 版 |

### 2.2 框架/资产相关仓库
- `unitreerobotics/unitree_rl_lab` — 本项目基础框架（已 clone 到 external/）
- `unitreerobotics/unitree_sim_isaaclab` — 官方 Isaac 仿真仓库（G1 资产/场景，可参考）
- `unitreerobotics/unitree_model` — HuggingFace USD 资产
- `unitreerobotics/unitree_ros` / `unitree_ros2` — URDF + ROS2 控制
- `isri-aist/g1_description` — 第三方 G1 URDF（含单独手臂定义）
- `isaac-sim/IsaacGymEnvs` — 旧版 IsaacGym 环境（rl_examples 可参考 reach）

## 3. 待 grill 明确的设计问题（调研发现的关键决策点）

1. **任务范围**：纯 reaching（末端位置+朝向）？还是要抓取（含软手/灵巧手接触）？
2. **动作空间**：关节位置增量（Δq，参考 franka）vs 绝对角度 vs 任务空间（末端速度）？
3. **观测组成**：末端世界位姿/目标相对位姿如何给；是否含灵巧手状态、接触力？
4. **目标采样**：随机采样范围（参考项目有 reaching 目标分布可参考）？
5. **GPU 约束**：RTX 4060 Ti 8GB 显存 → `num_envs` 上限评估（4096 可能过大，需压测）；
   franka 类单臂 env 通常 2048~4096 可行，但 8GB 需留意。
6. **资产格式**：URDF（unitree_ros）vs USD（unitree_model）vs 复用参考项目 mesh。
7. **部署链路**：Isaac 训练 → ONNX 导出 → ROS2 节点（参考项目已有 export_onnx.py + rl_policy_node 模式）。
8. **训练入口**：自建 train.py 支持 `G1DArm-*` 任务（放 scripts/ 或 src/g1d_rl/train/）。

## 4. 环境安装要点（已记录于 CLAUDE.md / unitree_rl_lab README）

- Isaac Lab 官方安装指南（IsaacSim 5.x + IsaacLab 2.3.x，conda env_isaaclab）
- `./unitree_rl_lab.sh -i` 编辑安装（pip install -e source/unitree_rl_lab）
- 资产配 `UNITREE_ROS_DIR` / `UNITREE_MODEL_DIR`（source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree.py）
- ⚠️ 本机暂无 isaaclab 安装、无 conda env，需先装 Isaac Lab（RTX 4060 Ti 8GB）
