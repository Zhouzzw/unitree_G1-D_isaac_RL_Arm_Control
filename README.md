# 宇树 G1-D 机械臂 Isaac RL 到位控制

[![RL](https://img.shields.io/badge/RL-Isaac%20Lab%20%2F%20rsl_rl-blue)](https://isaac-sim.github.io/IsaacLab/)
[![Python](https://img.shields.io/badge/Python-3.11-green)](https://www.python.org/)
[![Policy](https://img.shields.io/badge/Policy-ONNX%20%E2%86%92%20%E6%8E%A8%E7%90%86-orange)]()
[![Hardware](https://img.shields.io/badge/Hardware-Unitree%20G1--D-red)](https://www.unitree.com/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue)](./LICENSE)


宇树 G1-D 人形机器人机械臂 **端到端强化学习到位控制** 工程：在 Isaac Lab 中用 rsl_rl PPO 训练 reaching 策略（GPU 物理引擎），导出 ONNX 后部署到机载 NX 真机，策略**直接输出关节增量**控制机械臂到位——**不依赖 OMPL / IK 传统运动规划**。应用于高速收费站闸机场景——机器人完成闸机卡片与车内用户的传递与拿取。

> 🚨 **与参考项目 `G1_D_Arm_tesseract_ws`（Tesseract IK + OMPL 路线）的接口差异**：其 TCP 参考点是**夹爪基座** `left_dex1_1_base_link`；本项目末端参考点为**腕部** `left_wrist_yaw_link`，目标位姿坐标系与朝向约定不同——本项目契约见下文「通信接口摘要」。

---

## 最近里程碑

- **【2026-09-11】** `/arm_move` action **真实到位判定** + NX 真机复验通过 —— TF 真实位姿判定（位置<3cm 且姿态<5° 连续 3 拍，容差从 `deploy_contract` 注入）+ 执行超时 code=3；NX 真机 send_goal → result=0 实锤到位判据
- **【2026-09-02】** 常量持位回退 + `/arm_move` Action 兼容接口真机跑通 —— 持位实现调整为常量持位版并部署 NX；`/arm_move` action 真机可用（到位判定见 09-11）
- **【2026-08-29】** 新基线模型 NX 真机部署验证通过 —— 云端 50k 训练 best 模型（iter 49600）导出 ONNX 上真机验证**效果好**；部署物（onnx + 契约三脚本 + smoke 脚本）MD5 全校验
- **【2026-08-29】** 云端 50k 全量训练完成 + eval 新基线 —— **到位率 90.9% ≥ 90% 验收线**，课程 + 域随机化全程推进零 NaN

---

## 核心功能

1. **GPU 并行端到端训练** — Isaac Lab + rsl_rl PPO，任务 `G1DArm-Reach`（单臂 reaching），4090 上 4096 envs 并行，5 阶段步数驱动课程 + DR 全家桶（ADR 0004）
2. **球域目标采样** — 目标按「以 shoulder_pitch 为心、半径 0.11~0.37 m × 仰角 ±60° × 方位角 −30°~+100°」厚壳球域采样/过滤（ADR 0003），训练 = 部署同一只球
3. **ONNX 导出一键部署** — best 模型 → ONNX（PyTorch 一致性 ~5e-5），部署契约（球域/观测/话题）单一来源 `deploy_contract.py`，杜绝 sim2real 口径漂移
4. **NX 真机直接控制** — onnxruntime 推理 50Hz 输出 7 维 Δq → Unitree SDK2 DDS 下发电机；策略直接输出关节增量
5. **sim / real 双模式 + 安全层** — 目标球域过滤 + 关节硬限幅 + 命令限速（默认 3.0 rad/s）；停止走软停缓降失能，**不坠落**
6. **Action 兼容接口** — `/arm_move` action 兼容上层既有调用习惯（内部转发 RL 链）；到位 = TF 真实位姿连续 3 拍命中（位置<3cm 且姿态<5°），真机验证通过

---

## 技术路线

**上层只需下发一个 torso 系目标位姿，其余全部由 RL 策略完成**：

```mermaid
flowchart TD
    A["🎯 上层 / 视觉端<br/>下发目标位姿（torso 系，frame_id=torso_link）"] --> B["🧠 rl_policy_node（NX, onnxruntime）<br/>28 维观测组拼 → ONNX 推理 → 7 维 Δq（50Hz）"]
    B --> C["🦾 robot_interface_node（NX, C++）<br/>安全校验 + 限速 + 插值 + 软停"]
    C --> D["🔌 DDS rt/lowcmd<br/>Unitree SDK2（35 关节拼帧）"]
    D --> E["🚀 G1-D 真机电机"]
    E --> F["✅ /joint_states 反馈<br/>到位判定：pos < 3cm 且 orient < 5°"]

    G["🧪 训练（开发机 / 云端）<br/>Isaac Lab · G1DArm-Reach · rsl_rl PPO<br/>512~4096 envs × 50k iter"] --> H["⏏️ policy_export.py<br/>model_best.pt → g1d_arm_reach_policy.onnx"]
    H -. 离线导出 .-> B

    classDef nodeStyle fill:#1e293b,stroke:#38bdf8,stroke-width:2px,color:#f8fafc,rx:10,ry:10
    class A,B,C,D,E,F,G,H nodeStyle
```

---

## 快速开始

> 📘 全新环境？先走 [依赖编译指南](docs/依赖编译指南.md)（从零构建：训练侧 IsaacLab / 云 4090 / 部署侧 ROS2 三条工具链）。
>
> ⚠️ **环境两套**：训练/评估在开发机（conda `env_isaaclab`，Python 3.11）；真机部署在 NX（Foxy，`-DG1_REAL_ROBOT=ON` 编译）。二者独立，勿混。

### 🧪 训练 / 评估 / 部署（开发机）

```bash
# ① 激活环境
conda activate env_isaaclab
pip install -e src                    # 安装 g1d_rl 训练包（Isaac Lab 任务注册）

# ② 列出可用任务
bash scripts/train.sh --list

# ③ 训练（headless；本地 8GB 显存 ≤512 envs，云端 4090 可 2048~4096）
bash scripts/train.sh --task G1DArm-Reach --num_envs 512 --max_iterations 50000

# ④ 达标评估（勿与训练并发，双 Kit 抢内存会卡）
bash scripts/play.sh --headless --num_episodes 200                     # 到位率评估
python src/g1d_rl/eval/eval_reach.py --task G1DArm-Reach \
  --num_episodes 200                                                    # 详细 eval（误差分箱）

# ⑤ ONNX 导出（部署物，见 src/g1d_rl/deploy/policy_export.py）
python src/g1d_rl/deploy/policy_export.py

# ── 一键部署（本地处理 + rsync + NX real 编译全自动）────
bash scripts/deploy_to_nx.sh

```

### 🦾 NX 真机测试（生产）

```bash
# ── NX 端 ──
ssh g1-robot
conda deactivate                                                   # 防 conda py3.13 抢 python3
source ~/qs_arm_vision/src/G1D_Arm_isaac_RL_ws/install/setup.bash  # 嵌套工作区 install
ros2 launch g1_arm_controller_rl real_robot.launch.py robot_mode:=real

# ① 调用topic发布手臂home位（建议做！上电后手臂下垂奇异，直接发远目标轨迹质量差）
ros2 topic pub --once /target_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: torso_link}, \
   pose: {position: {x: 0.25, y: 0.15, z: 0.05}, \
   orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}}}"
   
# ② 调用action控制手臂 到位后发实际工作目标（单位四元数 = 手指朝前）
ros2 action send_goal /arm_move g1_arm_controller_rl/action/ArmMove \  
  "{target_pose: {header: {frame_id: torso_link}, \
    pose: {position: {x: 0.25, y: 0.15, z: 0.05}, \
    orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}}}}"
```

> 📖 **消息接口 / 完整工作流 / 外部调用协议 / 已知问题见功能包 README 第 4、8、15 章**（见下文文档导航）。

---

## 环境依赖与硬件清单

### 双平台

| 项目 | 开发机（训练/评估） | 机器人机载 NX（部署） |
|------|---------------------|----------------------|
| OS | Ubuntu 22.04 | Ubuntu 20.04 (JetPack) |
| 架构 | x86_64 | aarch64（Jetson Orin NX） |
| ROS2 | Humble | Foxy |
| 物理引擎 / RL | Isaac Sim 5.1.0.0 + Isaac Lab 0.54.4 + rsl_rl 5.0.1 | —（只跑 ONNX 推理） |
| Python | 3.11（conda `env_isaaclab`） | 3.8（系统，launch 绝对路径直启） |
| 推理运行时 | torch（训练） | onnxruntime（aarch64） |
| Graming GPU | RTX 4060 Ti 8GB（本地）/ RTX 4090 24GB（云端算力自由平台） | — |
| Unitree SDK2 | — | 必须（`~/unitree_sdk2`） |
| RMW | CycloneDDS | 同左 |

### 机器人硬件

| 组件 | 型号 | 说明 |
|------|------|------|
| 机器人 | 宇树 G1-D 人形 | 双臂各 7-DOF + 腰部 + AGV 底盘；本工程控制**左臂 7 关节**（shoulder_pitch/roll/yaw, elbow, wrist_roll/pitch/yaw） |
| 机载电脑 | Jetson Orin NX | 运行部署链全栈（rl_policy + robot_interface + action server） |
| 部署链路 | scripts/deploy_to_nx.sh 一键同步（部署包+onnx → NX real 编译） | 换模型 = 重导出 onnx 后跑脚本，链路代码零改动 |

---

## 项目结构

```
G1D_Arm_isaac_RL_ws/
├── README.md                    # 本交付文档（仓库对外门面）
├── src/
│   ├── g1d_rl/                  # ⭐ Isaac Lab 训练包（pip -e install，可导入）
│   │   ├── assets/robots/g1d/   # G1D 单臂 URDF/USD 资产 + 转换工具
│   │   ├── tasks/manipulation/  # 任务注册 + mdp(obs/reward/action) + agents(PPO)
│   │   ├── train/               # train.py（rsl_rl PPO，best 落盘）
│   │   ├── eval/                # eval_reach.py / calibrate_workspace.py
│   │   └── deploy/              # 部署契约 + ONNX 导出 + 推理/对表脚本
│   └── g1_arm_controller_rl/    # 📦 部署包（ROS2，NX 真机）⭐ → 见其 README
│       ├── scripts/             # deploy_contract.py / rl_policy_node.py / target_publisher.py
│       ├── launch/ · action/ · urdf/ · config/ · src/ · meshes/
├── models/                      # 策略产物（onnx + deploy_cfg.json）
├── scripts/                     # train.sh / play.sh / deploy_to_nx.sh（一键部署）/ 云端脚本
├── docs/                        # ADR / 术语表 / 踩坑实录（低频查阅）
└── external/unitree_rl_lab/     # 参考框架（clone，不入库）
```

---

## 通信接口摘要

> 🚨 **末端参考点（本项目）**：目标位姿的 position/orientation 描述的是 **`left_wrist_yaw_link` 本体原点**在 torso 系下的位姿（训练 ee = body 原点，**无 site 偏移**）。
> 参考 Tesseract 项目的 TCP = 夹爪基座 `left_dex1_1_base_link`、零位 `(0.245, 0.152, 0.051)`、朝前 `q=∠(0,0,-0.707,0.707)` —— **这些数值/参考点都不适用于本项目**。

| 方向 | 话题 / Action | 类型 | 说明 |
|------|---------------|------|------|
| 订阅 | `/target_pose` | `geometry_msgs/PoseStamped` | **主接口**：目标位姿，frame_id = `torso_link`，X 前 / Y 左(左臂) / Z 上 |
| Action | `/arm_move` | `g1_arm_controller_rl/ArmMove` | 兼容接口：goal → 球域预检 → 转发 `/target_pose`；到位=TF 真实位姿连续 3 拍命中；`result_code` 0=到位 / 1=未进入执行(策略未启动或目标超球域) / 2=取消 / 3=执行超时 |
| 发布 | `/planned_joint_trajectory_L` | `trajectory_msgs/JointTrajectory` | 策略输出 2 点流式关节轨迹（当前位→目标位，50Hz） |
| 发布 | `/joint_states` | `sensor_msgs/JointState` | 当前关节状态（7 关节，~50Hz） |
| 服务 | `/soft_stop` | `std_srvs/SetBool` | 程序化软停（缓降 hang + 失能，~4s，**不坠落**） |

**`/arm_move` Action 调用协议**：

| 项 | 说明 |
|---|---|
| goal | `target_pose`（`PoseStamped`，`frame_id=torso_link`），描述 `left_wrist_yaw_link` 本体原点位姿（单位四元数朝前） |
| 球域预检 | goal 先按训练球域（含 `ws_pad_m` 外扩）自检，**域外不转发 `/target_pose`，立即返回 `1`**（进入执行前即失败，不必等超时） |
| 到位判定 | TF 自算 `torso_link←left_wrist_yaw_link` 末端 vs 目标：**位置<3cm 且姿态<5° 连续 3 拍**（20Hz 轮询 ≈150ms）才返回成功 |
| 容差来源 | launch 从 `deploy_contract.py` 注入 `pos_tol_m` / `orient_tol_rad` 与球域几何（与训练/eval 同口径，单一来源） |
| `result_code` | `0` 到位 · `1` 未进入执行（策略未启动 / 目标超出球域）· `2` 取消 · `3` 执行超时 |
| 验证 | 本机 sim 冒烟 4 PASS（到位 / 执行超时 / 策略未启动 / 域外立即拒绝，2026-09-18）；NX 真机 `send_goal` → `result=0`（2026-09-11） |

> 详细契约 / 工作流见功能包 README §4、§8。

**朝向四元数（关键，勿照参考项目抄）**：

| 朝向 | 四元数 `(w,x,y,z)` |
|------|-------------------|
| **朝前**（默认工作） | `w=1, x=0, y=0, z=0`（单位四元数） |
| 绕 Z 右转 90°（朝右） | `w=0.707, x=0, y=0, z=-0.707` |

> ⚠️ 09-02 实测校正：参考项目文档的「朝前」`(w=0.707,z=-0.707)` 在**本项目**是**朝右**。首次真机移动先下靠内安全点小步确认朝向。

---

## 常见问题排查（Top）

| 现象 | 根因 / 处置 |
|------|-------------|
| 发目标机械臂不动 | 目标不在球域内 → Action 路径会立即返回 `result_code=1`（安全层不执行）；直接 topic 直发则被 `rl_policy_node` 静默忽略。检查半径/角度（见功能包 README §4.4）；或节点/DDS 异常 |
| Action 卡 `Waiting for an action server...` | DDS 域不一致：launch 与调用方终端必须同域同 RMW |
| 手发抖 / 偶发震颤 | 见「已知问题」：已回退常量持位版；尚未根治则走策略侧到位冻结方向 |
| 上电后发远目标动作怪异 | 先初始化准备位再发工作目标（手臂下垂 = 奇异起点） |
| 训练 eval 到位率低 | 确认用的是 `eval_select_best.py` 产出的 `model_best.pt`（ADR 0005；`policy_export.py` 默认优先取它），而非终点快照 |
| NX 报 `rclpy._rclpy` 找不到 | conda base py3.13 抢 python3 → `conda deactivate`（launch 已绝对路径免疫） |

---

## 文档导航

| 文档 | 内容 |
|------|------|
| [docs/依赖编译指南.md](docs/依赖编译指南.md) | ⭐ **从零构建权威入口**：训练侧 IsaacLab / 云 4090 / 部署侧 ROS2 三条工具链 + DDS 一致性 + 坑速查 |
| [src/g1_arm_controller_rl/README.md](src/g1_arm_controller_rl/README.md) | ⭐ **部署包深文档（15 章，单一数据源）**：架构 / 接口 / 球域契约 / 参数 / 工作流 / 初始化协议 / 真机测试链路 / 已知问题 |
| [src/README.md](src/README.md) | 训练侧工作空间总览（训练/评估/云端/环境交付口径）+ 文档导航 |
| [CLAUDE.md](CLAUDE.md) | 开发上下文基线：架构决策、训练/评估口径、USD 转换规则、云端训练手册 |
| [PROGRESS.md](PROGRESS.md) | 开发进度快照（跨会话恢复用，不入 git） |
| [docs/adr/](docs/adr/) | 架构决策记录（0003 球域 / 0004 课程DR / 0005 best 判据） |

---

## 致谢

本项目基于以下优秀开源项目构建：

- [Isaac Lab](https://github.com/isaac-sim/IsaacLab) — GPU 物理引擎 RL 框架
- [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) — 宇树官方 Isaac Lab RL 参考框架（参考实现）
- [rsl_rl](https://github.com/leggedrobotics/rsl_rl) — PPO 训练算法库
- [onnxruntime](https://github.com/microsoft/onnxruntime) — 真机部署推理引擎
- [Isaac Sim](https://www.isaacsim.omniverse.nvidia.com/) — 物理仿真平台

> 本仓库代码与文档基于 **Apache-2.0** 开源（见 [LICENSE](LICENSE)）；第三方库与模型版权归其各自所有者。