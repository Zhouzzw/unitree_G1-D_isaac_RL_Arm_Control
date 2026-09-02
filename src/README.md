# G1D 机械臂 Isaac RL 工作空间 — 总览 + 部署包文档

> 本 README 合并两部分：**上篇 · 工作空间总览**（训练/评估/云端/环境，交付口径） + **下篇 · g1_arm_controller_rl 部署包**（NX 真机部署 + 测试链路）。
> 术语/决策/ADR 与训练细节见 `docs/`；进度日志见 `PROGRESS.md`；静态基线见根 `CLAUDE.md`。

---

## 上篇 · 工作空间总览


> **交付定位**：基于 **Isaac Lab / Isaac Sim** 的 G1-D 单臂 reaching RL 训练 + 部署一体化工作空间。
> 训练侧产出端到端到位策略（90.9% 到位率达标），经 `policy_export` 导出 ONNX，由部署链
> `g1_arm_controller_rl` 上 NX 真机直接控制机械臂——**不依赖 OMPL/IK 传统规划**。
> 应用场景：高速收费站闸机卡片传递的机械臂到位。

---

## 1. 能力总览

| 能力 | 状态 | 说明 |
|------|:---:|------|
| **Isaac Lab 训练** | ✅ | 任务 `G1DArm-Reach`（单臂 reach 到位），rsl_rl PPO，GPU 物理引擎 |
| **到位达标** | ✅ | eval 首位到位率 **90.9% ≥90% 验收线**（云端 50k 训练 best 模型） |
| **真机部署** | ✅ | best 模型 ONNX 上 NX 真机验证通过、效果好；工作区外扩 `ws_pad_m 0.05` 固化 |
| **课程 + 域随机化** | ✅ | ADR 0004：步数驱动 5 阶段课程 + DR 全家桶 |
| **best 判据改造** | 🔴 待实现 | ADR 0005：训练中每 500 iter 跑 eval，eval reward 新高才存 best |
| 高频连续跟踪 | ❌ | 单目标到位原子模型，非高频伺服（见部署包 §7.4） |

## 2. 技术栈

| 项 | 值 |
|----|-----|
| 物理引擎 | Isaac Sim 5.1.0.0 / Isaac Lab 0.54.4（GPU） |
| RL 学习 | rsl_rl 5.0.1（PPO） via Isaac Lab |
| Python | 3.11（conda `env_isaaclab`） |
| GPU | RTX 4060 Ti 8GB（本地）/ RTX 4090 24GB（云端算力自由平台） |
| 参考框架 | [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab)（`external/`） |

## 3. 快速开始

```bash
# ① 激活环境
conda activate env_isaaclab

# ② 列出可用任务
bash scripts/train.sh --list

# ③ 训练（headless；本地 8GB 显存 num_envs 按显存调整，512 稳妥）
bash scripts/train.sh --task G1DArm-Reach --num_envs 512 --max_iterations 50000

# ④ 评估 / 回放（勿与训练并发，双 Kit 抢内存会卡）
bash scripts/play.sh --headless --num_episodes 200          # 达标评估（成功率先行）
python src/g1d_rl/eval/eval_reach.py --task G1DArm-Reach --num_episodes 200   # 详细 eval（到位率/误差分箱，Play 版口径，默认读最新 checkpoint）

# ⑤ GUI 可视化（内存看门狗，本机 15.6G RAM 紧张）
bash scripts/gui_guard.sh -- bash scripts/play.sh --task G1DArm-Reach --num_envs 2 --num_episodes 4
```

## 4. 任务与策略（G1DArm-Reach）

- **观测**：28 维 = 关节角归一化 7 + 关节速度 7 + 末端位姿 torso 系 3 + 末端四元数 4 + 目标位置 3 + 目标四元数 4
- **动作**：7 维 Δq（关节位置增量），控制周期 `sim.dt 0.005 × decimation 4 = 0.02s`（50Hz）
- **奖励**：`reach_pos_l2`（主）+ `action_l2`（w -0.01）+ `action_rate_l2`（w -0.6）+ `success_bonus`（w +2）+ near_bonus + 路径惩罚
- **目标球域**（ADR 0003）：以 shoulder_pitch 为心（torso 系 `(0.0039563,0.10022,0.24778)`）厚壳，半径 0.11~0.37m × 仰角 ±60° × 方位角 (-30°,+100°)；同球=训练采样=部署过滤=契约脚本
- **课程/DR**（ADR 0004）：步数驱动 5 阶段课程（静态→±2cm→±5cm→±15cm+push→全范围+push）+ 延迟/质量/PD 增益/摩擦/push 域随机化；Play 版旁路（eval 口径可复现）

## 5. 训练→部署链路

```
src/g1d_rl/train/train.py  ──训练──▶  models/*.pt (best)
                                       │  ADR 0005: 训练中每500 iter Play eval 判 best (待实现)
                                       ▼
src/g1d_rl/deploy/policy_export.py ──导出──▶  models/g1d_arm_reach_policy.onnx (+deploy_cfg.json)
                                       │  PyTorch 一致性 ~5e-05
                                       ▼
src/g1_arm_controller_rl ──部署──▶  NX 真机（onnx + 部署契约三脚本 scp 同步）
   scripts/deploy_contract.py  ─ 契约单一定义源（球域/obs/话题）
   scripts/rl_policy_node.py   ─ onnxruntime 推理 50Hz
   scripts/target_publisher.py ─ 目标下发调试
```

> ⚠️ **换模型 = 换 onnx + 同步部署契约三脚本**（NX 侧脚本版本易旧，须 MD5 校验），链路代码零改动。
> NX 部署细节见 `src/g1_arm_controller_rl/README.md`。

## 6. 云端 4090 训练（算力自由平台，可选高速路线）

本地 4060 Ti 8GB 只能 ~512 envs；云端 4090 24GB 可上 **2048 envs**，训练快 3~5 倍（实测 4096 envs 显存仅 4GB，瓶颈在物理管线）。

```bash
# 打包 → 上传 → 初始化（自动打补丁+装包+冒烟）→ 训练
# 手册 docs/cloud_4090_deploy.md，踩坑实录 docs/cloud_4090_pitfalls.md
bash scripts/init_cloud.sh
nohup python src/g1d_rl/train/train.py --headless --task G1DArm-Reach \
  --num_envs 2048 --max_iterations 50000 > train_50k.log 2>&1 &
```

> ⚠️ **必须 `bash scripts/apply_cloud_patch.sh`**：pip 版 IsaacLab 2.3.2 与本地 git main 有 3 处 rsl_rl 配置 API 差异；
> 无 `isaaclab.sh`，直接 `python train.py --headless`；云端 rsl_rl 需 `pip install "rsl-rl-lib==5.0.1"`。

## 7. 关键数字速查

| 项目 | 值 |
|------|-----|
| 观测 / 动作维度 | 28 / 7（Δq） |
| 控制频率 | 50 Hz |
| eval 到位率 | **90.9%**（208 episodes，≥90% 验收线 ✅） |
| mean 位置 / 姿态误差 | 4.34 cm（容差3）/ 9.05°（容差5） |
| 到位步数 | 11.2 步 |
| best 判据 | 🔴 ADR 0005 待实现（现为训练 reward 均值） |
| 训练配置 | PPO：lr 1e-3，5 epochs×4 mini-batch，50k iter，save 100 |
| 部署命令限速 | 3.0 rad/s（锚定实测增量语义，见部署包 README） |

## 8. 目录结构

```
G1D_Arm_isaac_RL_ws/
├── README.md                # 本交付文档（工作空间总览）
├── CLAUDE.md                # 开发期静态基线（架构/参数/决策规则）
├── PROGRESS.md              # 进度日志 + 快照（不入 git）
├── docs/                    # 低频查阅型文档（ADR / 术语表 / 踩坑实录）
│   ├── adr/                 # 架构决策记录（0003 球域 / 0004 课程DR / 0005 best）
│   └── cloud_4090_pitfalls.md  # 云端训练踩坑
├── src/
│   ├── g1d_rl/              # ⭐ Isaac Lab 训练包（可 pip -e install）
│   │   ├── assets/robots/g1d/   # G1D 单臂 URDF/USD 资产
│   │   ├── tasks/manipulation/  # 任务注册 + mdp(obs/reward) + agents(PPO cfg)
│   │   ├── train/           # train.py（rsl_rl，best 落盘）
│   │   ├── eval/            # eval_reach.py / calibrate_workspace.py
│   │   ├── deploy/          # policy_export + 部署契约/推理/对表测试
│   │   └── utils/
│   └── g1_arm_controller_rl/  # 部署包（ROS2，NX 真机）→ 见其 README
├── config/  models/  scripts/  logs/   # 配置 / 策略产物 / 便捷脚本 / 训练日志
└── external/unitree_rl_lab/   # 参考仓库（克隆，不入库）
```

## 9. 环境与安装要点

已装毕（2026-08-21）：`env_isaaclab`（Py3.11）+ Isaac Sim 5.1.0.0 + IsaacLab 0.54.4 + rsl_rl 5.0.1。
全量配置过程 + 坑见 [docs/isaac_env_config_note.md](docs/isaac_env_config_note.md)。

```bash
conda activate env_isaaclab
pip install -e src        # 安装 g1d_rl 训练包（打包定义 src/setup.py）
cd external/unitree_rl_lab && ./unitree_rl_lab.sh -i   # 安装框架（如需重装）
```

## 10. 注意事项

1. **本地 8GB 显存**：num_envs 按显存调整（冒烟 128 / 常用 512，勿贪大）
2. **评估勿与训练并发**：双 Isaac Kit 抢内存会卡死（本机 15.6G RAM），等等训练完单跑
3. **GUI 可视化套内存看门狗** `gui_guard.sh`（Kit GUI 曾抖死整机）
4. **ADR 0005 未实现**：best 判据现仍为训练 reward 均值，实现前勿当最终 best 用
5. **`agent_cfg.resume` 默认 True 是续训临时值**，下轮从头训练前改回 False
6. **开发背景只维护 CLAUDE.md / PROGRESS.md**，缺失信息以这两个为准

---

*训练/决策演进细节：`CLAUDE.md`（静态基线）+ `PROGRESS.md`（快照日志）+ `docs/`（ADR + 术语表 + 踩坑实录）。*
*部署包（NX 真机）专项文档见 `src/g1_arm_controller_rl/README.md`。*


---

## 下篇 · g1_arm_controller_rl 部署包


> **部署版本**：Isaac RL 新基线（约 iter 49600，云端 50k 训练 best 模型），NX 真机验证通过
> **默认模型**：`g1d_arm_reach_policy.onnx`（work make 新基线，真机效果好，NX 已部署）
> **上游来源**：包结构与思路适配自旧 MuJoCo 项目 `~/G1D_Arm_RL_ws/src/g1_arm_controller`，
> 但**观测/动作/球域契约全部按新 Isaac 训练侧重写**（差异见 §4.4 / deploy_contract 注释）。

## 1. 包概述

`g1_arm_controller_rl` 是宇树 G1-D 人形机器人机械臂的 **RL 端到端控制** 部署包。上层（视觉/任务编排）
下发一个**三维空间目标位姿**，本包通过训练好的 RL 策略（ONNX）直接输出关节增量并下发真机执行——
**不依赖 OMPL/IK 传统规划**。应用场景为高速收费站闸机卡片传递的机械臂到位。

> **与旧项目（MuJoCo 训练侧）的本质区别**：本包对接的 RL 策略在 **Isaac Lab** 中训练
> （GPU 物理引擎，`src/g1d_rl`），观测组拼与球域契约以 `deploy_contract.py` 为**单一定义源**，
> 训练侧与部署侧共用同一套语义，杜绝「训练/部署口径不一致」。

### 核心能力

1. **RL 端到端到位**：28 维观测（关节角/速度 + 末端位姿四元数 + 目标位姿四元数）→ onnxruntime 推理 → 7 维 Δq → 关节增量累积 → 50Hz 下发
2. **球域目标过滤**：目标按「以 shoulder_pitch 为心的厚壳球域」校验（ADR 0003），超域目标被安全层忽略
3. **安全层**：目标工作空间过滤 + 关节硬限幅 + 命令限速（默认 `velocity_limit_rad_s 3.0`，锚定实测增量语义）
4. **sim/real 双模式**：同一份代码，`robot_mode` 参数切换；本机 sim 冒烟（无 Gz 消费者仅看链路）/ NX 真机走 Unitree SDK2 DDS（需 `-DG1_REAL_ROBOT=ON` 编译）

### 项目位置

| 角色 | 路径 |
|------|------|
| 开发机源码 | `~/G1D_Arm_isaac_RL_ws/`（含 Isaac 训练侧 `src/g1d_rl` + 部署包 `src/g1_arm_controller_rl`） |
| NX 部署目录 | `/home/unitree/qs_arm_vision/src/G1D_Arm_isaac_RL_ws/`（ROS2 Foxy，真机；嵌套工作区） |
| 默认模型（两机各一份） | `models/g1d_arm_reach_policy.onnx`（+ `models/g1d_arm_reach_policy_deploy_cfg.json`） |
| 部署契约脚本（同步 NX） | `deploy_contract.py` / `rl_policy_node.py` / `target_publisher.py`（三脚本 + onnx 手动 scp 同步） |

> ⚠️ **两套工作区 source 独立**：主工作区 `~/qs_arm_vision/` 与嵌套工作区 `G1D_Arm_isaac_RL_ws` 各自独立
> source，包互不可见；launch NX 前必须 source 嵌套工作区的 `install/setup.bash`。

## 2. 架构

**RL 端到端链路**（OMPL 规划已移除）：`rl_policy_node.py`（Python，onnxruntime 推理）订阅目标位姿，
输出 Δq 2 点**流式轨迹**给 `robot_interface_node`（C++，50Hz，执行中替换 + 软停），后者下发真机。
`arm_move_action_server` 保留 `/arm_move` Action 兼容接口，内部转发到 RL 链。全部节点在 NX 本地运行。

```
/arm_move (action) ─→ 转发 ─→ /target_pose (PoseStamped, frame_id=torso_link)
                                  │
                                  ▼
                         ┌───────────────────────────┐
                         │      rl_policy_node.py     │
                         │  28 维 obs 组拼 (50Hz)     │
                         │  onnxruntime 推理 → 7维 Δq  │
                         │  球域校验 + 限速增量        │
                         │  发布 2 点流式轨迹           │
                         └───────────┬───────────────┘
                                     │ /planned_joint_trajectory_L
                                     ▼
                         ┌───────────────────────────┐
                         │    robot_interface_node    │
                         │  安全校验→插值→50Hz 下发     │
                         │  (sim / real: SDK2 DDS)     │
                         └───────────┬───────────────┘
                                     │
                                     ▼
                                G1-D 真机电机
```

### 节点清单

| 节点 | executable | 职责 |
|------|-----------|------|
| `rl_policy_node` | `rl_policy_node`（Python） | **RL 策略核心**：订阅 `/target_pose` + `/joint_states` + TF，组 28 维 obs，ONNX 推理，发布 `/planned_joint_trajectory_L`（见 §4.1） |
| `robot_interface_node` | `robot_interface_node`（C++） | 订阅 `/planned_joint_trajectory_L`，安全校验 + 插值到 50Hz，下发真机（DDS）或本机 sim，发布 `/joint_states` |
| `arm_move_action_server` | `arm_move_action_server`（C++） | `/arm_move` Action 兼容层：goal → 转发 `/target_pose`，轮询判定到位 |
| `robot_state_publisher` | (标准组件) | URDF + `/joint_states` → TF 树（`torso_link` → 末端） |

## 3. 依赖 / 运行平台

| 项目 | 开发机 | 机器人机载 NX |
|------|--------|-----------|
| OS | Ubuntu 22.04 | Ubuntu 20.04 (JetPack) |
| 架构 | x86_64 | aarch64 (Orin NX) |
| ROS2 | Humble | Foxy |
| RMW | CycloneDDS | 同左 |
| RL 运行时 | onnxruntime（x86） | onnxruntime aarch64 |
| RL 策略来源 | Isaac Lab 训练（`src/g1d_rl`，GPU） | —（只跑 ONNX 推理） |
| Unitree SDK2 | — | 必须（`~/unitree_sdk2`） |
| 编译开关 | 无 | **`-DG1_REAL_ROBOT=ON`**（否则 sim 模式） |

> 训练侧见 `src/g1d_rl/`：Isaac Sim 5.1 + Isaac Lab 0.54 + rsl_rl 5.0.1，Python 3.11，conda `env_isaaclab`。

## 4. 消息接口

### 4.1 话题

| 方向 | 话题 | 类型 | 说明 |
|------|------|------|------|
| 订阅 | `/target_pose` | `geometry_msgs/PoseStamped` | **目标位姿**（RL 链主接口），frame_id = `torso_link` |
| 订阅 | `/joint_states` | `sensor_msgs/JointState` | 当前关节角 + 速度（`robot_interface_node` 发布） |
| 发布 | `/planned_joint_trajectory_L` | `trajectory_msgs/JointTrajectory` | 策略输出的 2 点流式关节轨迹（当前位→目标位，50Hz） |

> 话题名带 `_L` 分臂后缀（对齐部署链路分臂拓扑）；`deploy_contract.py` 里同时保留通用名
> `TOPIC_TRAJECTORY`（`/planned_joint_trajectory`）供参考。

### 4.2 Action：`/arm_move`

> RL 链兼容接口：上层发 Action goal（目标位姿）→ server 转发到 `/target_pose` → 轮询判定完成。
> 已有在途 goal 则 REJECT（不积压）。
> **09-02 已真机跑通**（`/arm_move`，`g1_arm_controller_rl/action/ArmMove`）。
> ⚠️ 到位判定 = **时间窗**（见 §8.3）：收到首帧轨迹 ≈0.5s 即返回，非真实位姿到位——上层若需
> 「真到位」语义需等修到位判定。

```
# Goal
geometry_msgs/PoseStamped target_pose
---
# Result
uint8 result_code   # 0=SUCCESS / 1=规划超时 / 2=取消（当前实现，见 action/*.action）
```

```bash
ros2 action send_goal /arm_move g1_arm_controller_rl/action/ArmMove \
  "{target_pose: {header: {frame_id: torso_link}, \
    pose: {position: {x: 0.28, y: 0.15, z: 0.20}, \
    orientation: {x: 0.0, y: 0.0, z: -0.707, w: 0.707}}}}"
```

### 4.3 目标位姿坐标系约定（`/target_pose` 必读）

`frame_id` **必须为 `torso_link`**。手刹臂锚定正立（fix-base），torso 系 ≈ 世界系差。

- **X**：机器人前方（伸手递卡方向）
- **Y**：机器人左侧（左手侧为正）
- **Z**：机器人上方

**朝向四元数**：下发完整四元数（`w,x,y,z`），策略自主处理夹爪开合方向（roll），无需部署侧反解水平角。

**常用朝向前**：`orientation = (x=0, y=0, z=-0.707, w=0.707)`（手指朝前，q_base）。

### 4.4 目标范围与到位标准（ADR 0003 球域，必读）

> 目标**不在球域内会被 `rl_policy_node` 安全层忽略**（机械臂不动）。球域 = 以 **shoulder_pitch 关节**
> 为心（torso 系 `(0.0039563, 0.10022, 0.24778)`）的**厚壳**，三约束：半径 + 仰角 + 方位角。
> `ws_pad_m` 把球域**外扩**（默认 0.05 → 半径 [0.11,0.37]→[0.06,0.42]；角度边界按 pad/r 换算，内半径同缩）。

| 约束 | 默认值（rad 对应角度） | 说明 |
|------|----------------------|------|
| 半径 r | **0.11 ~ 0.37**（m） | 距肩心距离；default 外扩后 0.06~0.42 |
| 仰角 elev | **-60° ~ +60°** | 相对水平面俯仰 |
| 方位角 az | **-30° ~ +100°** | 左前半球 |

> 真机侧三方共用**同一只球**（训练目标采样球 = 部署球域过滤 = 球域契约脚本），
> 详见 `deploy_contract.py` 注释。`ws_pad_m` 语义易误解：外扩包含**角度边界按 pad/r 换算**，非仅半径。

**到位标准**（训练门控口径）：

| 指标 | 阈值 |
|------|------|
| 位置误差 | **< 3 cm** |
| 姿态误差 | **< 5°**（四元数最短旋转角） |

## 5. 可配置参数（`real_robot.launch.py`）

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `arm_side` | string | `left` | 手臂侧 `left`/`right`（策略按左臂训练） |
| `robot_mode` | string | `real` | `real`（NX 真机，需 `-DG1_REAL_ROBOT=ON` 编译）/ `sim`（本机冒烟） |
| `control_rate` | double | `50.0` | 控制循环频率（Hz） |
| `velocity_limit_rad_s` | double | `3.0` | 命令限速（rad/s）。⚠️ 锚定实测增量语义下 v_lim·dt=伺服最大跟踪误差=力矩上限（kp×值）：3.0→肩 12 N·m 才抬得起臂；老项目 1.2 是积分器语义，**不适用本链**。0=关=纯训练语义（每拍增量仍有 `DQ_MAX·\|act\|` 兜底）。2026-08-26 真机实证 |
| `ws_pad_m` | double | `0.05` | 球域外扩（m）。真机实测扩展工作区验证通过后固化为默认（08-29） |
| `action_smooth` | double | `0.0` | 部署侧动作 EMA 低通 α（0=关默认；08-13 实证治不了到位发散，只平滑小颤振，且加相位滞后。如需二次平滑 0.7~0.9） |
| `velocity_scale_enable` | bool | `false` | 低速测试：超速轨迹等比缩放而非拒绝 |
| `model_path` | string | 自动探测 | RL 策略 ONNX 路径（自动探测 开发机/NX 两处路径，可取到的那份；可 `:=` 覆盖） |
| `exec_buffer_s` | double | `0.5` | Action 到位缓冲时间（s） |
| `planning_timeout` | double | `10.0` | 兼容旧 launch 参数（RL 部署不用） |

## 6. 部署到 NX

```bash
# ① 开发机编译（真机开关 ON）
cd ~/G1D_Arm_isaac_RL_ws
colcon build --packages-select g1_arm_controller_rl --cmake-args -DG1_REAL_ROBOT=ON

# ② 同步部署物（手动 scp：onnx + 契约三脚本 + C++ 源码重编译 + launch rebuild）
#    —— 换模型 = 换 onnx + 同步契约脚本，链路代码零改动；
#    —— 改 src 部署侧代码后必须同步到 NX
scp models/g1d_arm_reach_policy.onnx g1-robot:/home/unitree/qs_arm_vision/src/G1D_Arm_isaac_RL_ws/models/
scp src/g1_arm_controller_rl/scripts/{deploy_contract,rl_policy_node,target_publisher}.py \
    g1-robot:/home/unitree/qs_arm_vision/src/G1D_Arm_isaac_RL_ws/src/g1_arm_controller_rl/scripts/
#    （C++ rebuild + install/ 同步同样 scp/rsync）
```

> ⚠️ **换模型必查机器人侧脚本版本**（08-29 坑）：NX 侧脚本可能是旧版盒采样契约，
> 须 MD5 校验三脚本 + onnx。

## 7. 完整工作流

### 7.1 NX 真机（生产部署，主交付场景）

```bash
# ── NX 端 ──
ssh g1-robot
# 激活 RL 环境（domain 1 + Foxy + SDK + onnxruntime + NX install）
source ~/qs_arm_vision/src/G1D_Arm_isaac_RL_ws/install/setup.bash
conda deactivate                       # 防 conda base py3.13 抢 python3

# 启动 RL 真机控制栈
ros2 launch g1_arm_controller_rl real_robot.launch.py robot_mode:=real
```

### 7.2 初始化流程（外部调用必读）

> ⚠️ **上电后先发一次 home/准备位目标，再下发实际工作目标。**

机器人上电后手臂处于**自然下垂**位（奇异构型）。直接下发远目标会让 RL 策略从极端起点追赶，轨迹质量差。

```bash
# ① 启动真机控制栈（见 7.1）

# ② 初始化：先到工作空间中心/准备位（手指朝前，安全高度）
ros2 topic pub --once /target_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: torso_link}, \
   pose: {position: {x: 0.28, y: 0.15, z: 0.20}, \
   orientation: {x: 0.0, y: 0.0, z: -0.707, w: 0.707}}}"

# ③ 观察手臂到位（位置<3cm 且 姿态<5°）后，再下发实际工作目标
```

### 7.3 调用示例（发目标）

```bash
# ① 启动真机控制栈（见 7.1）
# ② 直接发目标位姿（RL 链主接口）
ros2 topic pub --once /target_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: torso_link}, \
   pose: {position: {x: 0.28, y: 0.15, z: 0.20}, \
   orientation: {x: 0.0, y: 0.0, z: -0.707, w: 0.707}}}"
# ③ 或走 Action 兼容接口（需等到位返回）
ros2 action send_goal /arm_move g1_arm_controller_rl/action/ArmMove \
  "{target_pose: {header: {frame_id: torso_link}, \
   pose: {position: {x: 0.28, y: 0.15, z: 0.20}, \
   orientation: {x: 0.0, y: 0.0, z: -0.707, w: 0.707}}}}"
```

### 7.4 调用协议（上层必读）

> ⚠️ **RL 部署是「单目标到位」原子模型，流式 2 点轨迹，不是高频伺服多目标积压。** 上层必须**等上一个目标到位后再发下一个**。

- **单臂串行**：同一臂上一次到位完成前不要发新目标（Action 在途 goal 会被 REJECT）
- **到位判定**：观测 `/joint_states` 计算末端位姿与目标误差；位置<3cm 且 姿态<5° 视为到位
- **连续目标**：每次新目标下发，`rl_policy_node` 会把积分累积基准重置到当前真机位再追赶（`on_target_pose`），无需人工干预
- **流式语义**：rl_policy 每帧 2 点替换、robot 逐点消费（同为 50Hz），`robot_interface_node` 在流式替换时跳过 p0（机器人已在彼处）直接从 p1 下发

## 8. 交付验证

### 8.1 仿真侧（训练门控口径，开发机 Isaac 侧）

| 指标 | 达标值 | 交付实测 |
|------|--------|---------|
| 到位率（eval 基线） | ≥90% | **90.9%**（208 episodes，云端 50k 训练 best 模型） |
| mean 位置误差 | 容差 3cm | 4.34cm（有提升空间） |
| mean 姿态误差 | 容差 5° | 9.05° |
| 到位步数 | — | 11.2 步 |

### 8.2 真机侧（用户实机确认）

- 新基线 ONNX（iter 49600）**真机部署验证通过、效果好**（球域内目标 Accepted 正常，Arm 平滑趋近目标）
- NX 端模型 + 契约三脚本已部署就位（MD5 校验通过）
- 工作区外扩 `ws_pad_m 0→0.05` 真机实测验证通过后固化为启动默认

### 8.3 已知问题（🔴 待处理）

- **偶发震颤 + "complete+hold"（04-09-02 改判）**：曾试「complete 后发实测位 + 300ms 超时 hold」致**渐强不收敛**自激振荡。
  09-02 **已回退为常量持位版**（`hold_positions_ = 轨迹末点常量`，不追实测）并部署 NX（`latest_measured_q_`=0 验证）。
  参考项目（无震颤）对比：其为「积分器 q_target + 到位冻结 target_freeze_enable + 命令锚定绝对值(恢复刚性)」，
  本项目为「实测位锚定 + 无冻结」→ 震颤根治方向 = **策略侧到位冻结**（`target_freeze`，RL 侧冻结 q_cmd 给伺服恒定目标）。
  🔴 **待办**：先验证常量持位是否回到「少量偶发、不渐强」；若仍震再上策略侧到位冻结。
- **action 到位判定不准确（09-02 新增）**：`/arm_move` 的「到位」目前是**时间窗**判定——收到首帧 `/planned_joint_trajectory_L`
  后约 0.5s（traj_Dur 0.02 + exec_buffer 0.5）即 `result=0`，**不校验末端是否真到 3cm/5°**（假成功）。
  文件头注释声称「真实位姿 2cm+5° 检测」但未实现。🔴 待办：在 action server 订阅 `/joint_states` + TF 算末端 vs 目标
  误差（pos<3cm && orient<5°，对齐训练/eval 口径）再判到位。

## 9. 注意事项

1. **frame_id 必须为 `torso_link`**
2. **必须发送完整四元数**，无自动朝向兜底
3. **先初始化 home/准备位**再下发工作目标（见 7.2），避免下垂奇异起点
4. **单臂串行调用**，等到位再发下一个（见 7.4）
5. **目标须在球域内**（见 4.4），超域被安全层忽略；`ws_pad_m` 外扩会同时放宽半径与角度边界
6. **RMW 必须 CycloneDDS**；NX 必须 source 嵌套工作区 install + onnxruntime/SDK2 库路径
7. **真机需 `-DG1_REAL_ROBOT=ON` 编译**，否则 sim 模式无 DDS 下发
8. **`velocity_limit_rad_s` 语义与旧项目不同**（锚定实测增量），默认 3.0 才提得起臂
9. **conda base py3.13 会抢 python3**：launch 内 rl_policy 已绝对路径免疫，手动跑 target_publisher 需 `conda deactivate`

## 10. 常见问题排查

| 现象 | 排查 | 根因/处理 |
|------|------|------|
| 发目标无反应 | `ros2 topic info /target_pose` | 话题名错 / 节点挂 / DDS 域不一致 |
| 机械臂不动且告警"超出球域" | 检查目标半径/角度 | 目标不在球域内，安全层忽略；调回范围内（见 4.4） |
| action 卡 Waiting | `echo $ROS_DOMAIN_ID` 对比 | DDS 域不匹配 |
| 上电后发远目标动作怪异 | 检查是否先初始化 home 位 | 下垂奇异起点；先发 7.2 的准备位 |
| 到位后抖动 / 偶发震颤 | 观察 `/joint_states` | 见 §8.3 已知问题（未解决）；可试手动发实测位目标保持 |
| launch 报 `Package 'g1_arm_controller_rl' not found` | 看 source 路径 | source 了主工作区，包装在嵌套工作区；改 source 嵌套 install |
| 手动跑脚本报 `rclpy._rclpy` 找不到 | `conda deactivate` | conda base py3.13 抢 python3 |

## 11. 包目录结构

```
src/g1_arm_controller_rl/
├── CMakeLists.txt                 # 含 G1_REAL_ROBOT 真机编译开关
├── action/ArmMove.action          # /arm_move Action 定义
├── config/joint_limits.yaml       # 关节软限位安全层
├── include/.../robot_interface_node.hpp  # 执行接口头文件
├── launch/real_robot.launch.py    # NX 真机启动（RSP+robot_interface+arm_move+rl_policy）
├── meshes/                        # G1-D 全机构 URDF 引用 mesh
├── scripts/
│   ├── deploy_contract.py         # ⭐ 契约单一定义源：球域/obs/话题/到位
│   ├── rl_policy_node.py          # RL 推理节点（onnxruntime，50Hz）
│   └── target_publisher.py        # 目标下发调试工具
└── urdf/g1_d.urdf                 # 机器人描述
```

## 12. 关键数字速查

| 项目 | 值 |
|------|-----|
| 策略观测维度 | 28（q_norm 7 + dq 7 + ee_pos_torso 3 + ee_quat 4 + goal_pos 3 + goal_quat 4） |
| 策略动作维度 | 7（Δq 位置增量） |
| 控制频率 | 50 Hz |
| 命令限速默认 | 3.0 rad/s（锚定实测增量语义） |
| 球域外扩默认 | `ws_pad_m` 0.05 |
| 到位标准 | 位置 < 3 cm 且 姿态 < 5° |
| 目标球域 | 半径 0.11~0.37m × 仰角 ±60° × 方位角 (-30°,+100°)，心=shoulder_pitch torso 位（外扩后半径 0.06~0.42） |
| 控制关节 | 左臂 7 关节（shoulder_pitch/roll/yaw, elbow, wrist_roll/pitch/yaw） |
| 默认模型 | `g1d_arm_reach_policy.onnx`（Isaac 新基线） |
| 交付边界 | 单目标到位 ✅ / 高频连续跟踪 ❌ |

## 13. 真机测试链路速查（完整）

> 部署/测试：**代码改到 NX 后必须先同步源码 + `colcon build -DG1_REAL_ROBOT=ON` 重建 install**，
> 否则跑的是旧二进制。本次已验证 rebuild 产物：`latest_measured_q_` 符号=0（常量持位版）。

### 13.1 前置：源码同步 + 重建（NX 已在线 `g1-robot`）

```bash
# ① 开发机：本次只改了 C++，同步两份源文件到 NX 嵌套工作区
R=/home/unitree/qs_arm_vision/src/G1D_Arm_isaac_RL_ws/src/g1_arm_controller_rl
scp src/g1_arm_controller_rl/src/robot_interface_node.cpp        g1-robot:$R/src/robot_interface_node.cpp
scp src/g1_arm_controller_rl/include/g1_arm_controller_rl/robot_interface_node.hpp \
    g1-robot:$R/include/g1_arm_controller_rl/robot_interface_node.hpp

# ② NX：重建（仅编译，不动臂）
ssh g1-robot "cd ~/qs_arm_vision/src/G1D_Arm_isaac_RL_ws &&
  source /opt/ros/foxy/setup.bash &&
  colcon build --packages-select g1_arm_controller_rl --cmake-args -DG1_REAL_ROBOT=ON"
```

> `g1_arm_controller_rl` 的构建目标是**嵌套工作区** `~/qs_arm_vision/src/G1D_Arm_isaac_RL_ws/`
> （非主工作区 `~/qs_arm_vision/`）。NJ 主工作区另有 `g1_d_arm_controller` 现役栈，互不干扰，勿混。

### 13.2 NX 环境 + 启动栈

```bash
ssh g1-robot
source ~/qs_arm_vision/src/G1D_Arm_isaac_RL_ws/install/setup.bash   # 嵌套 ws install
conda deactivate                                                     # 防 conda base py3.13 抢 python3
ros2 launch g1_arm_controller_rl real_robot.launch.py robot_mode:=real
```

### 13.3 验证链路起来（另开 NX 终端）

```bash
ros2 node list          # 应有 robot_interface_node / rl_policy_node / arm_move_action_server / robot_state_publisher
ros2 topic hz /joint_states   # ~50Hz
```

### 13.4 控制命令

```bash
# 方式A：topic 直发目标（无到位反馈，适合单发/测试）
ros2 topic pub --once /target_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: torso_link}, \
   pose: {position: {x: 0.28, y: 0.15, z: 0.20}, \
   orientation: {x: 0.0, y: 0.0, z: -0.707, w: 0.707}}}"

# 方式B：Action 控制（等到位返回 result_code；0=到位 / 1=规划超时 / 2=取消）
ros2 action send_goal /arm_move g1_arm_controller_rl/action/ArmMove \
  "{target_pose: {header: {frame_id: torso_link}, \
   pose: {position: {x: 0.28, y: 0.15, z: 0.20}, \
   orientation: {x: 0.0, y: 0.0, z: -0.707, w: 0.707}}}}"
```

> **动作语义**：`target_pose` 的 position 是 torso 系偏移，orientation 是末端（`left_wrist_yaw_link`）
> 四元数（w>0）。X=前方 / Y=左（左臂为正）/ Z=上方。

### 13.5 朝向四元数备忘

| 朝向 | 四元数 `(w,x,y,z)` |
|------|-------------------|
| **朝前**（默认工作） | `w=1, x=0, y=0, z=0`（单位四元数） |
| 绕 Z 右转 90°（朝右） | `w=0.707, x=0, y=0, z=-0.707`（Rz(−90°)） |

> ⚠️ 实测校正（09-02）：文档旧声称 `(z=-0.707,w=0.707)` 为「朝前」，实机验证该值为**朝右**；
> **朝前 = 单位四元数**。测试/交付默认用单位四元数。首次真机移动先下靠内安全点小步确认朝向。

### 13.6 震颤观测（持位稳定性专项，异常排查用）

> 背景：异常链路曾出现「拉起后 ~5 分钟渐强、不收敛、2~3Hz 自激振荡」。已回退化归**常量持位版**
> （`hold_positions_ = 轨迹末点常量`，不追实测位）后应回到「有界偶发或不震」。此节为验收该修复。

```bash
# ① 先到准备位
ros2 topic pub --once /target_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: torso_link}, pose: {position: {x: 0.28, y: 0.15, z: 0.20}, \
   orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}}}"

# ② 下发高抬臂目标（肩负载大，更容易诱发持位振荡）
ros2 topic pub --once /target_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: torso_link}, pose: {position: {x: 0.30, y: 0.10, z: 0.33}, \
   orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}}}"

# ③ 记录关节态 + 命令（后台写文件，保持 5 分钟以上，然后 Ctrl-C 停止记录）
ros2 topic echo /joint_states > /tmp/joint_log.txt &
ros2 topic echo /planned_joint_trajectory_L > /tmp/cmd_log.txt &

# ④ 判定：观察肩关节位置是否随时间「渐强、不收敛」。
#    期望 = 平稳小幅或有界偶发；若仍渐强即未根治，转策略侧到位冻结方向。
```

### 13.7 停止 / 安全

```bash
# 软停（缓降到 hang + 失能，~4s）：程序化触发 或 launch 终端 Ctrl-C
ros2 service call /soft_stop std_srvs/srv/SetBool "{data: true}"
# 注意：Ctrl-C 别连按两次（第二次强制退出跳过软停）
```

---

*开发背景、RL 决策与训练细节见仓库根 `CLAUDE.md`（静态基线）+ `PROGRESS.md`（进度日志）+ `docs/`（ADR / 术语表）。*
*训练侧重构与部署物产出见 `src/g1d_rl/`（Isaac Lab 训练 + policy_export 导出）。*
