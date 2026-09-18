# g1_arm_controller_rl 包 README（NX 上层集成参考）

> **本文档随功能包部署到 NX**（`/home/unitree/qs_arm_vision/src/G1D_Arm_isaac_RL_ws/...`），供上层（视觉 / 任务编排）集成调用使用。
> **数值单一来源**：契约常量（球域 / obs / 话题 / 到位容差）以脚本 `deploy_contract.py` 为唯一定义源；本文件解释语义与用法。训练侧与部署侧两份拷贝由 `scripts/deploy_to_nx.sh` 的 cmp 门禁保证逐字节一致。
> 训练侧交付口径（观测/奖励/球域/评估）见仓库根 `src/README.md` 上篇；仓库对外门面见根 `README.md`。

> 🚨 **与参考项目 `g1_arm_controller`（Tesseract 规划版）的差异，勿混用**：
> | 项 | 参考项目（传统） | 本项目（RL 端到端） |
> |----|------------------|---------------------|
> | 末端参考点 | TCP = `left_dex1_1_base_link`（夹爪基座） | **`left_wrist_yaw_link` 本体原点**（训练 ee = body 原点，无 site 偏移） |
> | 朝前四元数 | `(w=0.707, z=-0.707)`（q_base） | **`(w=1, x=0, y=0, z=0)` 单位四元数** |
> | 规划 | Tesseract IK + OMPL | **无规划**，策略直接输出 Δq |
> | 到位信号 | `/trajectory_completed`（真实执行完） | action 真实位姿到位判定（位置 3cm && 姿态 5° 连续 3 拍，TF 自算，见 §4.2） |

---

## 1. 包概述

`g1_arm_controller_rl` 是宇树 G1-D 人形机器人机械臂的 **RL 端到端到位控制** 部署包。上层（视觉/任务编排）
下发一个**三维空间目标位姿**，本包通过训练好的 RL 策略（ONNX）直接输出关节增量并下发真机执行——
**不依赖 OMPL/IK 传统规划**。应用场景为高速收费站闸机卡片传递的机械臂到位。

### 核心能力

1. **RL 端到端到位**：28 维观测（关节角/速度 + 末端位姿四元数 + 目标位姿四元数）→ onnxruntime 推理 → 7 维 Δq → 关节增量累积 → 50Hz 下发
2. **球域目标过滤**：目标按「以 shoulder_pitch 为心的厚壳球域」校验（ADR 0003）；Action 路径上超域 goal **立即**返回 `PLANNING_TIMEOUT`（不进入执行），topic 直发则由策略安全层忽略
3. **安全层**：目标工作空间过滤 + 关节硬限幅 + 命令限速（默认 `velocity_limit_rad_s 3.0`，锚定实测增量语义）
4. **sim / real 双模式**：同一份代码，`robot_mode` 参数切换；本机 sim 冒烟 / NX 真机走 Unitree SDK2 DDS（需 `-DG1_REAL_ROBOT=ON` 编译）
5. **软停**：停止时缓降至自然下垂位再失能，**不坠落**

### 项目位置

| 角色 | 路径 |
|------|------|
| 开发机源码 | `~/G1D_Arm_isaac_RL_ws/`（含 Isaac 训练侧 `src/g1d_rl` + 部署包 `src/g1_arm_controller_rl`） |
| NX 部署目录 | `/home/unitree/qs_arm_vision/src/G1D_Arm_isaac_RL_ws/`（ROS2 Foxy，真机；嵌套工作区） |
| 默认模型（两机各一份） | `models/g1d_arm_reach_policy.onnx`（+ `models/g1d_arm_reach_policy_deploy_cfg.json`） |
| 部署契约脚本（同步 NX） | `deploy_contract.py` / `rl_policy_node.py` / `target_publisher.py` / `smoke_action_arrival.py`（四脚本 + onnx + C++ 源码，一键 `scripts/deploy_to_nx.sh` 同步） |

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
| `arm_move_action_server` | `arm_move_action_server`（C++） | `/arm_move` Action 兼容层：goal → 转发 `/target_pose`，TF 取末端位姿对照目标判定真实到位（见 §4.2） |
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
| 订阅 | `/joint_states` | `sensor_msgs/JointState` | 当前关节角 + 速度（`robot_interface_node` 发布，~50Hz） |
| 发布 | `/planned_joint_trajectory_L` | `trajectory_msgs/JointTrajectory` | 策略输出的 2 点流式关节轨迹（当前位→目标位，50Hz） |

> 话题名带 `_L` 分臂后缀（对齐部署链路分臂拓扑），常量 = `deploy_contract.TOPIC_TRAJECTORY_LEFT`。

### 4.2 Action：`/arm_move`

> RL 链兼容接口：上层发 Action goal（目标位姿）→ **球域预检**（域外目标不转发
> `/target_pose`，立即返回 `PLANNING_TIMEOUT`）→ server 转发到 `/target_pose` → 策略执行 →
> **真实位姿到位判定**：TF `torso_link←left_wrist_yaw_link` 取末端位姿，对照本 goal 目标，
> 位置 <3cm && 姿态 <5°（对齐训练/eval 口径）**连续 3 拍**（20Hz 轮询 ≈150ms）才 succeed——
> 单拍命中可能只是掠过容差球。已有在途 goal 则 REJECT（不积压）。
> **09-02 已真机跑通**（`/arm_move`，`g1_arm_controller_rl/action/ArmMove`）；**09-11 到位判定由
> 时间窗改为真实位姿检测**（本机冒烟 3 场景验证通过：到位 / 执行超时 / 策略未启动）；
> **09-18 增球域预检**（本机冒烟 4 场景全绿：+ 域外目标立即拒绝）。

```
# Goal
geometry_msgs/PoseStamped target_pose
---
# Result
uint8 result_code   # 0=到位 / 1=未进入执行(策略未启动 或 目标超出训练球域) / 2=取消 / 3=执行超时未到位（见 action/*.action）
```

```bash
ros2 action send_goal /arm_move g1_arm_controller_rl/action/ArmMove \
  "{target_pose: {header: {frame_id: torso_link}, \
    pose: {position: {x: 0.28, y: 0.15, z: 0.20}, \
    orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}}}}"
```

### 4.3 目标位姿坐标系约定（`/target_pose` 必读）

`frame_id` **必须为 `torso_link`**。手刹臂锚定正立（fix-base），torso 系 ≈ 世界系差。

- **X**：机器人前方（伸手递卡方向）
- **Y**：机器人左侧（左手侧为正）
- **Z**：机器人上方

**末端参考点 = `left_wrist_yaw_link` 本体原点**（训练 ee = body 原点，**无 site 偏移**；参考项目旧 TCP 是夹爪基座 + `[0.0415,0.003,0]` site 偏移，本项目不用，勿混）。

**朝向四元数**：下发完整四元数（`w,x,y,z`）。**朝前 = 单位四元数 `(w=1,0,0,0)`**——这是与参考项目最易混的地方：参考项目朝前 = `(w=0.707, z=-0.707)`，在本项目它代表**朝右**。

| 朝向 | 四元数 `(w,x,y,z)` |
|------|--------------------|
| **朝前**（默认工作） | `w=1, x=0, y=0, z=0`（单位四元数） |
| 绕 Z 右转 90°（朝右） | `w=0.707, x=0, y=0, z=-0.707` |

> ⚠️ 09-02 实测校正：文档旧声称 `(z=-0.707,w=0.707)` 为「朝前」，实机验证该值为**朝右**；
> **朝前 = 单位四元数**。测试/交付默认用单位四元数。首次真机移动先下靠内安全点小步确认朝向。

### 4.4 目标范围与到位标准（ADR 0003 球域，必读）

> 目标**不在球域内会被拒绝执行**（机械臂不动）：走 Action 时由 `arm_move_action_server` 预检后
> **立即**返回 `PLANNING_TIMEOUT`（不转发 `/target_pose`）；直接 pub `/target_pose` 时由
> `rl_policy_node` 安全层忽略（保持上一目标，且无到位反馈）。球域 = 以 **shoulder_pitch 关节**
> 为心（torso 系 `(0.0039563, 0.10022, 0.24778)`）的**厚壳**，三约束：半径 + 仰角 + 方位角。
> `ws_pad_m` 把球域**外扩**（默认 0.05 → 半径 [0.11,0.37]→[0.06,0.42]；角度边界按 pad/r 换算，内半径同缩）。

| 约束 | 默认值（rad 对应角度） | 说明 |
|------|------------------------|------|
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
| `exec_timeout_s` | double | `10.0` | 策略启动后多久仍未到位即 abort（训练 episode 8s，留起始收敛余量） |
| `settle_ticks` | int | `3` | 到位需连续命中的拍数（20Hz 轮询，3 拍≈150ms）——防单拍掠过容差球被误判到位 |
| `planning_timeout` | double | `10.0` | 策略启动超时（策略未运行 / 目标超出训练球域被丢弃时 abort） |

> 到位容差（`pos_tol_m` / `orient_tol_rad`）、坐标系名（`torso_frame` / `ee_frame`）与球域几何
> （`shell_center` / `shell_r` / `shell_elev` / `shell_az`）由 launch 从 `scripts/deploy_contract.py`
> 注入（权威单一来源），非 launch 参数；裸跑 action server 时用节点默认值兜底。
> `ws_pad_m` 为两侧共用参数：`rl_policy_node` 的目标过滤与 action server 的球域预检取同一个值。

## 6. 关节映射与命令语义（真机 DDS）

**LowCmd_ 35 关节索引**：0-11 腿（锁定）｜12 waist_yaw（锁定）｜14 waist_pitch（锁定）｜**15-21 左臂 7 关节**｜22-28 右臂｜29 weight（0=卸力 1=使能）。本包单臂部署只控制左臂 15-21。

**命令语义（关键，锚定实测增量）**：
- `rl_policy_node` 输出 7 维 **Δq 位置增量**，每拍累积到 `q_target`，按 `velocity_limit_rad_s` 限速后发 2 点流式轨迹
- 伺服模式 kp×Δq 负载，`v_lim·dt` 即伺服最大静态误差 = 力矩上限来源——**v_lim 3.0 是抬得起臂的下限**（肩 12 N·m）
- 执行中**整段流式替换**（robot 每帧换新轨迹，无 hold 间隙），soft stop 走 `q_target 缓降 → weight 1→0 失能`

**PD 增益分级**（直搬 G1-D 参考 XML，与参考项目同表；权威源 `assets/robots/unitree_g1d.py`）：

| 关节 | KP | KD | 说明 |
|------|:---:|:---:|------|
| shoulder_pitch / roll | 200 | 5.0 | 近端大负载 |
| shoulder_yaw | 80 | 3.0 | 臂中段 |
| elbow | 120 | 3.0 | 二级负载 |
| wrist_roll / pitch / yaw | 40 | 1.5 | 腕部轻载 |

## 7. DDS 真机通信

**架构**：`robot_interface_node` 内 ROS2 与 Unitree SDK2 共享 domain 0（`g1_arm_sdk_bridge.cpp`）。
CRC32（多项式 0x04c11db7）+ 全 35 关节 `mode=1` 锁定 + `rt/lowcmd` **50Hz 持续发送（单帧无效）**；
命令通道仅 `rt/lowcmd`（非 `rt/arm_sdk`）；`rt/lowstate` 状态回读。NX 需 `LD_LIBRARY_PATH` 指到 SDK2 aarch64 库（`undefined symbol: ddsi_sertype_v0` 报错即缺此）。

## 8. 完整工作流（上层集成必读）

### 8.1 本机 sim 冒烟（日常迭代）

```bash
cd ~/G1D_Arm_isaac_RL_ws
colcon build --base-paths src/g1_arm_controller_rl     # 默认 sim 模式
# ⚠️ 必须 --base-paths 显式指向：src/setup.py(g1d_rl) 让 colcon 把 src/ 当包根、不再递归，
#    不带会「ignoring unknown package」静默跳过（NX 嵌套 ws 无该 setup.py，不受影响）
source install/setup.bash
ros2 launch g1_arm_controller_rl real_robot.launch.py robot_mode:=sim
# 发目标（另开终端，RMW 必须 CycloneDDS + 同域）
ros2 topic pub --once /target_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: torso_link}, \
   pose: {position: {x: 0.28, y: 0.15, z: 0.20}, \
   orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}}}"
```

### 8.2 NX 真机部署（生产）

```bash
# ── 开发机：一键部署脚本（本地 sim 编译校验 + rsync 部署物 + NX real 编译）──
#    等价下面全部手工步骤，见 scripts/deploy_to_nx.sh
cd ~/G1D_Arm_isaac_RL_ws
bash scripts/deploy_to_nx.sh

# ── NX 端 ──
ssh g1-robot
source ~/qs_arm_vision/src/G1D_Arm_isaac_RL_ws/install/setup.bash
conda deactivate                       # 防 conda base py3.13 抢 python3
ros2 launch g1_arm_controller_rl real_robot.launch.py robot_mode:=real
```

> ⚠️ **换模型必查机器人侧脚本版本**：NX 侧脚本须与开发侧一致（契约三脚本 + onnx）；`scripts/deploy_to_nx.sh` 的 Step 0 门禁会在部署前自动 cmp 校验，不一致即中止。

### 8.3 初始化流程（必做！）

> **为什么**：机器人上电后手臂**自然下垂**（电机未使能）→ 该姿态是 7-DOF 臂**奇异构型**，直接下发远目标会让 RL 策略从极端起点追赶、轨迹质量差。**先初始化到工作空间中心准备位，再发工作目标。**

```bash
# 准备位（手指朝前，安全高度；单位四元数 = 朝前）
ros2 topic pub --once /target_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: torso_link}, \
   pose: {position: {x: 0.28, y: 0.15, z: 0.20}, \
   orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}}}"

# 观察手臂到位（位置<3cm && 姿态<5°，观测 /joint_states 计算）后再发工作目标
```

### 8.4 外部调用协议

> ⚠️ **RL 部署是「单目标到位」原子模型，流式 2 点轨迹，不是高频伺服多目标积压。** 上层必须**等上一个目标到位后再发下一个**。

- **单臂串行**：同一臂上一次到位完成前不要发新目标（Action 在途 goal 会被 REJECT）
- **域外目标 fail fast**：goal 超出球域时不转发 `/target_pose`，**立即**返回 `result_code=1`（别再等 `exec_timeout`）
- **到位判定**：观测 `/joint_states` 计算末端位姿与目标误差；位置<3cm 且 姿态<5° 视为到位
- **连续目标**：每次新目标下发，`rl_policy_node` 会把积分累积基准重置到当前真机位再追赶，无需人工干预
- **流式语义**：rl_policy 每帧 2 点替换、robot 逐点消费（同为 50Hz），`robot_interface_node` 在流式替换时跳过 p0（机器人已在彼处）直接从 p1 下发
- **停止**：`/soft_stop` 服务或 launch Ctrl-C（先缓降失能），不要 pkill/kill -9（瞬间失能坠落）

## 9. 交付验证

### 9.1 仿真侧（训练门控口径，开发机 Isaac 侧）

| 指标 | 达标值 | 交付实测 |
|------|--------|---------|
| 到位率（eval 基线） | ≥90% | **90.9%**（208 episodes，云端 50k 训练 best 模型） |
| mean 位置误差 | 容差 3cm | 4.34cm（有提升空间） |
| mean 姿态误差 | 容差 5° | 9.05° |
| 到位步数 | — | 11.2 步 |

### 9.2 真机侧（用户实机确认）

- 新基线 ONNX（iter 49600）**真机部署验证通过、效果好**（球域内目标 Accepted 正常，Arm 平滑趋近目标）
- NX 端模型 + 契约三脚本 + smoke 脚本已部署就位（MD5 校验通过）
- 工作区外扩 `ws_pad_m 0→0.05` 真机实测验证通过后固化为启动默认

## 10. 注意事项

1. **frame_id 必须为 `torso_link`**
2. **必须发送完整四元数**，无自动朝向兜底；**朝前 = 单位四元数**（不是参考项目的 q_base！）
3. **先初始化 home/准备位**再下发工作目标（见 8.3），避免下垂奇异起点
4. **单臂串行调用**，等到位再发下一个（见 8.4）
5. **目标须在球域内**（见 4.4），超域目标被拒绝执行（Action 立即 `code=1`；topic 直发被策略安全层忽略）；`ws_pad_m` 外扩会同时放宽半径与角度边界
6. **RMW 必须 CycloneDDS**；NX 必须 source 嵌套工作区 install + onnxruntime/SDK2 库路径
7. **真机需 `-DG1_REAL_ROBOT=ON` 编译**，否则 sim 模式无 DDS 下发
8. **`velocity_limit_rad_s` 语义与旧项目不同**（锚定实测增量），默认 3.0 才提得起臂
9. **conda base py3.13 会抢 python3**：launch 内 rl_policy 已绝对路径免疫，手动跑 target_publisher 需 `conda deactivate`

## 11. 常见问题排查

| 现象 | 排查 | 根因/处理 |
|------|------|------|
| 发目标无反应 | `ros2 topic info /target_pose` | 话题名错 / 节点挂 / DDS 域不一致 |
| 机械臂不动且告警"超出球域" | 检查目标半径/角度 | 目标不在球域内，安全层忽略；调回范围内（见 4.4） |
| action 卡 Waiting | `echo $ROS_DOMAIN_ID` 对比 | DDS 域不匹配 |
| 上电后发远目标动作怪异 | 检查是否先初始化 home 位 | 下垂奇异起点；先发 8.3 的准备位 |
| 到位后抖动 / 偶发震颤 | 观察 `/joint_states` | 见 §15 已知问题（未解决）；已回退常量持位版 |
| launch 报 `Package 'g1_arm_controller_rl' not found` | 看 source 路径 | source 了主工作区，包装在嵌套工作区；改 source 嵌套 install |
| 手动跑脚本报 `rclpy._rclpy` 找不到 | `conda deactivate` | conda base py3.13 抢 python3 |

## 12. 功能包目录结构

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
│   ├── target_publisher.py        # 目标下发调试工具（随机/指定/角点/action 串行）
│   ├── demo_goals.sh              # 定点序列演示（固定 SEQ 表，--check 先自检球域）
│   └── smoke_action_arrival.py    # /arm_move 到位判定冒烟（本机 sim 四场景）
└── urdf/g1_d.urdf                 # 机器人描述
```

## 13. 关键数字速查

| 项目 | 值 |
|------|-----|
| 策略观测维度 | 28（q_norm 7 + dq 7 + ee_pos_torso 3 + ee_quat 4 + goal_pos 3 + goal_quat 4） |
| 策略动作维度 | 7（Δq 位置增量） |
| 控制频率 | 50 Hz |
| 命令限速默认 | 3.0 rad/s（锚定实测增量语义） |
| 球域外扩默认 | `ws_pad_m` 0.05 |
| 到位标准 | 位置 < 3 cm 且 姿态 < 5° |
| 目标球域 | 半径 0.11~0.37m × 仰角 ±60° × 方位角 (-30°,+100°)，心=shoulder_pitch torso 位（外扩后半径 0.06~0.42） |
| 控制关节 | 左臂 7 关节（shoulder_pitch/roll/yaw, elbow, wrist_roll/pitch/yaw），DDS 索引 15-21 |
| 末端参考点 | `left_wrist_yaw_link` 本体原点（无 site 偏移） |
| 默认模型 | `g1d_arm_reach_policy.onnx`（Isaac 新基线） |
| 交付边界 | 单目标到位 ✅ / 高频连续跟踪 ❌ |

## 14. 真机测试链路速查（完整）

> 部署/测试：**代码改到 NX 后必须先同步源码 + `colcon build -DG1_REAL_ROBOT=ON` 重建 install**，
> 否则跑的是旧二进制。

### 14.1 前置：源码同步 + 重建（NX 已在线 `g1-robot`）

```bash
# ① 开发机：只改了 C++ 时同步两份源文件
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
> （非主工作区 `~/qs_arm_vision/`）。主工作区另有 `g1_d_arm_controller` 现役栈，互不干扰，勿混。

### 14.2 NX 环境 + 启动栈

```bash
ssh g1-robot
source ~/qs_arm_vision/src/G1D_Arm_isaac_RL_ws/install/setup.bash   # 嵌套 ws install
conda deactivate                                                     # 防 conda base py3.13 抢 python3
ros2 launch g1_arm_controller_rl real_robot.launch.py robot_mode:=real
```

### 14.3 验证链路起来（另开 NX 终端）

```bash
ros2 node list          # 应有 robot_interface_node / rl_policy_node / arm_move_action_server / robot_state_publisher
ros2 topic hz /joint_states   # ~50Hz
```

### 14.4 控制命令

```bash
# 方式A：topic 直发目标（无到位反馈，适合单发/测试）
ros2 topic pub --once /target_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: torso_link}, \
   pose: {position: {x: 0.28, y: 0.15, z: 0.20}, \
   orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}}}"

# 方式B：Action 控制（等到位返回 result_code；0=到位 / 1=未进入执行（策略未启动或目标超出球域）/ 2=取消 / 3=执行超时）
ros2 action send_goal /arm_move g1_arm_controller_rl/action/ArmMove \
  "{target_pose: {header: {frame_id: torso_link}, \
   pose: {position: {x: 0.28, y: 0.15, z: 0.20}, \
   orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}}}}"
```

> **动作语义**：`target_pose` 的 position 是 torso 系偏移，orientation 是末端（**`left_wrist_yaw_link`**）
> 四元数（w>0）。X=前方 / Y=左（左臂为正）/ Z=上方。

### 14.5 目标下发调试工具

```bash
# NX 部署目录脚本：发目标（--random 周期 / --pos 指定 / --action 串行走 action）
python3 $R/scripts/target_publisher.py --once --pos 0.28 0.15 0.20 --quat 1 0 0 0

# action 模式：串行发 N 个球域随机目标，逐个打印到位结果 + 成功率汇总
# （等到位才发下一个 = 单臂串行语义；演示录制 / 真机到位率统计用）
python3 $R/scripts/target_publisher.py --action --count 10

# 定点序列演示（固定 10 点：准备位 → 上下/左右/内外 → 外沿 → 姿态变化 → 回位）
# 可复现、可上镜；与上面的随机统计互补
bash $R/scripts/demo_goals.sh --check    # 先自检：每点是否在球域内/姿态角是否超界
bash $R/scripts/demo_goals.sh            # 跑全部 10 点（等到位结果再发下一个）
bash $R/scripts/demo_goals.sh 1-5        # 只跑第 1~5 行（试跑 / 分段录制）
```

> 改演示点只改 `demo_goals.sh` 里的 `SEQ` 表（每行 `x y z roll° theta°`）；四元数由
> `deploy_contract.quat_from_rx_rz` 现算，**不要手写四元数**。改完先 `--check`
> —— 域外点会被 action server 球域预检立即拒成 `result_code=1`（见 §4.4）。

### 14.6 震颤观测（持位稳定性专项，异常排查用）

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

### 14.7 停止 / 安全

```bash
# 软停（缓降到 hang + 失能，~4s）：程序化触发 或 launch 终端 Ctrl-C
ros2 service call /soft_stop std_srvs/srv/SetBool "{data: true}"
# 注意：Ctrl-C 别连按两次（第二次强制退出跳过软停）
```

## 15. 已知问题与待办（🔴）

- **偶发震颤（未根治）**：曾试「complete 后发实测位 + 300ms 超时 hold」致**渐强不收敛**自激振荡；
  09-02 **已回退为常量持位版**（`hold_positions_ = 轨迹末点常量`，不追实测）并部署 NX。
  参考项目（无震颤）为「积分器 q_target + 到位冻结 target_freeze_enable + 命令锚定绝对值」，
  本项目为「实测位锚定 + 无冻结」→ **根治方向 = 策略侧到位冻结**（rl_policy_node.py 移植
  `target_freeze_enable`，冻结 q_cmd 给伺服恒定目标）。
  🔴 待办：先验证常量持位是否回到「少量偶发、不渐强」；若仍震再上策略侧到位冻结。

---

*训练侧重构与部署物产出见 `src/g1d_rl/`；开发背景、RL 决策与训练细节见仓库根 `CLAUDE.md` + `PROGRESS.md` + `docs/`。*