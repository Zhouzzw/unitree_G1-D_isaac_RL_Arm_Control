# G1D 单臂 Reaching 强化学习项目工程总览

> 文档版本：2026-09-11
>
> 数据口径：以仓库当前代码、ADR、校准报告、训练健康记录和已记录实验结果为准。正文中的 `[待补充]` 表示仓库没有可核验数据，不使用典型值替代。

## 1. 项目概述

G1D 七自由度左臂在 Isaac Lab ManagerBased 环境中执行末端 reaching：策略根据关节状态、末端位姿和随机目标位姿输出关节位置增量，使末端同时满足位置与姿态到位判据。

训练采用 rsl_rl PPO，目标位姿位于肩心球形厚壳与角度扇带内；策略通过 ONNX 导出，经 ROS2/NX 节点以 50Hz 关节空间流式控制迁移到真机。

工程形态为 `src/g1d_rl` 独立环境包、`g1_arm_controller_rl` ROS2 执行包，以及“checkpoint → ONNX → ROS2 → DDS → G1-D 电机”的部署链路。任务注册名为 `G1DArm-Reach`。

## 2. 核心配置规格

### 2.1 环境配置

| 配置项 | 数值 | 设计动机 |
|---|---:|---|
| 被控对象 | G1D 左臂，7 DOF，fix-base；末端 `left_wrist_yaw_link` | 固定底座消除躯干自由度对 reaching 的干扰；对象与参考 MuJoCo 任务一致。来源：ADR 0001/0002。 |
| 仿真步长 `sim.dt` | 0.005 s | 以 5ms 物理步运行，并使 4 个物理步构成一个控制周期。 |
| decimation | 4 | 将策略控制频率与物理积分频率解耦；`0.005 × 4 = 0.02s`。 |
| 控制周期/频率 | 0.02 s / 50 Hz | 与真机策略节点、执行节点和 DDS 控制节拍对齐。 |
| episode 时长 | 8.0 s | 与 `resampling_time_range=(8.0,8.0)` 对齐，每 episode 采样一次目标。 |
| 默认训练并行环境数 | 1024 | 配置默认值，可由 `--num_envs` 覆盖；RTX 4060 Ti 8GB 需按显存调整。 |
| 50k 实验并行环境数 | 4096 | 2026-08-29 云端 RTX 4090 实验实际配置，不是本地默认值。来源：PROGRESS 2026-08-29。 |
| 终止条件 | 仅 `time_out`，8s 超时；无提前成功终止 | 统一每个 episode 的数据长度，成功作为奖励和评估事件而非环境提前结束。 |
| 关节限位 | 7 关节各自限位，单位 rad | 训练动作和部署安全层共享同一组限位；位置目标写入 PD 前 clip。 |
| 关节 PD | kp=[200,200,80,120,40,40,40]；kd=[5,5,3,3,1.5,1.5,1.5] | 继承参考 XML 的分级执行器参数；近端高负载关节增益较高，腕部较低。 |
| 动作维数 | 7 | 一维对应一个受控关节，顺序为 shoulder pitch/roll/yaw、elbow、wrist roll/pitch/yaw。 |
| 动作类型 | Δq 关节位置增量，`clip(current_q + scale × action)` | 0 动作表示保持当前位形，不漂回 default；语义与部署节点一致。 |
| 原始动作范围 | `[-1,1]^7` 约定 | 统一网络输出到增量映射；最终位置目标再受关节限位钳制。 |
| `scale` / `dq_max` | 0.15 rad/控制步 | 限制单步关节位移，兼顾到位速度和 PD 可跟踪性。 |
| 动作延迟 | 每 env reset 采样 `d∈{0,1,2}` 控制步；最大 40ms | FIFO 模拟真机 DDS/执行响应滞后；首 d 步保持原位。 |
| 观测总维数 | 28 | 7+7+3+4+3+4，训练、评估、ONNX、部署共用契约。 |
| `q_norm` | 7 维，`(q-q_low)/(q_high-q_low)` | 消除不同关节角范围差异；输入不是原始 rad。 |
| `dq` | 7 维，关节速度 rad/s，未额外缩放 | 保留接近、超调和保持状态的速度反馈。 |
| `ee_pos` | 3 维，`(body_pos_w-root_pos_w)/0.5` | 使用 torso 系单偏移；0.5m 使末端和目标位置处于同一输入尺度。 |
| `ee_quat` | 4 维，归一化并翻转到 `w>0` | 避免欧拉角万向锁和 q/-q 双表示；误差用最短旋转角。 |
| `goal_pos` | 3 维，目标 torso 系位置 `/0.5` | 与 `ee_pos` 同坐标系、同尺度，便于直接比较。 |
| `goal_quat` | 4 维，`Rx(roll)·Rz(theta)`，归一化到 `w>0` | 保持训练命令、评估目标和部署目标的姿态表示一致。 |
| 观测顺序 | `[q_norm(7), dq(7), ee_pos(3), ee_quat(4), goal_pos(3), goal_quat(4)]` | 固定接口顺序；`test_obs_replication.py` 对活环境逐位校验。 |
| policy/critic 观测 | 同构 28 维，无特权 critic 信息 | 评估和部署只依赖实际可获得状态，避免特权信息造成迁移落差。 |

来源：`default_env_cfg.py`、`mdp/actions.py`、`mdp/observations.py`、`deploy_contract.py`、ADR 0003/0004。

### 2.2 奖励函数

每项函数返回每个 env 的原始标量，权重由 `RewTermCfg.weight` 承载，环境求加权和。权重主要沿用参考项目配置；仓库没有独立消融实验时，精确量级依据写 `[待补充]`。

| 名称 | 权重 | 函数语义 | 设计动机 |
|---|---:|---|---|
| `reach_pos_l2` | -1.0 | `||ee_pos-goal_pos||²` | 位置是主任务误差；平方对大误差提供更强梯度。-1.0 的独立标定依据 `[待补充]`。 |
| `reach_orient_l2` | -0.3 | `orient_err²`，`orient_err=2 acos(|q1·q2|)` | 姿态作为次级连续误差，权重低于位置以免大姿态范围压过位置收敛；消融依据 `[待补充]`。 |
| `action_l2` | -0.01 | `mean(action²)` | 抑制过大关节增量但不取代任务项；小权重的独立取舍依据 `[待补充]`。 |
| `action_rate` | -0.6 | `mean((action-prev_action)²)` | 直接约束命令突变，类似控制中的变化率/阻尼项；比 action_l2 更重是为了优先抑制抖动，具体消融依据 `[待补充]`。 |
| `path_penalty` | -0.01 | `dq_max × sum(abs(action)) × (1-success)` | 途中惩罚关节路径长度以抑制绕路；成功后豁免，避免到位后继续为路径项反复扰动。权重依据 `[待补充]`。 |
| `joint_out_of_bound` | -5.0 | 任一关节越过限位则返回 true | 作为硬约束信号；动作 clip 是第一道保护，奖励项覆盖其他越界状态路径。量级依据 `[待补充]`。 |
| `near_bonus` | +5.0 | `clamp(0.05-pos_err,min=0)`，线性非负 | 3cm 附近仍保留稳定梯度；相较平方形式避免近场梯度变弱而形成平台。权重消融依据 `[待补充]`。 |
| `success_bonus` | +2.0 | `pos_err<0.03m` 且 `orient_err<0.0873rad` 的布尔奖励 | 为同时满足位置和姿态的稀疏事件提供明确终点信号；与验收判据同源。量级依据 `[待补充]`。 |

到位阈值为位置 `<3cm`、姿态 `<0.0873rad`（约 5°）。奖励中的成功不提前终止 episode，只参与 `path_penalty` 豁免和 `success_bonus`。

### 2.3 目标采样域

| 参数 | 数值 | 设计动机/定稿依据 |
|---|---:|---|
| 采样模式 | 肩心球形厚壳与仰角/方位角扇带交集 | 旧盒采样包含物理不可达区域；球域更贴合臂的工作空间。ADR 0003。 |
| 球心 `center` | `(0.0039563,0.10022,0.24778)m`，torso 系 | `g1_left_arm.xml` 的 shoulder pitch 关节 torso 系位置。 |
| 半径 `r` | `[0.11,0.37]m` | IK 校准建议：`r_min=P95≈0.110m`、`r_max=P5≈0.370m`，避开内折和臂展外圈。 |
| 仰角 `el` | `[-1.0472,1.0472]rad`，约 `[-60°,+60°]` | 2026-08-26 拍板扩带；2744 点补扫位置可达率 98.0%。 |
| 方位角 `az` | `[-0.52,1.75]rad`，约 `[-30°,+100°]` | 左前半球扇带；校准报告未给出需要收窄的方向失败带。 |
| 指向角 `theta` | `[-1.5708,1.5708]rad`，±90° | 姿态采样保持原范围；位置校准不替代姿态范围决策。 |
| 开合角 `roll` | `[-1.5708,1.5708]rad`，±90° | 与 theta 共同构成 `Rx(roll)·Rz(theta)`。 |
| 采样方式 | `r/el/az` 各自 uniform；姿态角 uniform | 代码直接在各参数区间采样；未额外做球面面积加权。 |

IK 校准报告（`docs/workspace_calibration.md`）：31434 个位置栅格点中 24740 个收敛，整体 78.7%；初值球域可达率 88.0%；旧盒随机 100000 点的 IK 不可达率 29.8%。校准只表示关节限位内运动学可达，不含自碰撞；位置可达不等于位置和姿态联合可达。±90° 姿态联合可行率均值为 28.0%。

### 2.4 课程学习

课程由 `TargetPoseCommand` 每控制步维护全局步数并查表切换。默认预算为 `50000 iter × 24 steps/env = 1.2M` 全局控制步。

| 阶段 | 进入全局 step | 约对应 iter | 目标变化 | 姿态跳变上限 | push |
|---:|---:|---:|---|---:|---:|
| 0 | 0 | 0 | 静态目标 | 0 | 0 |
| 1 | 200000 | 8333 | 参数域内相邻跳变，位置 0.02m，0.5Hz | 0.3rad | 0 |
| 2 | 500000 | 20833 | 相邻跳变，位置 0.05m，0.67Hz | 0.4rad | 0 |
| 3 | 800000 | 33333 | 相邻跳变，位置 0.15m，0.83Hz | 0.5rad | 0.15×effort limit |
| 4 | 1000000 | 41666 | 全范围重采样，0.5Hz | 0.5rad | 0.30×effort limit |

位置跳变在球参数域内扰动并 clamp，姿态使用随机轴小旋转；push 实时读取当前课程阶段，因此课程和扰动共用阶段状态。`G1D_CURRICULUM_SCALE` 缩放全部阶段阈值；冒烟可设 `1e-6`，默认 `1.0`。

### 2.5 Domain Randomization

| 随机项 | 随机区间/时机 | 作用对象 | 对应真实现象 |
|---|---|---|---|
| 非腕 link 质量 | scale `[0.8,1.2]`，reset 时随机，重算 inertia | 6 个臂 link：肩 pitch/roll/yaw、elbow、wrist roll/pitch | 连杆质量、装配和惯量差异。 |
| 末端 link 质量 | scale `[0.8,3.0]`，reset 时随机，重算 inertia | `left_wrist_yaw_link` | 夹爪/末端附加负载；实现为独立区间近似，不是级联乘积。 |
| PD stiffness | scale `[0.8,1.2]`，reset 时随机 | 全关节 | 电机、减速器和控制参数公差。 |
| PD damping | scale `[0.8,1.2]`，reset 时随机 | 全关节 | 真机阻尼/速度增益差异。 |
| 关节摩擦 | absolute `[0.0,0.5]N·m`，reset 时随机 | 全关节 | 温度、磨损、润滑变化；USD 基线为 0，故采用 abs。 |
| 动作延迟 | `U{0,1,2}` 控制步，reset 时按 env 随机 | 动作 FIFO | DDS 50Hz 通信和执行响应滞后；每步约 20ms。 |
| 关节力矩 push | interval `[5,8]s`；随机 1～2 关节；持续 2 步=40ms | 全关节 effort buffer | 外力、碰撞或线缆扰动；stage0～2 不推，stage3/4 渐进启用。 |

训练默认启用上述 DR。Play/eval 关闭质量、PD、摩擦随机化，动作延迟设 0；push 因 stage0 门控为 0。

## 3. 训练配置

### 3.1 PPO 与网络

| 配置项 | 数值 | 说明 |
|---|---:|---|
| 算法 | rsl_rl PPO | 通过 `RslRlVecEnvWrapper` 接入 ManagerBased 环境。 |
| rollout 步数 | 24 steps/env | 每次更新采集 24 个控制步，也是课程 step→iter 的换算分母。 |
| 最大迭代轮数 | 50000 | 50k 训练实验配置值。 |
| checkpoint 间隔 | 100 iter | 原生 `OnPolicyRunner` 保存 `model_<iter>.pt`。 |
| actor/critic 隐层 | `[512,256,128]` | actor、critic 均为三层 MLP。 |
| 激活函数 | ELU | `BasePPORunnerCfg` 配置值。 |
| actor 初始高斯标准差 | 1.0 | 训练分布参数；ONNX 导出使用确定性 mean。 |
| 观测归一化 | false | 任务已对 q 和位置做固定归一化，empirical normalization 关闭。 |
| critic 输入 | 与 policy 同为 28 维 | `obs_groups` 同构，无额外特权输入。 |
| value loss coef | 1.0 | PPO value loss 权重。 |
| clipped value loss | true | 使用截断 value loss。 |
| clip param | 0.2 | 限制单次 PPO 更新幅度。 |
| entropy coef | 0.01 | 保留探索。 |
| learning epochs | 5 | 每批数据重复学习 5 遍。 |
| mini-batches | 4 | 每批数据分成 4 个小批次。 |
| learning rate | `1.0e-3` | PPO 优化器学习率，配置使用 adaptive schedule。 |
| gamma | 0.99 | 折扣因子。 |
| lambda | 0.95 | GAE 参数。 |
| desired KL | 0.01 | adaptive 学习率的目标 KL。 |
| max grad norm | 1.0 | 梯度裁剪上限。 |
| 优化器类型 | `[待补充]` | 当前 agent cfg 未显式给出独立 optimizer 类型字段。 |

### 3.2 Play 与训练配置差异

| 项目 | 训练配置 | Play/eval 配置 | 原因 |
|---|---|---|---|
| 目标课程 | `curriculum_enable=True` | `False` | 评估目标在 episode 内固定，建立可复现口径。 |
| 课程阶段 | 5 阶段推进 | 固定 stage0 语义 | 避免评估过程中目标跳变和 push 改变指标。 |
| 动作延迟 | FIFO `U{0,1,2}` | `delay_max_steps=0` | 评估策略本身的基础能力，不混入训练扰动。 |
| 质量随机化 | 开启 | 关闭 | 固定物理参数，便于 checkpoint 间公平比较。 |
| PD 增益随机化 | 开启 | 关闭 | 同上。 |
| 摩擦随机化 | 开启 | 关闭 | 同上。 |
| push | 随课程 stage3/4 开启 | stage0 `push_scale=0` | 评估不引入课程扰动。 |
| 初始关节位形 | full 安全子空间随机 | home，随机化关闭 | 对齐 ≥90% 基线的确定性初始条件。 |
| 环境数 | 默认 1024，可覆盖 | 默认 16，可覆盖 | Play 侧以评估资源和可视化为主。 |

≥90% 基线定义：Play cfg、首次成功率、每个 episode 内首次达到 `位置<3cm 且姿态<5°` 即成功；200 episodes 的历史基线为 2026-08-29 记录的 90.9%。

best 选择按 ADR 0005 由训练后独立执行 `eval_select_best.py` 完成：遍历 `model_*.pt`，以 Play 评估成功率优先、mean reward 并列决胜，复制最优 checkpoint 为 `model_best.pt`。

## 4. Sim2Real 策略

### 4.1 已覆盖的域差

| 域差 | 覆盖方式 | 证据/边界 |
|---|---|---|
| 几何和关节链差异 | 复用参考 `g1_left_arm.xml` 与 STL 转 USD | ADR 0002；保留 7 关节、末端 link 和参考物理参数。 |
| PD 参数差异 | kp/kd 分级配置；训练期 ±20% 随机化 | `unitree_g1d.py`、ADR 0004。 |
| 连杆和末端负载差异 | 质量与惯量 reset 随机化 | 非腕 `[0.8,1.2]`，腕部 `[0.8,3.0]`。 |
| 摩擦差异 | 训练期绝对摩擦 `[0,0.5]N·m` | USD 基线为 0 时使用 abs。 |
| 通信/执行延迟 | 动作 FIFO 延迟 0～2 控制步 | 训练 `DelayedJointDeltaPositionAction`；Play 关闭以测基础能力。 |
| 目标切换语义 | 课程从静态到相邻跳变再到全范围转移 | 对齐部署侧执行中替换目标的使用方式。 |
| 外界短时扰动 | stage3/4 关节 torque push | 1～2 关节、2 控制步，强度按 effort limit 缩放。 |
| 输入/输出契约差异 | deploy contract 统一 28 维 obs、7 维动作、限位和尺度 | `test_obs_replication.py` 2026-08-25 三项全绿：限位、obs、动作语义。 |

### 4.2 未覆盖的域差

- 目标姿态 ±90° 的位置和姿态联合可行性没有通过 IK 预检过滤；校准报告中的联合可行率均值为 28.0%。
- 校准 IK 不含自碰撞；训练场景的碰撞边界与真机接触/碰撞动力学不等价。
- 未实现观测噪声、传感器偏置、TF 延迟或状态丢帧的显式随机化。
- 未实现电机电流/力矩反馈闭环，策略输入只有关节位置、速度、末端位姿和目标位姿。
- 未实现温度随时间变化、电池电压、网络抖动、丢包或 DDS 队列拥塞的随机模型。
- 当前目标为静态或课程跳变目标，不是连续动态目标跟踪。

### 4.3 Play 与部署口径对齐

Play/eval 从 registry 显式加载 `play_env_cfg_entry_point`，使用 home 初始位形、关闭课程和 DR；评估通过观测张量解包计算末端位置/姿态误差。部署使用同样的 28 维字段、位置尺度、四元数规范化和到位阈值；策略输出均为确定性 actor mean。

部署侧额外存在安全和执行层：目标球域过滤、关节限位 clip、每拍速度限幅、2 点流式轨迹替换和位置 PD 下发。因部署侧动作限速和硬件执行误差，真机到位率不能由仿真成功率推定。

## 5. 部署链路

当前仓库没有 KDL/wdls 笛卡尔求解器，也没有在线 IK 层。`calibrate_workspace.py` 中的 DLS 仅用于离线工作空间校准。实际部署为关节空间 Δq 流式控制和位置模式 PD。部署物同步与真机编译由 `scripts/deploy_to_nx.sh` 一键完成（本地 sim 编译 → rsync 部署包+onnx → NX real 编译）。

| 步骤 | 数据流/处理 | 频率与延迟量级 |
|---|---|---|
| 1. 目标输入 | `/target_pose` `PoseStamped`，目标位置按 torso 系解释；目标球域过滤 | 上游事件触发；随机发布器默认间隔 12s，首发延迟 0.5s。 |
| 2. 状态输入 | `robot_interface_node` 从 DDS `rt/lowstate` 读取 7 关节位置/速度，发布 `/joint_states`；TF 提供 torso→末端变换 | 执行节点和策略节点约 50Hz；状态新帧后发布。 |
| 3. 组装观测 | `deploy_contract.compose_obs` 生成 28 维 `[q_norm,dq,ee,goal]` | 策略控制循环 50Hz；组装为本地 numpy 运算，量级 `[待补充]`。 |
| 4. ONNX 推理 | onnxruntime CPU 单线程，MLP `[512,256,128]`，输出 7 维确定性动作 mean | 50Hz；代码注释记录推理远小于 1ms，实测端到端延迟 `[待补充]`。 |
| 5. 增量及限速 | `dq=0.15×action`；按 `velocity_limit_rad_s` 限制每拍增量，默认 3.0rad/s；锚定当前实测 q | 50Hz；默认每拍速度限幅对应 `3.0×0.02=0.06rad`。 |
| 6. 关节限位 | `q_cmd=clip(q_measured+dq_step,Q_LOW,Q_HIGH)`；执行层再检查软限位 | 50Hz；限位检查与消息接收同步。 |
| 7. 轨迹发布 | 发布 `/planned_joint_trajectory_L`，2 点：p0 当前实测位、p1 命令位，p1 时间戳 +0.02s | 50Hz；每帧新轨迹执行中替换，跳过 p0 直接执行 p1。 |
| 8. 执行层处理 | `robot_interface_node` 校验、插值、缓存；RL 2 点快照旁路传统速度硬拒绝 | 控制定时器 50Hz；插值点按控制频率生成。 |
| 9. 电机下发 | real 模式 `G1ArmSdkBridge` 通过 Unitree SDK CycloneDDS 写 `rt/lowcmd`，位置模式 `q` + 分级 kp/kd，其他关节锁定 | 50Hz；DDS/电机链路实际端到端延迟 `[待补充]`。 |
| 10. 状态回传 | 读取 `rt/lowstate`，发布关节状态，供下一次策略观测 | 约 50Hz；丢失新状态时跳过本次发布。 |

### 5.1 Action 接口（`/arm_move`）

上层可通过 `g1_arm_controller_rl/ArmMove` Action 下发到位目标，节点内部转发到 `/target_pose` 主接口，语义与直接发布一致。

| 项 | 说明 |
|---|---|
| goal | `target_pose: PoseStamped`，`frame_id=torso_link`；position/orientation 描述 `left_wrist_yaw_link` 本体原点位姿（单位四元数，朝前=w=1） |
| 到位判定 | 订阅 `/tf` `/tf_static`，自算 `torso_link←left_wrist_yaw_link` 末端位姿 vs 本 goal 目标：**位置 `<3cm` 且姿态 `<5°`（`2·acos\|dot\|`，非单位四元数归一化兜底）连续 3 拍命中**（20Hz 轮询 ≈150ms）才返回成功 |
| 球域预检 | goal 接收时先按训练球域（含 `ws_pad_m`）自检，域外**不转发** `/target_pose`、立即返回 `1`——否则 `rl_policy_node` 会静默保持旧目标，而它的保持轨迹会让「首帧轨迹=策略已启动」判据误判，只能白等满 `exec_timeout` 才报 `3`（2026-09-18 修） |
| 容差注入 | `pos_tol_m` / `orient_tol_rad` / `torso_frame` / `ee_frame` / 球域几何由 launch 从 `deploy_contract.py` 注入（单一来源，与训练 `success_bonus`、`eval_reach` 同口径） |
| `result_code` | `0` 到位 / `1` 未进入执行（策略未启动 或 目标超出球域）/ `2` 取消 / `3` 执行超时（策略已启动但超时未到位） |
| 口径差异 | 真机「连续 3 拍」与 eval「episode 内首命中即成功」的差异是有意设计：eval 统计成功率，真机防单拍掠过容差球误判 |
| 验证 | 本机 sim 冒烟 4 PASS：T1 同位置→SUCCESS / T2 球域内远点→EXEC_TIMEOUT / T3 无轨迹→PLANNING_TIMEOUT / T4 域外→PLANNING_TIMEOUT（立即，2026-09-18）；NX 真机 `send_goal` → `result=0`（2026-09-11） |

执行层还包含 soft stop：启动时在使能前标定自然下垂 hang 位；SIGINT 时以 0.5rad/s 上限缓降，随后约 2s 将 weight 从 1 降到 0。该功能是安全退出链路，不是 reaching 控制器。

## 6. 量化结果

| 指标 | 数值 | 来源与口径 |
|---|---:|---|
| 任务维度 | 7 DOF / 28 obs / 7 action | 当前配置与 deploy contract。 |
| 物理步/控制步 | 0.005s / 0.02s | 当前 `sim.dt`、decimation。 |
| 云端训练规模 | 4096 envs × 49955 iter | 2026-08-29 云端 4090 训练记录；训练完成，无 NaN/OOM。 |
| 训练累计环境步 | 约 614.4M | 2026-08-25 记录的 50k 本地 512 env 训练；与 4096 云端实验不是同一运行，应分开解释。 |
| 云端训练吞吐 | 约 11 万 steps/s | `training_health_check.md`/2026-08-29 云端记录；硬件为 RTX 4090。 |
| 本地训练吞吐 | 约 32～35k steps/s（中期） | 2026-08-24 本地 512 env 中期记录；不是云端数值。 |
| 训练迭代数 | 49955（云端最终记录） | PROGRESS 2026-08-29；最终 checkpoint `model_49954.pt`。 |
| reward 进入平台的观测点 | iter 约 27406 时 reward 约 12～13 | 2026-08-24 本地 512 env 中期记录；同时记录 `reach_pos_l2≈-0.002`，这是平台观测点，不是严格收敛证明。 |
| 课程阶段 | 0～4 全部推进 | 2026-08-29 云端日志记录；阶段阈值见第 2.4 节。 |
| 云端最终 reward | +13.45 | 2026-08-29 训练记录；为训练 reward，不是 Play 成功率。 |
| 云端最终 success_bonus | +1.54 | 2026-08-29 训练记录。 |
| 云端最终 reach_pos_l2 | -0.004 | 2026-08-29 训练记录。 |
| Play 首次成功率 | 90.9% / 208 episodes | 2026-08-29 新基线记录；Play cfg，位置 3cm、姿态 5°，达到 ≥90% 门槛。 |
| Play 平均位置误差 | 4.34cm | 同一 2026-08-29 评估记录；注意平均误差可高于 3cm，而首次成功率仍按 episode 首次命中统计。 |
| Play 平均姿态误差 | 9.05° | 同一 2026-08-29 评估记录。 |
| Play 平均到位步数 | 11.2 步 | 同一 2026-08-29 评估记录；每步 20ms。 |
| best checkpoint | iter 49600 | ADR 0005 实现验证；训练后 Play-eval 成功率优先挑选，和人工选择一致。 |
| ONNX/PyTorch 最大误差 | `5.34e-05` | 2026-08-29 model_best 导出一致性验证；小于 `1e-4` 门槛。 |
| 观测/限位/动作对表 | `6.3e-08` / `1.19e-07` / `0` | 2026-08-29 课程+DR 后首次对表记录；三项全绿。 |
| 部署模拟链路 | 7154 条轨迹，零拒绝 | 2026-08-25 本机 sim 冒烟；不是 NX 真机成功率。 |
| NX 真机到位率 | `[待补充]` | 当前记录为定性“效果好/验证通过”，没有统计 episode 数和成功率。 |
| NX 真机端到端延迟 | `[待补充]` | 仓库没有可核验测量。 |
| action 真实到位判定 | NX 真机 `send_goal` → `result=0`（2026-09-11） | TF 真实位姿（位置<3cm 且姿态<5° 连续 3 拍）+ 执行超时 code=3；统计到位率仍 `[待补充]`。 |

量化结果中的本地 512 env 训练、云端 4096 env 训练、Play 评估和真机验证属于不同实验/阶段，不能直接将其吞吐或 reward 混为同一条曲线。

## 7. 项目亮点

1. **做法**：以 shoulder_pitch 为球心建立厚壳目标域，并用 DLS IK 校准半径和角度，最终采用 `r=[0.11,0.37]m`、`el=[-60°,60°]`、`az=[-30°,100°]`。
   **对比基准**：旧盒采样 `x/y/z` 轴向独立均匀采样。
   **带来的价值**：旧盒 100000 点的 IK 不可达率为 29.8%，最远角距肩 0.586m；新定稿位置域补扫可达率为 98.0%。这些数字是位置 IK 口径，不等同于姿态联合可达率。来源：ADR 0003、`workspace_calibration.md`。

2. **做法**：把训练目标从 episode 内静态命令扩展为 5 阶段步数驱动课程，并同步加入动作延迟、质量、PD、摩擦和 push DR。
   **对比基准**：改造前只有 `N(0,0.02rad)` 初始位形扰动，未覆盖动作延迟、质量、增益、摩擦和动态目标切换。
   **带来的价值**：训练日志显示 2026-08-29 云端实验从 stage0 推进到 stage4，4096 envs、49955 iter 无 NaN/OOM；该结果证明训练链路稳定运行，但不单独证明每个 DR 项的因果增益。来源：ADR 0004、训练记录。

3. **做法**：将训练、评估、导出和部署统一为 28 维观测/7 维动作契约，并用 `test_obs_replication.py` 对活环境逐项比对。
   **对比基准**：部署侧重复维护观测尺度、末端偏移和关节顺序的常见多份实现。
   **带来的价值**：2026-08-29 对表结果为限位误差 `6.3e-08`、观测误差 `1.19e-07`、动作语义误差 `0`；ONNX 与 PyTorch 最大误差 `5.34e-05`。来源：部署 README、模型导出记录。

4. **做法**：训练结束后遍历所有 checkpoint，用 Play 配置按成功率优先、reward 并列决胜选出 `model_best.pt`，并修复连续评估时 inference tensor 的 reset/step 上下文问题。
   **对比基准**：以训练 reward 均值作为 best 判据；训练 reward 同时受课程和 DR 影响。
   **带来的价值**：ADR 0005 实测从 27 个 checkpoint 中挑出 iter 49600，与人工选择一致；best 选择口径直接对应 90% 验收指标。来源：ADR 0005（2026-09-05）。

5. **做法**：采用执行中替换的 2 点流式关节轨迹、p0 当前实测位、p1 命令位，并在 robot_interface 层保留限位检查、DDS 下发和软停。
   **对比基准**：旧 Tesseract/OMPL 规划链路的笛卡尔规划与轨迹执行接口。
   **带来的价值**：本机 sim 冒烟 7154 条轨迹零拒绝，NX 已完成 ONNX 和部署契约同步并通过定性真机验证；真机量化到位率仍为 `[待补充]`。来源：部署 README、2026-08-25/29 记录。

## 8. 设计决策记录

| 问题 | 候选方案 | 选择及理由 | 事后验证 |
|---|---|---|---|
| manipulation 任务放在哪里 | 修改官方 `unitree_rl_lab`；独立建包；完全脱离参考框架 | 选独立 `src/g1d_rl`，复用 Isaac Lab ManagerBased 和 unitree 包结构；避免 external 重克隆覆盖并保留训练链路。 | `G1DArm-Reach` 注册、训练和评估入口均已跑通。ADR 0001。 |
| G1D 资产从何处来 | 官方 URDF；官方 USD；参考 MuJoCo XML+STL 转 USD | 选参考 XML+STL，因已有 reaching 物理参数，可减少质量、PD 和限位漂移。 | USD 编译验证、FK、双环境分离和 GUI 复验通过。ADR 0002。 |
| 目标如何采样 | 旧盒；球壳；IK 预检过滤 | 选肩心厚壳，先解决几何不可达；姿态 ±90° 暂保持，IK 预检留作后续方案。 | 旧盒不可达率 29.8%；球域参数完成校准；新基线 Play 90.9%。ADR 0003。 |
| 如何引入动态任务和 sim2real 扰动 | 保持静态任务；直接全范围跳变；分阶段课程+DR | 选静态→小跳变→大跳变→全范围，并按阶段开启 push；避免直接全范围重采样冲刷精调能力。 | 4090 50k 训练 stage0～4 全推进，无 NaN/OOM。ADR 0004。 |
| best 如何选择 | 训练 reward；训练中同进程 Play eval；训练后全量 Play eval | 选训练后全量 Play eval；Isaac SimulationContext 为进程级单例，无法无痛共存训练和评估 env；成功率优先对齐验收。 | 27 checkpoint 实测挑出 iter 49600；连续 eval inference tensor 坑已修复。ADR 0005。 |

## 9. 已修复的工程问题

| 现象 | 根因 | 修复 |
|---|---|---|
| 目标红球在 GUI 中不随命令移动 | 旧静态占位球固定在 env 原点，未接入命令项 | 改由 `TargetPoseCommand.debug_vis` 每帧同步采样目标的 world 位姿。 |
| 旧盒目标导致失败统计失真 | 盒最远角距肩 0.586m，超过臂展 0.4105m；不可达目标形成恒负奖励区 | 以 IK 校准为依据改为肩心球壳，并从头重训。 |
| 关节帧错误导致末端塌缩/奖励失真 | USD joint frame 未携带 body 偏移，FK 与预期链路不一致 | 为 revolute joint 写入正确 local position/rotation，并做 FK 数值验收。 |
| 多 env 双臂/根部重合 | 根 link 使用 resetXformStack，忽略 GridCloner 的 env 偏移 | 根 link 移除 reset stack；非根 link 保留；root world position 复验分离。 |
| 关节驱动未生效 | USD drive 属性命名和 type 不符合当前 schema | 改用 `DriveAPI` angular 属性和合法 drive type，并补最大关节速度。 |
| 训练 step 首步速度爆炸、随后 NaN | actuator 缺失 armature；腕部惯量过小导致 PD 数值发散 | 设置 armature=0.01，并排除 USD 自碰撞相关问题。 |
| eval 第二个 checkpoint 起崩溃 | inference buffer 在 inference_mode 外被 reset 事件 inplace 修改 | 将 reset 和 step 统一放入 `torch.inference_mode()`。 |
| eval 错取 model_9900 | checkpoint 路径使用字典序排序 | 所有 checkpoint 按文件名中的数字 iter 排序。 |
| ONNX/部署输入语义漂移 | 训练与部署各自复制关节、尺度、末端偏移和动作公式 | 建立 `deploy_contract.py` 单一定义源并增加逐位对表测试。 |
| NX action 类型支持失败 | conda Python 3.13 污染了 Foxy Python 3.8 的 rosidl 产物路径 | 在干净 Foxy 环境全量重建，确保生成物进入 Python 3.8 site-packages。 |
| 真机低速动作抬不起臂 | 实测增量锚定语义下 `v_lim×dt` 是伺服跟踪误差；1.2rad/s 力矩不足 | 将部署默认限速改为 3.0rad/s；这是部署侧实证调参，不改变训练 `dq_max`。 |
| 训练 reward 判 best 与真实能力不一致 | 训练 reward 受课程/DR 干扰 | 删除训练侧 `BestModelOnPolicyRunner`，改为训练后 Play-eval 选 best。 |
| action 成功返回过早 | 曾以首个轨迹时间窗加 buffer 判断完成，无 joint_states/TF 误差校验 | TF 真实位姿（位置<3cm 且姿态<5°）+ 连续 3 拍 + 执行超时 code=3；NX 真机验证通过（2026-09-11）。 |

## 10. 已知限制与后续方向

### 当前边界

- 任务对象是 G1D 左臂单臂 7 DOF；未覆盖双臂协同、躯干/底盘联动和灵巧手接触操作。
- 目标是静态目标或课程跳变目标；没有连续动态目标、视觉目标检测或遮挡处理。
- 场景没有面向任务的障碍物和碰撞规避规划；训练与部署不是通用运动规划器。
- 姿态采样仍为 theta/roll ±90°；IK 报告显示位置点上的姿态联合可行率均值 28.0%，该分布是否需要收窄尚未以重训对照决定。
- 校准只检查关节限位内运动学，不含自碰撞、真实负载接触和执行器饱和。
- 真机成功率、端到端延迟、长时间稳定性和系统化噪声统计均为 `[待补充]`。
- 当前部署策略侧存在偶发震颤风险，持位实现为常量持位；需真机长时间验证，必要时增加策略侧到位冻结。

### 后续动态追踪路线

动态目标追踪不宜只扩大当前静态 reaching 的目标采样。建议保持当前策略作为关节增量伺服层，在其上增加规划/任务层：

1. 规划层根据目标轨迹、工作空间和障碍物生成短时参考目标或可行走廊，并负责目标预测、碰撞约束和不可达检测。
2. 伺服层继续使用 28 维状态/目标接口和 7 维 Δq policy，以 50Hz 跟踪规划层的滚动目标；必要时增加目标速度或历史帧观测，并重新训练/导出契约。
3. 执行层真实位姿误差判定已完成（TF 连续 3 拍 + 执行超时 code=3，2026-09-11）；下一步补速度误差、稳定保持条件并统计真机成功率。
4. 对动态任务单独定义评估口径：跟踪位置误差、姿态误差、延迟、丢帧恢复和碰撞率，不能直接复用静态首次成功率。

## 11. 交流速查：RL 概念与对外口径

> **用途**：向别人介绍项目、面试被问时先扫本章再开口。数据全部来自 §1~§6 与 agent cfg（`agents/rsl_rl_ppo_cfg.py`），**不引入新实验数据**；完整规格见对应章节，冲突时以正文为准。

### 11.1 三连问：框架 / 算法 / 策略

| 问法 | 专业口径 | 本项目 | 嵌入式类比 |
|---|---|---|---|
| 什么框架 | 仿真+环境框架 / 训练库 | **Isaac Lab**（环境，基于 Isaac Sim）+ **rsl_rl**（训练） | 整个 RTOS + 板级驱动 + 应用骨架 |
| 什么算法 | 从数据里学习的方法 | **PPO**（on-policy，actor-critic） | PID 家族里的某套整定法 |
| 什么策略 | 被训练出的控制器函数 π(a\|s) | 三层 MLP `[512,256,128]`，输出高斯分布 mean+std | 烧进 MCU 的查表/函数：观测 → 关节指令 |

**易混点**：策略 ≠ 算法。策略是被训练出来的函数，算法是训练它的方法。被问"用的什么策略"答"PPO"是把算法当策略——严谨口径是「策略=MLP，训练算法=PPO」。

### 11.2 「训了多少轮」——先对齐口径再回答

口语"轮"可能指 4 种东西，按数值从小到大：

| 术语 | 定义 | 本项目数值 | 备注 |
|---|---|---|---|
| step | 一次控制动作 | 0.02s / 50Hz | 与部署侧 50Hz 对齐 |
| episode | 一次完整任务 | 8s = 400 步 | `episode_length_s=8.0` |
| iteration | 采样 24 步 + 一次 PPO 更新 | `max_iterations=50000` | 采样+更新的完整循环 |
| epoch | 同一批数据重复学习次数 | 5（`num_learning_epochs=5`） | 一批数据切 4 mini-batch 学 5 遍 |

**最易被问倒**：iteration（采样+更新一次）≠ epoch（同一批数据重复学一遍）。rsl_rl / Isaac Lab 语境里"训了多少轮"默认指 iteration；听到 epoch 必须追问口径（SB3 等框架语义不同）。PPO 超参全表见 §3.1。

### 11.3 num_envs 不同 → iteration 不可直接比（对外必带规模）

```
每 iteration 样本 = num_envs × num_steps_per_env(24)
总训练样本     = num_envs × 24 × max_iterations
```

| 场景 | num_envs | 每 iter 样本 | 50k 总样本 | 对比 |
|---|---|---|---|---|
| 本地 4060Ti 8GB | 512 | 12,288 | **6.14 亿** | 与 §6 的 614.4M 同源 |
| 云端 4090 24GB | 4096 | 98,304 | **约 49 亿** | 数据量 8× |

- **结论**：裸报"5 万 iteration"不说明训练量；**对外统一口径 = 总样本量** `num_envs × num_steps_per_env × max_iterations`，且 algorithm cfg 一致才可比。
- 大 num_envs 的迭代质量差异：单次更新批次更大 → 梯度估计更稳；并行覆盖更多初始位形/课程阶段 → 探索面更广；但 on-policy 数据用一次就扔，**不省数据，只是更密更快**。
- 数量级直觉：机器人控制 PPO 完整训练常见 **10⁸~10⁹ 条样本**；本项目云端约 49 亿。短冒烟（500 iter @ 512 envs）≈ **614 万样本**，只验证链路、不产有效策略。
- 反向坑：同 iteration 数下大 envs 学习曲线"看起来进步更快"——因横轴是 iteration 而非样本量；比较学习曲线要统一横轴为总样本或时长。

### 11.4 一次 iteration 内部（数据流，串起 PPO 名词）

```
① rollout 采样：num_envs 并行跑 24 步，收集 num_envs×24 条 (s,a,r,s')
② GAE 算优势：value 网络估计"这步比预期好多少"（γ=0.99, λ=0.95）
③ PPO 更新：切 4 mini-batch，每份学 5 epoch；clip=0.2 限幅，entropy=0.01 保探索
④ 更新 actor（策略）+ critic（价值）→ 进下一 iteration
```

类比：iteration ≈ 控制循环一次周期——采样≈读传感器，优势≈算误差，更新≈在线调参（调的是网络权重，不是 Kp/Kd）。

### 11.5 高频概念速查

| 概念 | 一句话 | 本项目落点 |
|---|---|---|
| on/off-policy | 数据用一次就扔 / 可反复回放 | PPO 是 on-policy |
| exploration | 训练期随机动作（高斯采样） | 训练随机；eval/部署用确定性 mean |
| critic / value | 估计状态值，供优势计算 | 与 actor 同构，28 维 obs 无特权 |
| advantage / GAE | "这步比预期好多少" | `lam=0.95` |
| entropy | 动作分布混乱度，探索旋钮 | `entropy_coef=0.01` |
| PPO clip | 单次更新幅度上限 | `clip_param=0.2`（≈限幅器） |
| curriculum | 从简单到难分阶段学 | 5 阶段（§2.4） |
| domain randomization | 训练期随机化域差，服务 sim2real | 质量/PD/摩擦/延迟/push（§2.5） |
| sim2real | 仿真 → 真机迁移 | DR + deploy_contract 契约 + ONNX |
| success rate | 评估核心指标 | Play 口径 90.9% / 208 eps（§6） |
| best / checkpoint | 快照 vs 最优 | ADR 0005：训练后 Play-eval 挑（§3.2） |
| adaptive lr | 按 KL 散度自动调学习率 | `schedule="adaptive"`, `desired_kl=0.01` |

**面试易混点**：①"轮"= iteration ≠ epoch；②4096 envs 是并行仿真规模，不是算法本身；③冒烟 ≠ 训练完成；④success rate 必须带 episodes 数。

### 11.6 对外口径模板

**30 秒版**：
> 「G1D 单臂 reaching：Isaac Lab + rsl_rl，PPO 训练 MLP 策略。4096 并行 envs 训 5 万 iteration（约 49 亿样本），带 5 阶段课程 + 域随机化。Play 干净口径 eval 成功率 90.9%（208 局），导出 ONNX 上 NX 真机验证通过。」

**追问 1 分钟版**：补「epoch=5、每 iter 24 步、critic 共用 obs、eval 用确定性 mean、ADR 0005 训练后 Play-eval 全量挑 best」。

## 数据核验自查清单

✅ 数据核验状态：
- 已溯源项：约 100 项（按正文中的独立配置、算法参数、实验指标和 ADR/报告事实计数；来源为当前配置代码、MDP 实现、deploy contract、ADR 0001～0005、`workspace_calibration.md`、`training_health_check.md`、部署 README、PROGRESS 记录和本地实验产物）。
- 待补充项：至少 8 项，主要包括奖励权重独立消融依据、优化器类型、ONNX 推理实测耗时、DDS 端到端延迟、NX 真机量化到位率、action 到位率统计数据、动态任务指标和长时间震颤统计。
- 矛盾项：1 项已显式处理——本地 512 env 训练吞吐/累计步数与云端 4096 env 训练吞吐/迭代数属于不同实验，正文未合并为同一结果。部署侧实际无 KDL/wdls 求解器（DLS 仅用于离线 IK 校准）。
- 第 7 章亮点核实情况：5 条均包含可指名对照物；亮点 1、3、4 有直接量化证据，亮点 2、5 对真机/因果增益保持限定表述，未把“训练稳定”扩写为单项 DR 的因果证明。
