# MuJoCo → Isaac Lab 迁移踩坑实录与推荐做法

> **来源**：G1D 单臂 Reach 项目，2026-08-21 ~ 08-24 从编译验证到冒烟全绿+可视化联调的完整过程，40 余个真实问题。
> **目的**：记录每个问题的现象/根因/解法，并给出迁移类项目的推荐流程，降低后人试错成本。
> **适用**：① MuJoCo(MJCF) 资产/任务迁移到 Isaac Sim/Lab；② 任何"跨物理引擎资产转换"；③ 追新版本 RL 栈（IsaacLab 0.5x / rsl-rl 5.x）的项目。
> **配套**：过程细节见 `PROGRESS.md` 快照与 `docs/archive/`（#tag 检索）；环境安装坑另见 `docs/isaac_env_config_note.md`。

## TL;DR —— 三条最贵的教训

1. **跨物理引擎搬资产，搬的不是"文件内容"，而是"有效语义 = 显式字段 + 宿主引擎隐式默认"**。XML 里没写的（MuJoCo 默认碰撞过滤）和写了但清单漏掉的（armature），都会在训练期以 NaN 形式还债。
2. **usdPhysics 的失败是静默的**。属性名写错→被当未知属性忽略；单位写错→数值照单全收。没有报错、只有悄悄变错的仿真。必须**先建运行时断言、再动工转换**。
3. **追新栈别信记忆和二手资料**。参考代码/文档/模型记忆全部滞后于安装版本，唯一可靠准绳是**已安装的 site-packages 源码**。
4. **部署侧命令语义是架构级决定，迁移前先定**。老项目「跨步积分器累积 q_target」带来蓄力回弹/漂移，只能靠到位冻结兜底；新项目「每拍从实测位重算」免疫整套问题。**能靠架构消灭的病，别靠规则层兜**（§4.2）。

---

## 1. 问题全景（按层）

| 层 | 数量 | 一句话特征 | 详见 |
|----|------|-----------|------|
| 版本/接口漂移 | 8 | 参考代码与安装版本的 API 对不上 | §2 |
| USD 结构语义 | 13 | 手写 usdPhysics 的结构规则，违反即 dof=0 / 驱动失效 / 多 env 叠点，全静默 | §3 |
| 引擎默认语义差异 | 4 | MuJoCo 默认 ≠ PhysX 默认，训练期才爆炸 | §4 |
| 工具链/环境 | 10 | Kit 重型运行时的生态税（含 GUI 内存/进程治理） | §5 |
| 方法论 | 9 | 排查方式对了，一半问题提前收敛 | §6 |

---

## 2. 版本/接口漂移类

### 2.1 Isaac Lab 0.54 接口修正（6 处）

按参考项目 config.py（旧版 API 认知）填充的 env_cfg/mdp，在 0.54 下逐个对不上：

| # | 问题 | 解法 |
|---|------|------|
| 1 | ActionTerm 接口变更 | 对照已装 `isaaclab/envs/mdp/actions.py` 源码改写 |
| 2 | gym.registry 注册方式变更 | 同上，以官方 isaaclab_tasks 现行写法为准 |
| 3 | UsdFileCfg 用法 | spawn 配置走现行 `sim.spawn.UsdFileCfg` |
| 4 | mesh 映射机制变化 | 读源码确认现行字段 |
| 5 | event 回调签名变化 | 对齐现行 `EventTerm` 签名 |
| 6 | defaultPrim 缺失 | USD 产物必须设 defaultPrim，否则 Kit 加载告警 |

### 2.2 rsl-rl ≥ 5.x PPO cfg 格式重写

- **症状**：训练启动 `KeyError: 'class_name'`
- **根因**：rsl-rl 5.x 弃用单一 `policy=...` 字段 → 新格式 `actor`/`critic`（各为 `RslRlMLPModelCfg`）+ `obs_groups` 显式指定观测组
- **解法**：cfg 迁移新格式；train.py **必调**官方迁移入口：
  ```python
  handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
  ```

### 2.3 actuator 字段行为变化（隐蔽！）

| 旧字段 | 行为 | 结论 |
|--------|------|------|
| `effort_limit`（旧） | 自动映射到 `effort_limit_sim`，**生效** | 可用但建议直接写新名 |
| `velocity_limit`（旧） | **被静默丢弃**，无任何警告 | 勿再设置，改用新字段 |

> 教训：同一次 API 改版里，"旧字段"的命运可以一个自动兼容、一个静默丢弃——不能凭直觉假设弃用策略统一。

### 2.4 rsl-rl ≥ 5.x 评估/回放脚本五条范式（eval 侧）

> eval_reach.py 七连修归并为 5 类 API 范式（2026-08-22 可视化联调实证，全对齐 unitree_rl_lab train/play + isaaclab_tasks）：

1. **确定性推理不用 `alg.act(obs, deterministic=True)`**——`PPO.act(obs)` 5.x 无 deterministic 参数（且会写 transition，是训练采样路径）。用官方 play.py 范式：`policy = runner.get_inference_policy(device=...)`，循环内 `torch.inference_mode()` + `policy(obs)`。
2. **wrapper 返回 TensorDict**——`RslRlVecEnvWrapper.reset/step` 的 obs 是 `TensorDict(batch=[N])`，平铺张量在 `obs["policy"]` 键下（obs_groups 结构）。按 `obs["policy"].cpu().numpy()[:, 14:17]` 取段，勿直接切 TD。
3. **hydra 会重解析 sys.argv**——`hydra_task_config` 内部 `hydra.main()` 遇自定义参数（`--num_episodes` 等）报 `unrecognized arguments` SystemExit（症状：启动后静默自退、无 Traceback）。官方解法：`args_cli, hydra_args = parser.parse_known_args()` 后 `sys.argv = [sys.argv[0]] + hydra_args`。
4. **`hydra_task_config` 返回 None**——它是装饰器：把 cfg 以参数注入你的函数、返回值丢弃。**主逻辑必须整个写在装饰函数体内**，不能在外部 `env_cfg, agent_cfg = _make()`（解包 None 崩）。
5. **`clip_actions` 传 `agent_cfg.clip_actions`**——wrapper `_modify_action_space` 用其作 `Box(low=-c, high=c)`；传 `True` 布尔 → gymnasium 拒收（`Box high must be numeric, actual type=bool`）。与 train.py 一致（一般 None，跳过改写）。
6. **跑完必须 `simulation_app.close()`**——否则 Kit 窗口挂住不退出（对齐 train.py 的 `if __name__ == "__main__": main(); simulation_app.close()`）。

---

## 3. USD 结构语义类（手写 usdPhysics 必读）

> 适用场景：没有现成 URDF/USD、必须用 pxr 直接装配 articulation 时。**若有 URDF，优先走官方 importer（见 §7 阶段 0），以下 10 条全部可绕开。**

| # | 规则 | 违反症状 | 正确做法 |
|---|------|---------|---------|
| 1 | joint prim 类型名带 `Physics` 前缀 | 关节不被 PhysX 识别，dof=0（伴生 "rigid body nested" 警告、Available strings: []） | `SetTypeName("PhysicsRevoluteJoint")`；python 类 `UsdPhysics.RevoluteJoint` 此版无 `.Apply`，须 `SetTypeName` + `cls(prim)` 兜底 |
| 2 | joint 必须独立 prim | 关节不生效 | 兄弟于子 link，dof 名 = prim 名 = `*_joint`；不可贴在 RigidBody 上 |
| 3 | `ArticulationRootAPI` 施加位置 | 施加在根 link 本体 → `is_fixed_base=False`（maximal-coordinate 树误判） | 施加在根 link 的**父 prim**；勿同时加两处（resolver 报 multiple articulation roots） |
| 4 | 每个 RigidBody link 都加 resetXformStack | PhysX 报 nesting 警告 + dof=0 | `AddResetXformStackOp()` |
| 5 | link 本地位姿四元数必须恢复 | 姿态错（参考 MJCF 的 link 常带非单位 quat） | 独立 `AddTranslateOp`+`AddOrientOp`（勿用 XformCommonAPI 欧拉角）；orient op 是 float 精度，用 `Gf.Quatf`（`XformOp.Precision.Double` 不存在） |
| 6 | 新建 prim 后无条件 SetTypeName | `Xform.Define` 后 `GetTypeName()` 可能已为非空 "Xform"，`if not` 判断恒 False | 对新建 joint prim **无条件** SetTypeName |
| 7 | Relationship 没有 `.Set()` | `CreateBody0Rel().Set()` 报错 | 用 `AddTarget(path)` / `SetTargets([...])` |
| 8 | revolute 的 `physics:axis` 是 token | 传 GfVec3f 报错 | 轴名字符串 `"X"~"-Z"`，做映射函数 |
| 9 | 限位写 schema 内建属性名 | 写 `physics:lowLimit/highLimit`（非 schema 属性）PhysX 不读 → 限位退化为 ±3.4e38 | `physics:lowerLimit` / `physics:upperLimit`。此版**无需 LimitAPI**（`LimitAPI.Apply` 是多实例签名需带 name，勿误判需要它） |
| 10 | 限位单位 = 度 | XML range（弧度）直接写入 → PhysX 当度转弧，缩小 ~57.3×（实测 -3.089rad 读回 -0.054rad） | 写入前 `math.degrees()` 换算 |
| 11 | **关节帧必须携带 body 偏移** | 只把偏移写进 link Xform，joint 的 `localPos0/localRot0` 全 identity → PhysX 求解器 FK 把 link 全部塌缩进父级原点（可视化首验即现形：臂嵌进躯干；dof/限位/step 数值验证**全绿也查不出**） | joint `physics:localPos0/localRot0` = 子 link 相对父级的 pos/quat；MuJoCo joint 默认在 body 原点 → `localPos1/localRot1` 恒 identity；weld 同规则（lp0=root 偏移 `0 0 0.837`） |
| 12 | **drive 属性名 = `drive:angular:physics:*`（API 实例名在前），type 合法值仅 force/acceleration** | 写成 `physics:drive:angular:*` + type="rotational" → PhysX 建关节时**根本不创建 drive**：位置目标照常进 tensor API 但无人消费（`get_dof_actuation_forces` 恒 0、关节冻结）；Isaac Lab reset 时 `set_dof_stiffnesses` 也救不回——USD 无合法 DriveAPI 则 PhysX 不挂驱动。且运行时日志的 stiffness 表来自 actuator cfg 的 tensor API 回读，**不代表 USD 驱动被认**（假象掩护） | 裸 pxr 用 `UsdPhysics.DriveAPI.Apply(prim, "angular")` + typed setters（自动维护 apiSchemas）；单位每度制（kp/kd ×π/180，maxForce 不变）；补 `physxJoint:maxJointVelocity`（deg/s，大值兜底防速度锁死）。诊断法：`root_physx_view.get_dof_actuation_forces()` + 关重力直写目标看是否收敛（见 scripts/diag_drive.py） |
| 13 | **多 env 叠同一原点 = 根 link 的 resetXformStack，不是 weld 结构** | 首查线索"手焊 global weld 共享世界锚"**是错的**：root_joint 官方结构下多 env 照样叠点。真正根因=根 link（torso）的 `!resetXformStack!`——语义是忽略父级累计 transform → 根 link 不吃 GridCloner 的 env 偏移（filter_collisions 兜底跨 env 不碰撞 → 训练不炸、纯视觉问题，极易漏检）。反向坑：删 weld → 此版无隐式 fixed base（整机下坠）、`physxArticulation:fixRootLink` 属性不存在；API 移到 /Root → /Root 无 RigidBodyAPI → NotImplementedError | ①fixed-base=官方结构：根 prim 下独立 `root_joint` FixedJoint（body0 留空锚世界、body1=根 link），ArticulationRootAPI+PhysxArticulationAPI 在 root_joint prim 上 ②**根 link 去 resetXformStack**（其余 link 保留防 dof=0），convert 里 `add_link(..., reset_stack=False)` ③判别多 env 叠点：`scene.env_origins` 与 `robot.data.root_pos_w` 对照——origins 正常生成 ≠ 偏移生效，后者才是硬判据 ④注意 `!resetXformStack!` 是 xformOpOrder 里的特殊 token，**GetOrderedXformOps() 不返回它**，须查属性原始值 |

---

## 4. 引擎默认语义差异类（MuJoCo ≠ PhysX）

### 4.1 自碰撞过滤默认完全不同 ⚠️ 最高频冤案

- **MuJoCo**：自动排除直连父子 body 的碰撞。参考 XML 里 `<exclude>` 只显式写了 3 对，是因为其余靠默认。
- **USD/PhysX**：**不过滤任何 pair**。
- **后果**：直接搬 XML 的 3 对 exclude → convexHull 相邻件穿透 → 接触解算巨力（不受 effort_limit 管）→ obs NaN 训练炸。
- **解法**：全互斥矩阵。8 个 body 两两共 28 对，全部施加 `FilteredPairsAPI`（写法对齐 omni.physx utils）。Reaching 类任务零自碰撞是安全起点（决策 18）。

### 4.2 部署命令语义差异：跨步积分器 vs 锚实测重算 ⚠️ 迁移前先定

> **适用场景**：老项目是真机部署过、要迁移到新训练框架时，**先定部署节点命令语义，再写训练 action**——两者必须一致，否则训完上机行为全变。

- **老项目（MuJoCo 侧）**：部署节点用**跨步积分器**累积目标 `q_target += dq_max×act`。这带来三连坑（全在 `~/G1D_Arm_RL_ws` 实证）：
  1. **蓄力大回弹**：外力推走手臂 → 策略往 `q_target` 累积补偿 → 撤力一次性释放 → 剧烈回弹（08-21 定案，lamarr CoRL2024 佐证：增量≈带阻尼阻抗控制）。
  2. **积分器漂移**：某拍偏差永久留在 `q_target` → 越积越多 → 到位后抖动发散（08-13 windup 主因）。
  3. **需要整堆兜底**：到位冻结+迟滞（`target_freeze_enable`，ee→goal 误差 3.5cm/6° 冻结、4.5cm/8° 解除）、命令限速、新目标复位——全是给积分器擦屁股，外力作用在追赶途中（误差 > 冻结阈值）时**照样回弹**。
- **本项目（Isaac 侧）**：部署节点**每拍从实测位重算** `q_cmd = clip(q_实测 + dq_max×act, 限位)`（`src/g1d_rl/deploy/rl_policy_node.py:188`）——**无跨帧积分器**，命令基准每拍刷新，外力进不了基准 → 无蓄力、无漂移、无饱和积压，天然免掉到位冻结整套。
- **结论**：命令语义（跨步累积 vs 锚实测）是**架构级决定**，直接影响部署侧要不要冻结/限速/复位。迁移时**先选锚实测**（更鲁棒更简单），并把该语义同步进训练 action 与部署节点两侧契约；老项目的到位冻结是「病（积分器累积）存在的药」，病没了药也别搬。

### 4.3 armature 必须显式配置

- **症状**：观测 NaN，tau 打满 effort limit 但关节速度仍爆炸。
- **根因**：腕 roll/yaw link 惯量仅 ~5e-5 kg·m²，无 armature 时 ImplicitActuator 数值刚性发散。
- **解法**：`ImplicitActuatorCfg(armature=0.01)`（参考 XML `<joint armature="0.01">` 与 unitree G1 同值）。
- **注意**：标准 URDF 无 armature 字段——**换任何资产路线都要人工把它写进 actuator cfg**（本项目 v2 权威 URDF 中该雷原样存在，见 `assets/robots/g1d/README.md` 迁移清单）。

### 4.4 快速判别：驱动力 vs 接触力

> tau 打满 effort limit 但速度仍异常 = 力来自接触解算而非驱动 → 优先查碰撞穿透，而不是调 PD/限幅。

---

## 5. 工具链/环境类

| # | 坑 | 解法 |
|---|-----|------|
| 1 | 裸 python 无 `pxr` 模块 | 两条路：① `scripts/usd_env.sh` 设 `PXR_PLUGINPATH_NAME`（指 usd 插件目录）+ LD 加 conda lib → **免 Kit 秒级迭代**生成/检查 USD；② 完整管线走 `isaaclab.sh -p` 拉起 Kit（冷启动 ~3min，只用于运行时验证） |
| 2 | isaaclab 深度 import 在 AppLauncher 之前 → 崩 | 所有 isaaclab深层 import 移到 `AppLauncher(...).app` 实例化之后（Isaac 强制时序） |
| 3 | `isaaclab.sh` 找不到 python | 先 `conda activate env_isaaclab`（脚本依赖 `CONDA_PREFIX`）再 `-p`。**后台运行同理**：后台 shell 不继承交互 shell 的 conda，须显式 `source conda.sh && conda activate` 再跑，否则 exit 0 假成功 |
| 4 | print 输出丢失（重定向文件时） | stdout block-buffer：用 `PYTHONUNBUFFERED=1`；注意 `print(flush=True, ...)` 是 SyntaxError（kwarg 不能在 positional 前） |
| 5 | `pkill -f <脚本名>` 杀掉自己 | 模式会匹配当前 bash cmdline；先 `pgrep -af` 看清再精确 kill。另：系统进程（firefox 等）挤内存会导致 Isaac 疑似 OOM 暴毙 |
| 6 | 转换器重生成后产物"没变化" | 入口缺省输出按 CWD 相对路径解析——不带显式 `-o 绝对/仓库相对路径` 会写到别处（实测根目录多出一份新 USD，加载位还是旧文件）；验证改动是否生效先核对**目标路径文件的 mtime** |
| 7 | tensor API 读数方法名猜错连环 AttributeError | 正确名：求解器侧驱动力=`get_dof_actuation_forces()`（无 `get_dof_forces`）；注意它只报**显式施加力**，implicit drive 内部力恒 0——不能用它判驱动死活 |
| 8 | **Kit GUI 首启把整机抖到强制重启**（15.6G RAM+2G swap 被着色器编译瞬间吃光，2026-08-22 实证） | 所有带窗口的 Isaac 启动一律套内存看门狗 `scripts/gui_guard.sh`：MemAvailable<1500MB 即整组击杀（`setsid` 组杀 + 按脚本名补刀，防 Kit 自建进程组漏杀）；首次编译着色器一次性、缓存后秒级，「无响应」弹窗点等待 |
| 9 | **诊断/评估进程残留**：Kit 进程挂死不退、悄悄占内存显存 → 后续训练 CUDA OOM，或新 GUI 被看门狗击杀（exit 42）、报 "another kit process is locking it" | 脚本用 try/except/finally 保证 `simulation_app.close()` 必达（**勿在 close 前调会抛错的清理**，如 `scene.clear()` 抛 AttributeError 即挂死）；每次跑 GUI/训练前巡检 `ps` + MemAvailable + nvidia-smi，残留 `pkill -9 -f <脚本名>` 清掉后再启动 |
| 10 | 双 Kit 实例并发互锁：kvdb 锁警告 + 显存两份叠加（8GB 卡必炸） | 同机同时只跑一个 Kit 实例；并行需求走单实例内多 num_envs，不开两个进程 |

---

## 6. 方法论（比具体坑更值钱）

1. **事实采集优先于代码推理**。NaN 排查不要对着代码猜——写 `diag_obs.py` 逐关节打印 q/dq/tau 采事实，"tau 饱和 + 速度异常"一步把根因锁定到接触力。
2. **运行时读回断言**。限位对不对，`root_physx_view.get_dof_limits()` 读回实测即可判定：±3.4e38 = 属性名错；缩小 57× = 单位错。比肉眼检查 USD 快且可靠。
3. **HasAPI 别传简名字符串**。`HasAPI("ArticulationRootAPI")` 返回 False 是误判；应传 `UsdPhysics.ArticulationRootAPI` 类或查 `appliedSchemas`（全名如 `['PhysicsArticulationRootAPI']`）。
4. **参考优先**。修 bug 以 unitree_rl_lab / 官方 isaaclab_tasks 的现成写法为准，不自造；cfg 版本迁移用官方 `handle_deprecated_*` 入口。
5. **完整训练前先小规模冒烟**。30 iter 冒烟（4942 steps/s）提前暴露了 NaN，避免 50000 iter 白烧数小时。
6. **驱动死活用"行为实验"判，不用读数判**。关重力 + 绕过 action manager 直写 `set_joint_position_target`，看关节是否 PD 收敛（加速→过冲→阻尼回落→稳态）——收敛=活、冻结/甩飞=死。读数不可靠：`applied_torque` 是期望值非实际值；`get_dof_actuation_forces` 只报显式施加力恒 0；运行时 stiffness 日志来自 actuator cfg 回读 ≠ USD 被 PhysX 认可。三方对照（tgt_physx / solver_tau / drive_model）+ 行为曲线才是硬证据（scripts/diag_drive.py）。
7. **单 env 验证全绿 ≠ 多 env 正确**。多 env 叠原点这类问题在 num_envs=1 的编译验证/FK 校验/冒烟里全部隐身；GUI 复验或 `root_pos_w` 跨 env 对照才现形。资产验收协议必须含 num_envs≥2 的位置断言。
8. **渲染位姿是资产正确性的照妖镜，且查询 API 会撒谎**。dof/限位/step/FK 数值断言全绿仍可能「臂嵌躯干」（关节帧错，§3 #11）或多 env 叠点（resetXformStack，§3 #13）——资产验收必须含 GUI 肉眼复验 + num_envs≥2 的 `root_pos_w` 断言。排查前先确认「工具查的是什么」：`GetOrderedXformOps()` **不返回** `!resetXformStack!` 这类特殊 token，只看 API 返回值会误判「没有 reset」，须直查 `xformOpOrder` 属性原始值——本次排查因此多绕数轮。
9. **控制系统迁移：先选「免疫机制」而非「兜底机制」**。老项目部署用跨步积分器累积 `q_target`，外力推走 → 蓄力 → 撤力回弹，只能靠到位冻结+迟滞兜底（§4.2）。新项目改「每拍从实测位重算」`q_cmd = q_实测 + Δq·act`——**没有跨帧积分器，就没有漂移/饱和/蓄力可防**，冻结那套兜底整段作废。原则：**能靠架构消灭的问题，别靠规则层去兜**；兜底机制越多，越说明架构里有该消灭的「病」。判断一个新写法是否值得移植时，先问「它是在补哪个坑的漏」——若那个坑在新架构里不存在，整段兜底也别搬。

---

## 7. 给迁移类项目的推荐做法（checklist）

### 阶段 0：资产路线选择（决定总成本的最大变量）

```
优先级：官方现成 USD > URDF + 官方 importer > MJCF 手写裸 USD（最后手段）
```

- 有 URDF 就别手写 USD：官方 importer 自动保证 §3 的全部结构规则。
- 只有 MJCF 时，考虑先写小脚本 MJCF→URDF（简单运动链半天工作量），再走 importer 两跳成熟桥。
- 若被迫手写 USD：预期 12+ 轮迭代，先把 §3 十三条规则表贴在手边，并按下述阶段 1 先建断言。
- **跨引擎参数直搬前先验证同源性**：逐项比对关节限位/质量/惯性（本项目实例：g1_d.urdf 与 g1_left_arm.xml 限位 7/7 逐位一致，证实同一数据源，参数可直搬）。

### 阶段 1：动工前先写验收断言（TDD 式）

本项目事后补建的 `verify_compile.py` 三步验证是最大功臣，应**前置**：

- **M1 结构检查**（可用独立 pxr 秒级跑）：prim 类型/joint 独立性/xformStack/四元数/defaultPrim；
- **M2 生成检查**：USD 产出后立即读回关键属性（限位有限、axis 正确、body0/body1 指向正确）；
- **M3 运行时检查**（Kit 环境）：env 实例化 → `is_fixed_base=True`、dof 数正确、`get_dof_limits()` 与源一致 → reset+step N 步无 NaN、固定基位移漂移=0。

### 阶段 2：显式配置清单（每项都是血泪）

- [ ] 自碰撞矩阵全量显式配置（PhysX 不过滤任何 pair）
- [ ] `armature` 显式写入 actuator cfg（URDF 无此字段）
- [ ] PD kp/kd 以真机对齐值为准（本项目 kp200-40 分级来自参考 XML，勿信 URDF 的 damping/friction 手填值）
- [ ] effort 用 `effort_limit_sim` 新字段；`velocity_limit` 旧字段无效勿设
- [ ] 固定基座确认 `is_fixed_base=True`（运行时读回）
- [ ] **drive 结构核对**：USD 里属性名 `drive:angular:physics:*`、type=force、单位 deg 制（inspect 脚本打印）；运行时关重力直写目标验证 PD 收敛
- [ ] **fixed-base = 官方 root_joint 结构**（根 prim 下独立 FixedJoint prim、body0 留空锚世界、双 API 施加在 joint prim 上）**+ 根 link 去 resetXformStack**（非根 link 保留防 dof=0）；多 env 验收含 num_envs≥2 的 root_pos_w 断言（每台应带各自 env 偏移）

### 阶段 3：版本对策

- 以**已安装 site-packages 源码**为准绳，不信文档/博客/模型记忆；
- 改现成的官方 example 比凭记忆写新代码便宜得多；
- rsl_rl cfg 迁移一律过 `handle_deprecated_rsl_rl_cfg`。

### 阶段 4：训练前协议

- 小规模冒烟（~30 iter）先行，观察 steps/s、episode 步长、termination 分布（`time_out` 占比应≈1）；
- NaN 即启诊断协议：逐关节数据采集 → 区分驱动/接触力 → 按 §4 定位。

### 阶段 5：知识沉淀约定

- 长期规则入 `CLAUDE.md`；动态状态入 `PROGRESS.md`（#tag 检索）；超 3 快照归档 `docs/archive/`；
- 本文档模式：阶段完成后把"坑+解法+推荐做法"固化为入库文档（PROGRESS.md 不入 git，经验必须另存正式文档）。

---

## 8. 本项目实证数据速查

| 项 | 值 | 备注 |
|----|-----|------|
| 关节数 | 7 DoF（左臂） | shoulder pitch/roll/yaw + elbow + wrist roll/pitch/yaw |
| shoulder_pitch 限位 | [-3.0892, 2.6704] rad | 度换算后 [-177°, 153°]；URDF/MJCF 一致 |
| effort | 25（肩×3+肘+腕roll）/ 5（腕pitch/yaw） | URDF 与 MJCF actuatorfrcrange 一致 |
| armature | 0.01 | 缺失即 NaN（腕 link 惯量 ~5e-5） |
| PD | kp 200-40 分级 / kd 分级 | 真机对齐值，来自参考 XML，勿动 |
| 自碰撞 | 8 body × 28 对全互斥 | FilteredPairsAPI |
| 冒烟性能 | ~34k steps/s（512 env，iter 0.35s） | RTX 4060 Ti 8GB；8-22 塌缩资产基线 4942 steps/s@64env 已作废 |
| episode | 满 400 步，time_out=1.0，零 NaN | 8-24 关节帧+驱动修复后有效冒烟（reward -8.71→-8.04@30iter 正常起步） |
| 到位判据 | 位置误差<3cm 且姿态误差<5° | 继承自参考项目（决策 16）；部署节点**每拍从实测位重算命令**（锚实测，见 §4.2），到位无需冻结/积分器防护 |

---

*整理自 2026-08-22 ~ 08-24 会话复盘（可视化联调三阶段：链路搭建 → 关节帧/驱动 → 多 env 叠点）；问题明细的原始记录见 `PROGRESS.md` 各快照及 `docs/archive/INDEX.md`。*
