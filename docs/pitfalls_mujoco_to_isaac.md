# MuJoCo → Isaac Lab 迁移踩坑实录与推荐做法

> **来源**：G1D 单臂 Reach 项目，2026-08-21 ~ 08-22 从编译验证到 30 iter 冒烟全绿的完整过程，约 25 个真实问题。
> **目的**：记录每个问题的现象/根因/解法，并给出迁移类项目的推荐流程，降低后人试错成本。
> **适用**：① MuJoCo(MJCF) 资产/任务迁移到 Isaac Sim/Lab；② 任何"跨物理引擎资产转换"；③ 追新版本 RL 栈（IsaacLab 0.5x / rsl-rl 5.x）的项目。
> **配套**：过程细节见 `PROGRESS.md` 快照与 `docs/archive/`（#tag 检索）；环境安装坑另见 `docs/isaac_env_config_note.md`。

## TL;DR —— 三条最贵的教训

1. **跨物理引擎搬资产，搬的不是"文件内容"，而是"有效语义 = 显式字段 + 宿主引擎隐式默认"**。XML 里没写的（MuJoCo 默认碰撞过滤）和写了但清单漏掉的（armature），都会在训练期以 NaN 形式还债。
2. **usdPhysics 的失败是静默的**。属性名写错→被当未知属性忽略；单位写错→数值照单全收。没有报错、只有悄悄变错的仿真。必须**先建运行时断言、再动工转换**。
3. **追新栈别信记忆和二手资料**。参考代码/文档/模型记忆全部滞后于安装版本，唯一可靠准绳是**已安装的 site-packages 源码**。

---

## 1. 问题全景（按层）

| 层 | 数量 | 一句话特征 | 详见 |
|----|------|-----------|------|
| 版本/接口漂移 | 8 | 参考代码与安装版本的 API 对不上 | §2 |
| USD 结构语义 | 10 | 手写 usdPhysics 的结构规则，违反即 dof=0 或静默错 | §3 |
| 引擎默认语义差异 | 3 | MuJoCo 默认 ≠ PhysX 默认，训练期才爆炸 | §4 |
| 工具链/环境 | 5 | Kit 重型运行时的生态税 | §5 |
| 方法论 | 4 | 排查方式对了，一半问题提前收敛 | §6 |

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

---

## 4. 引擎默认语义差异类（MuJoCo ≠ PhysX）

### 4.1 自碰撞过滤默认完全不同 ⚠️ 最高频冤案

- **MuJoCo**：自动排除直连父子 body 的碰撞。参考 XML 里 `<exclude>` 只显式写了 3 对，是因为其余靠默认。
- **USD/PhysX**：**不过滤任何 pair**。
- **后果**：直接搬 XML 的 3 对 exclude → convexHull 相邻件穿透 → 接触解算巨力（不受 effort_limit 管）→ obs NaN 训练炸。
- **解法**：全互斥矩阵。8 个 body 两两共 28 对，全部施加 `FilteredPairsAPI`（写法对齐 omni.physx utils）。Reaching 类任务零自碰撞是安全起点（决策 18）。

### 4.2 armature 必须显式配置

- **症状**：观测 NaN，tau 打满 effort limit 但关节速度仍爆炸。
- **根因**：腕 roll/yaw link 惯量仅 ~5e-5 kg·m²，无 armature 时 ImplicitActuator 数值刚性发散。
- **解法**：`ImplicitActuatorCfg(armature=0.01)`（参考 XML `<joint armature="0.01">` 与 unitree G1 同值）。
- **注意**：标准 URDF 无 armature 字段——**换任何资产路线都要人工把它写进 actuator cfg**（本项目 v2 权威 URDF 中该雷原样存在，见 `assets/robots/g1d/README.md` 迁移清单）。

### 4.3 快速判别：驱动力 vs 接触力

> tau 打满 effort limit 但速度仍异常 = 力来自接触解算而非驱动 → 优先查碰撞穿透，而不是调 PD/限幅。

---

## 5. 工具链/环境类

| # | 坑 | 解法 |
|---|-----|------|
| 1 | 裸 python 无 `pxr` 模块 | 两条路：① `scripts/usd_env.sh` 设 `PXR_PLUGINPATH_NAME`（指 usd 插件目录）+ LD 加 conda lib → **免 Kit 秒级迭代**生成/检查 USD；② 完整管线走 `isaaclab.sh -p` 拉起 Kit（冷启动 ~3min，只用于运行时验证） |
| 2 | isaaclab 深度 import 在 AppLauncher 之前 → 崩 | 所有 isaaclab深层 import 移到 `AppLauncher(...).app` 实例化之后（Isaac 强制时序） |
| 3 | `isaaclab.sh` 找不到 python | 先 `conda activate env_isaaclab`（脚本依赖 `CONDA_PREFIX`）再 `-p` |
| 4 | print 输出丢失（重定向文件时） | stdout block-buffer：用 `PYTHONUNBUFFERED=1`；注意 `print(flush=True, ...)` 是 SyntaxError（kwarg 不能在 positional 前） |
| 5 | `pkill -f <脚本名>` 杀掉自己 | 模式会匹配当前 bash cmdline；先 `pgrep -af` 看清再精确 kill。另：系统进程（firefox 等）挤内存会导致 Isaac 疑似 OOM 暴毙 |

---

## 6. 方法论（比具体坑更值钱）

1. **事实采集优先于代码推理**。NaN 排查不要对着代码猜——写 `diag_obs.py` 逐关节打印 q/dq/tau 采事实，"tau 饱和 + 速度异常"一步把根因锁定到接触力。
2. **运行时读回断言**。限位对不对，`root_physx_view.get_dof_limits()` 读回实测即可判定：±3.4e38 = 属性名错；缩小 57× = 单位错。比肉眼检查 USD 快且可靠。
3. **HasAPI 别传简名字符串**。`HasAPI("ArticulationRootAPI")` 返回 False 是误判；应传 `UsdPhysics.ArticulationRootAPI` 类或查 `appliedSchemas`（全名如 `['PhysicsArticulationRootAPI']`）。
4. **参考优先**。修 bug 以 unitree_rl_lab / 官方 isaaclab_tasks 的现成写法为准，不自造；cfg 版本迁移用官方 `handle_deprecated_*` 入口。
5. **完整训练前先小规模冒烟**。30 iter 冒烟（4942 steps/s）提前暴露了 NaN，避免 50000 iter 白烧数小时。

---

## 7. 给迁移类项目的推荐做法（checklist）

### 阶段 0：资产路线选择（决定总成本的最大变量）

```
优先级：官方现成 USD > URDF + 官方 importer > MJCF 手写裸 USD（最后手段）
```

- 有 URDF 就别手写 USD：官方 importer 自动保证 §3 的全部结构规则。
- 只有 MJCF 时，考虑先写小脚本 MJCF→URDF（简单运动链半天工作量），再走 importer 两跳成熟桥。
- 若被迫手写 USD：预期 12+ 轮迭代，先把 §3 十条规则表贴在手边，并按下述阶段 1 先建断言。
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
| 冒烟性能 | 4942 steps/s @ num_envs=64 | RTX 4060 Ti 8GB，30 iter |
| episode | 331 步（上限 400），time_out=1.0 | 零异常终止 |
| 到位判据 | 位置误差<3cm 且姿态误差<5° | 继承自参考项目（决策 16） |

---

*整理自 2026-08-22 会话复盘；问题明细的原始记录见 `PROGRESS.md` 各快照及 `docs/archive/INDEX.md`。*
