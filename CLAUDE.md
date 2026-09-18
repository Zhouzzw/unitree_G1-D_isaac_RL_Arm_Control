# CLAUDE.md — G1D 机械臂 Isaac RL 工作空间

> 新工作空间的 Claude 上下文。所有 RL 开发以此为准。
> **开发期背景以本文件为准；对外交付文档见根 `README.md`。**
> **当前状态**：**新基线上真机验证通过**（08-29）：云端 50k 训练（49955 iter，4096 envs，eval 90.9% ≥90% ✅）→ **model_best(iter 49600) 导出 ONNX 上 NX 真机验证通过，效果好**；对表测试三项全绿；部署物（onnx + 契约三脚本 + smoke 脚本）同步 NX 全 MD5 ✓。目标=以 shoulder_pitch 为心厚壳球域，torso 系肩心 (0.004,0.100,0.248)，**r=(0.11,0.37)** × **el∈(-60°,+60°)** × az∈(-30°,+100°)（ADR 0003）。**ADR 0004 课程+DR**（步数驱动 5 阶段 + DR 全家桶，训练全开/Play 旁路）。**ADR 0005 已实现**（09-05，85a9a3d）：best 改由训练后 Play-eval 全量挑选，eval 平均 reward 创新高才存（弃训练 reward 均值），见 [docs/adr/0005-best-model改用eval评估.md](docs/adr/0005-best-model改用eval评估.md)。**下一步**：暂无（`agent_cfg.resume` 已核实为上游默认 False，从头训练语义，无需改代码）。⚠️ 云端用 pip 版 IsaacLab 需打补丁（scripts/apply_cloud_patch.sh）。⚠️ RTX 4060 Ti 8GB 显存小，num_envs 需按显存调整。⚠️ NX 部署物同步走一键脚本 **scripts/deploy_to_nx.sh**（rsync 部署包+onnx → NX 嵌套 ws → NX real 编译），src 改部署侧必跑。

## 文档索引

| 文档 | 说明 |
|------|------|
| [PROGRESS.md](PROGRESS.md) | **开发进度日志 + Todo**（新对话先读这个 + 本文件） |
| [docs/依赖编译指南.md](docs/依赖编译指南.md) | ⭐ **从零构建权威入口**：训练侧 IsaacLab / 云 4090 / 部署侧 ROS2 三条工具链 + DDS 一致性 + 坑速查 |
| [docs/pitfalls_mujoco_to_isaac.md](docs/pitfalls_mujoco_to_isaac.md) | **迁移踩坑实录**（编译验证→训练跑通→可视化联调 ~26 坑 + eval 脚本 API 范式，五类+迁移推荐做法，同类项目必读） |
| [docs/CONTEXT.md](docs/CONTEXT.md) | **术语表 + 决策记录**（grill 后填） |
| [docs/RL_knowledge_base.md](docs/RL_knowledge_base.md) | **开源知识库**（调研纪要：参考实现/资产来源/待决问题） |
| [external/unitree_rl_lab/README.md](external/unitree_rl_lab/README.md) | 参考仓库官方说明（Isaac Lab 框架） |

> **使用分层**：日常高频用根目录 CLAUDE.md + PROGRESS.md；查阅型文档进 `docs/`，需要时按索引查。

## 项目结构

```
G1D_Arm_isaac_RL_ws/
├── CLAUDE.md               # 开发期背景（会话必读）
├── PROGRESS.md             # 进度日志 + Todo（交接必读）
├── .gitignore              # external/、PROGRESS.md、logs/ 等不入库
├── docs/                   # 低频查阅型文档
│   ├── CONTEXT.md          # 术语表 + 决策（grill 后填充）
│   └── adr/                # 架构决策记录
├── src/
│   └── g1d_rl/             # Isaac Lab 环境包（可 pip 编辑安装，参照 unitree_rl_lab）
│       ├── __init__.py
│       ├── assets/robots/  # G1D 机械臂 URDF/USD 资产配置
│       ├── tasks/          # Gym 环境注册
│       │   └── manipulation/   # 操控任务（单臂）
│       │       ├── mdp/    # 观测/奖励/终止/事件
│       │       ├── agents/ # rsl_rl PPO 超参
│       │       └── *_env_cfg.py  # 任务环境配置
│       ├── utils/          # 导出部署配置等工具
│       ├── train/          # 训练相关辅助
│       ├── eval/           # 评估/可视化
│       └── deploy/         # ONNX 导出 / ROS2 部署
├── scripts/                # train.sh / play.sh / setup_env.sh
├── models/                 # 训练产出 policy
├── logs/                   # 训练日志
└── external/               # 参考仓库（不入库，可重克隆）
    └── unitree_rl_lab/     # 宇树官方 Isaac Lab RL 框架（已 clone）
```

> **包命名**：Isaac Lab 用 `gym.register` + `import_packages` 发现任务，因此包必须可导入。
> `src/g1d_rl/` 是真正的 python 包，打包定义在 **`src/setup.py`**（用 `find_packages`，包根即 `src/g1d_rl`），安装方式 `pip install -e src`（**非** pyproject，pyproject 只有工具配置）。参照 unitree_rl_lab 的 `source/unitree_rl_lab/`。

## 技术栈（对照参考项目）

| 项 | 参考项目(G1D_Arm_RL_ws) | 本项目 |
|----|------------------------|--------|
| 物理引擎 | MuJoCo (CPU) | **Isaac Sim / Isaac Lab** (GPU) |
| 参考框架 | unitree_rl_mjlab | **unitree_rl_lab** |
| RL 训练 | SB3 (PPO) | **rsl_rl (PPO) via Isaac Lab** |
| Python | 3.10 (venv rl_env) | **3.11** (conda env_isaaclab，Isaac Sim 5.X 强制) |
| GPU | RTX 4060 Ti 8GB | RTX 4060 Ti 8GB |

## 环境（Isaac Lab 安装要点，详见 external/unitree_rl_lab/README.md）

- **Isaac Lab**：按官方安装指南装（IsaacSim + IsaacLab），用 conda 环境 `env_isaaclab`。
- **unitree_rl_lab**：本仓库已 clone 到 `external/unitree_rl_lab`，需在激活 isaaclab 环境后安装：
  ```bash
  conda activate env_isaaclab
  cd external/unitree_rl_lab
  ./unitree_rl_lab.sh -i   # pip install -e source/unitree_rl_lab
  ```
- **机器人描述（单臂资产）**：已复用参考项目 `g1_left_arm.xml` + 11 STL 到 `src/g1d_rl/assets/robots/g1d/`（xml 文本入库、STL gitignore 不入库）。
  - 单臂 USD 由 `g1d/convert_arm_to_usd.py` 装配生成**已完成**（`assets/robots/g1d/g1d_left_arm.usd`，8/22 编译验证 M2 生成；STL 已在 `g1d/meshes/`）。
  - 关节元数据（7 关节限位/PD kp200-40、kd 分级、effort）在 `assets/robots/unitree_g1d.py` 直搬参考 XML；`G1D_ARM_USD_PATH` 指向已生成产物。
  - 资产三条路线 + 复现步骤见 `assets/robots/g1d/README.md`（默认走参考 mesh→USD，ADR 0002）。
- ✅ **已装毕**（2026-08-21）：`env_isaaclab`(**Python 3.11**) + Isaac Sim 5.1.0.0 + IsaacLab 0.54.4 + rsl_rl 5.0.1 全装好；`src/setup.py` 已补、`g1d_rl`/`unitree_rl_lab` 可 import、EULA 已接受。全量配置过程+坑见 [docs/isaac_env_config_note.md](docs/isaac_env_config_note.md)。⚠️ 注意 RTX 4060 Ti 8GB 显存偏小，训练规模需留意（num_envs 1024 需按显存调整）。
  - ⚠️ `pxr`/USD：`isaaclab.sh -p` 拉起 Kit 才能跑完整 `g1d_rl.tasks`（深层 import isaaclab）；但**仅生成/检查 USD 可用裸 python 独立导入 pxr**，见下节。

## USD 转换要点（convert_arm_to_usd.py，UsdPhysics 0.54/USD24）

> 本仓库单臂 USD 由 `src/g1d_rl/assets/robots/g1d/convert_arm_to_usd.py` 从参考 XML+STL 装配。
> 以下为踩坑确认的长期规则，改 convert 时勿重踩（详见 PROGRESS 坑表）。

1. **joint prim 类型名带 `Physics` 前缀**（`PhysicsRevoluteJoint`/`PhysicsFixedJoint`），非 `RevoluteJoint`。PhysX 按 prim 类型名识别关节；写错 = 关节不被认 + dof=0（症状：rigid body nested 警告、Available strings: []）。python 类 `UsdPhysics.RevoluteJoint` 无 `.Apply`（此版），须 `SetTypeName` + `cls(prim)` 兜底。
2. **joint 必须独立 prim**（兄弟于子 link，dof 名 = prim 名 = `*_joint`），不可贴在 RigidBody 上。
3. **`ArticulationRootAPI` 施加在根 link 的父 prim 上**（非根 link 本体）——挂在 rigid body 上 PhysicsX 按 maximal-coordinate 树判 `is_fixed_base=False`（isaaclab schemas.py 明确）。且勿同时加到根 link，否则 resolver 报 "multiple articulation roots"。
4. **每个 RigidBody link 都须 `AddResetXformStackOp()`，但根 link（torso）除外**：非根 link 缺则 PhysX 报 "missing xformstack reset" 嵌套警告 + dof=0；根 link 加则忽略父级累计 transform → 不吃 env 克隆偏移（8-24 双臂重合根因，见 #11）。convert 里 `add_link(..., reset_stack=bool)` 参数化。
5. **link 本地位姿必须恢复 quat**（参考 XML 8 个 link 含非单位 quat）：独立 `AddTranslateOp`+`AddOrientOp`（勿用 XformCommonAPI 欧拉角）；orient op 默认 float 精度用 `Gf.Quatf`。
6. **joint 限位写 schema 内建属性**：`physics:lowerLimit`/`physics:upperLimit`（**非** `lowLimit`/`highLimit`，后者非 schema 属性 PhysX 读不到→限位退化为 ±3.4e38）。**无需 LimitAPI**（此版 `LimitAPI.Apply` 是多实例签名需带 name；8-21 曾误判）。驱动写 `physics:drive:angular:*`。
7. **限位单位 = 度（degrees）**：usdPhysics joint 角度限位单位是度，XML `range`/Isaac 内部是弧度。写入前必须 `math.degrees()` 换算，否则 PhysX 当度→转弧缩小 ~57.3×（实测 shoulder_pitch -3.089rad 写成 -3.089 会读回 -0.054rad）。
8. **关节帧必须携带 body 偏移**：revolute joint 的 `physics:localPos0/localRot0` = 子 link 相对父级的 pos/quat（MuJoCo joint 默认在 body 原点 → `localPos1/localRot1` 恒 identity）。只把偏移写进 link Xform **求解器不读**——PhysX FK 全按关节帧算，帧错 = link 塌缩进父级（dof/限位/step 数值验证全绿也查不出；8-22 可视化首验现形，8-24 已修+FK 数值验收 PASS）。
9. **drive 属性命名 = `drive:angular:physics:*`（DriveAPI 实例名在前），type 合法值仅 force/acceleration**：写错（如 `physics:drive:angular:*` + type="rotational"）→ PhysX 建关节时根本不创建 drive——位置目标照常进 tensor API 但无人消费（solver_tau≡0、关节冻结），Isaac Lab reset 时 set_dof_stiffnesses 也救不回；且运行时 stiffness 日志来自 actuator cfg 回读 ≠ USD 被认可。单位每度制（kp/kd ×π/180）；补 `physxJoint:maxJointVelocity` 兜底。裸 pxr 用 `UsdPhysics.DriveAPI.Apply(prim, "angular")`。（8-24 实证，详见 pitfalls §3 #12）
10. **fixed-base 结构 = 官方 root_joint**（8-24 定稿）：根 prim 下**独立** FixedJoint prim（非任何 body 子级），body0 留空 = 锚世界、body1 = 根 link；`ArticulationRootAPI`+`PhysxArticulationAPI` 施加在 **root_joint prim 上**（非根 link、非 /Root）。Isaac Lab `fix_root_link=True` 时 `find_global_fixed_joint_prim` 找「一端 target 的 fixed joint」→ enable → `is_fixed_base=True`。两个错误变体（勿重踩）：① weld 放 torso_link 子级 + API 在 /Root → weld 是 articulation 树内关节，replication 下所有 env 共享同一世界锚 → env_origins 失效；② 删 weld → find_global 找不到 → schemas.py 走「新建关节+API 移父级」分支，而 /Root 无 RigidBodyAPI → NotImplementedError（整机下坠）。`physxArticulation:fixRootLink` 属性此版不存在。
11. **根 link 勿加 resetXformStack（8-24 双臂重合真正根因）**：`!resetXformStack!` 语义 = 忽略父级累计 transform → 根 link 不继承 GridCloner 的 env 偏移，multi-env 下所有 root 钉死世界原点（GUI 双臂重合；filter_collisions 兜底训练不炸、纯视觉）。非根 link 的 reset 只影响自身渲染堆栈（PhysX FK 走关节帧），保留防 dof=0。实证：仅 torso_link 移除 reset → root_pos_w=[±1,0,0.837] 分离成功、100 步零漂移 + FK PASS(0.034m)。判别：`root_pos_w` 是硬判据，origins 正常生成 ≠ 偏移生效。

### pxr 免 Kit 导入（生成/检查 USD 秒级迭代）
```bash
source scripts/usd_env.sh   # 设 PXR_PLUGINPATH_NAME 指 usd 插件目录 + LD 加 conda lib
python scripts/inspect_usd.py <usd>   # 检查关节/body0/body1/axis
# 或直接 python 调 convert.build_usd() 生成（免 3min Kit 冷启动）
```

## 训练/回放（对齐 unitree_rl_lab 的 scripts/rsl_rl）

```bash
# 激活 isaaclab 环境（含 unitree_rl_lab）
conda activate env_isaaclab

# 列出可用任务
./unitree_rl_lab.sh -l
# 或本项目脚本
bash scripts/train.sh --list

# 训练（headless）
bash scripts/train.sh --task XXX   # = python scripts/rsl_rl/train.py --headless --task XXX

# 回放/推理
bash scripts/play.sh --task XXX

# 无窗口出视频（离屏录制；--video 自动 enable_cameras，吃显存勿与训练并行）
bash scripts/play.sh --headless --task XXX --num_episodes 20 --video   # → logs/rsl_rl/<task>/*/videos/*.mp4

# 验收评估——**勿与训练并发**：双 Kit 抢内存会卡死（本机 15.6G RAM + swap 紧张），等训练完成单跑
bash scripts/play.sh --headless --num_episodes 200

# 带窗口回放可视化（GUI）——**必须**套内存看门狗（本机 15.6G RAM，Kit GUI 曾抖死整机）
bash scripts/gui_guard.sh -- bash scripts/play.sh --task G1DArm-Reach --num_envs 2 --num_episodes 4
#   看门狗：MemAvailable<1500MB 整组击杀+按脚本名补刀；「无响应」弹窗点等待（首启编译着色器一次性，缓存后秒级）

# 真机部署：bash scripts/deploy_to_nx.sh（一键；含契约脚本一致性门禁）
#   链路 / 接口 / 参数见 src/g1_arm_controller_rl/README.md
```

> 项目自己的便捷脚本放 `scripts/`；框架官方脚本直接用 `external/unitree_rl_lab/scripts/`。

### 训练/评估语义
- **训练侧**：`train.sh` → `train.py` 只落原生 rsl_rl 定期快照 `model_<iter>.pt`（训练中不写 best）。
- **best 判据（ADR 0005，2026-09-05 实现）**：训练结束后跑 `eval_select_best.py` —— 遍历该 run 全部
  `model_<iter>.pt`，用 Play 版干净配置逐 ckpt 评估，按「成功率优先、并列看 mean reward」挑最优，
  复制为 `model_best.pt`。`policy_export.py` 默认优先取该文件导出 ONNX。
- **eval/回放侧**：`eval_reach.py` **必须走 Play 版 cfg**——弃 `hydra_task_config`（源码硬编码取训练 cfg），用 `load_cfg_from_registry(task, "play_env_cfg_entry_point")` 显式加载（对齐 unitree play.py）。Play 版旁路课程/DR、复位 mode=home、hold_state 关 → 口径可复现，与 ≥90% 基线定义一致。

### 云端 4090 训练（算力自由平台，2026-08-27 实测）
- **镜像选 `IsaacSim5.1+IsaacLab-2.3.2`（208/209）**，与本地同代（IsaacSim 5.1 + IsaacLab 2.3.2）。**勿选** `IsaacSim5.0+IsaacLab-2.2.1`（100114，旧版 API 不兼容）。
- **pip 版 IsaacLab 与本地 git main 有 3 处 rsl_rl 配置 API 差异** → 必须先 `bash scripts/apply_cloud_patch.sh` 打补丁（本地 git main 的 isaaclab_rl/rsl_rl 5 文件覆盖云端，补 RslRlMLPModelCfg 等新类 + handle_deprecated_rsl_rl_cfg）。坑全记录 `docs/cloud_4090_pitfalls.md`。
- **云端无 `isaaclab.sh`**，直接 `python src/g1d_rl/train/train.py --headless --task G1DArm-Reach ...`（pip 版 Kit 自动初始化，等价本地 `isaaclab.sh -p`）。
- **云端 rsl_rl 预装 3.0.1**，需 `pip install "rsl-rl-lib==5.0.1"`（本项目按 5.x 编写）。
- 流程：租 4090 → 上传 `g1d_rl_upload.tar.gz` → `bash scripts/init_cloud.sh`（自动补丁+装包+冒烟）→ `nohup python train.py --headless --num_envs 2048 --max_iterations 50000 &`。手册 `docs/cloud_4090_deploy.md`。
- 4090 24GB 可上 **2048 envs**（本地 4060Ti 8GB 只能 512），训练快 3~5 倍。

## 开发注意

- **进度同步（强制）**：每完成一个阶段 / 一次训练 / 一个关键 bug 修复 / 一次决策变更后，**必须**更新 `PROGRESS.md`；决策变化同步 `docs/CONTEXT.md`。
- **当前阶段状态**：见本文件头部「当前状态」段（单一来源，避免双份维护漂移）。
- **契约同步**：契约三脚本（`deploy_contract.py` / `rl_policy_node.py` / `target_publisher.py`）在
  `src/g1d_rl/deploy/` 与 `src/g1_arm_controller_rl/scripts/` 各存一份**逐字节相同**的拷贝，改一侧须 `cp` 另一侧；
  `scripts/deploy_to_nx.sh` 的 Step 0 会 `cmp` 校验，不一致即中止部署。
- **文档分层**：`docs/pitfalls_*`、`docs/archive/`、ADR、`PROGRESS.md` 保留历史叙述（坑库 / 决策档案）；
  代码注释与当前口径文档（README / 本文件 / 包 README）**只陈述当前有效事实**，不写「曾经 / 已废弃 / 勿按老代码」。
- **参考仓库不入库**：`external/` 可重克隆，改 frameworks 应回上游。
- **许可约定**：本项目 Apache-2.0（根 `LICENSE`）。新增**第一方**源文件须在文件首加 `SPDX-License-Identifier: Apache-2.0`（shebang 脚本标在其后）；**上游衍生文件保留其原许可头，勿改标**（如 `scripts/cloud_patch/*.py` 源自 IsaacLab，为 BSD-3-Clause）。
- **代码风格**：python 遵循 [pyproject.toml](src/g1d_rl/pyproject.toml) 的 isort/black + flake8 约定（对齐 unitree_rl_lab）。
- **执行层日志静音**：热路径（`onControlTimer` / `onPlannedTrajectory`，50Hz）的常态日志保留 `INFO`
  （`Accepted` 1s 节流 + 2 处「执行完成」）——**排障优先**。演示/录制要安静时套用静音版存档
  （`git log --all --oneline --grep="静音版·存档"` → cherry-pick，6 处降 `DEBUG`），或给节点加
  `--ros-args --log-level WARN`；确认轨迹是否到达看 `ros2 topic hz /planned_joint_trajectory_L`。
