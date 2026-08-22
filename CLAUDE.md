# CLAUDE.md — G1D 机械臂 Isaac RL 工作空间

> 新工作空间的 Claude 上下文。所有 RL 开发以此为准。
> **开发阶段背景只维护本文件，README 到最终交付时才写。**
> **当前状态**：G1DArm-Reach 实现已填充、Isaac Lab 环境**已装毕**（env_isaaclab + IsaacSim 5.1 + IsaacLab 0.54 + rsl_rl）、单臂 USD **已生成**（`assets/robots/g1d/g1d_left_arm.usd`）、**编译验证已全绿**（M1/M2/M3 全 PASS）、**训练入口已打通**（NaN 双根因修复后 30iter 冒烟全绿：4942 steps/s、episode 331 步、零异常终止）、**v2 资产权威源已入库**（整机 `g1_d.urdf` 实证与参考 MJCF 同源，见 g1d/README.md）。主线=**发起完整训练**（`train.sh --task G1DArm-Reach`，num_envs 按 8GB 显存定）。详见 [PROGRESS.md](PROGRESS.md)。

## 文档索引

| 文档 | 说明 |
|------|------|
| [PROGRESS.md](PROGRESS.md) | **开发进度日志 + Todo**（新对话先读这个 + 本文件） |
| [docs/pitfalls_mujoco_to_isaac.md](docs/pitfalls_mujoco_to_isaac.md) | **迁移踩坑实录**（编译验证→训练跑通 ~25 坑：版本/接口/语义/工具链 + 迁移推荐做法，同类项目必读） |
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
│       │       ├── imitations/ # 行为克隆/模仿参考（可选）
│       │       └── *_env_cfg.py  # 任务环境配置
│       ├── utils/          # 导出部署配置等工具
│       ├── train/          # 训练相关辅助
│       ├── eval/           # 评估/可视化
│       └── deploy/         # ONNX 导出 / ROS2 部署
├── config/                 # 环境/任务配置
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
4. **每个 RigidBody link 都须 `AddResetXformStackOp()`**，缺则 PhysX 报 "missing xformstack reset" 嵌套警告 + dof=0。
5. **link 本地位姿必须恢复 quat**（参考 XML 8 个 link 含非单位 quat）：独立 `AddTranslateOp`+`AddOrientOp`（勿用 XformCommonAPI 欧拉角）；orient op 默认 float 精度用 `Gf.Quatf`。
6. **joint 限位写 schema 内建属性**：`physics:lowerLimit`/`physics:upperLimit`（**非** `lowLimit`/`highLimit`，后者非 schema 属性 PhysX 读不到→限位退化为 ±3.4e38）。**无需 LimitAPI**（此版 `LimitAPI.Apply` 是多实例签名需带 name；8-21 曾误判）。驱动写 `physics:drive:angular:*`。
7. **限位单位 = 度（degrees）**：usdPhysics joint 角度限位单位是度，XML `range`/Isaac 内部是弧度。写入前必须 `math.degrees()` 换算，否则 PhysX 当度→转弧缩小 ~57.3×（实测 shoulder_pitch -3.089rad 写成 -3.089 会读回 -0.054rad）。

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

# 真机部署 / sim2sim，见 external/unitree_rl_lab/README.md（Deploy 章节）
```

> 项目自己的便捷脚本放 `scripts/`；框架官方脚本直接用 `external/unitree_rl_lab/scripts/`。

## 开发注意

- **进度同步（强制）**：每完成一个阶段 / 一次训练 / 一个关键 bug 修复 / 一次决策变更后，**必须**更新 `PROGRESS.md`；决策变化同步 `docs/CONTEXT.md`。
- **当前阶段状态**：需求已通过 grill 明确（基础 reaching，决策见 `docs/CONTEXT.md` + `docs/adr/`）；env_cfg/mdp 已按参考 config.py 全量填充；**编译验证已全绿**（M1/M2/M3 全 PASS，8/22 run7 实测）；**训练入口已打通**（NaN 双根因修复：actuator `armature=0.01` + USD 自碰撞 28 对全互斥；30iter 冒烟通过）。**主线=发起完整训练**：`train.sh --task G1DArm-Reach` → eval 验收（首次成功率≥90%）。⚠️ RTX 4060 Ti 8GB 显存小，num_envs 需按显存调整（冒烟 64 env 通过，1024 需实测）。
- **参考仓库不入库**：`external/` 可重克隆，改 frameworks 应回上游。
- **代码风格**：python 遵循 [pyproject.toml](src/g1d_rl/pyproject.toml) 的 isort/black + flake8 约定（对齐 unitree_rl_lab）。
