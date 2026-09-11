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
| **best 判据改造** | ✅ | ADR 0005：训练后 Play-eval 全量挑选 best（成功率优先，eval_select_best.py） |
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
                                       │  ADR 0005 ✅: 训练后 Play-eval 全量挑选 best（eval_select_best.py）
                                       ▼
src/g1d_rl/deploy/policy_export.py ──导出──▶  models/g1d_arm_reach_policy.onnx (+deploy_cfg.json)
                                       │  PyTorch 一致性 ~5e-05
                                       ▼
src/g1_arm_controller_rl ──部署──▶  NX 真机（scripts/deploy_to_nx.sh 一键部署）
   scripts/deploy_contract.py  ─ 契约单一定义源（球域/obs/话题）
   scripts/rl_policy_node.py   ─ onnxruntime 推理 50Hz
   scripts/target_publisher.py ─ 目标下发调试
```

> **换模型 = 重导出 onnx → `bash scripts/deploy_to_nx.sh`**（rsync 部署包+onnx → NX real 编译），链路代码零改动。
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
| best 判据 | ✅ ADR 0005 已实现：训练后 Play-eval 全量挑选（eval_select_best.py） |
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
**从零重新安装 / 完整编译流程见 [docs/依赖编译指南.md](docs/依赖编译指南.md)**（训练侧 / 云 4090 / 部署侧三条工具链的权威入口）。

```bash
conda activate env_isaaclab
pip install -e src        # 安装 g1d_rl 训练包（打包定义 src/setup.py）
```

## 10. 注意事项

1. **本地 8GB 显存**：num_envs 按显存调整（冒烟 128 / 常用 512，勿贪大）
2. **评估勿与训练并发**：双 Isaac Kit 抢内存会卡死（本机 15.6G RAM），等等训练完单跑
3. **GUI 可视化套内存看门狗** `gui_guard.sh`（Kit GUI 曾抖死整机）
4. **ADR 0005 已实现**：best = 训练后 Play-eval 全量挑选（eval_select_best.py），勿再手工按训练 reward 挑 best
5. **`agent_cfg.resume` = False（上游默认，已核实）**：`train.py` 按此从零训练；续训是临时操作（云端断点续跑用过），训练新模型前确认保持 False
6. **开发背景只维护 CLAUDE.md / PROGRESS.md**，缺失信息以这两个为准

---

*训练/决策演进细节：`CLAUDE.md`（静态基线）+ `PROGRESS.md`（快照日志）+ `docs/`（ADR + 术语表 + 踩坑实录）。*
*部署包（NX 真机）专项文档见 `src/g1_arm_controller_rl/README.md`。*


