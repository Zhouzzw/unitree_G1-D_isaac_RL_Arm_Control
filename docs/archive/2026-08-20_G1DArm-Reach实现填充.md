> 归档自 PROGRESS.md（2026-08-21 编译验证推进，移除出主档）。

## 🏷️ 2026-08-20 · G1DArm-Reach 实现填充（零资源 codegen）

**结论**：把参考项目 config.py + g1_reach_env.py 的 reaching 全量移植到 Isaac Lab 框架，代码全部落盘、`py_compile` 全过，但**未在 Isaac Lab 运行编译**（本机未装，内存占满）。达到「实现骨架可编译可交接，参数忠实直搬」的零资源目标。

| 维度 | 状态 |
|------|------|
| 主线 | 资产/动作/命令/观测/奖励/终止/事件/env_cfg/注册/自建train/eval/导出，全部完成 |
| Commit | ⚠️ **未 commit**（含骨架在内整体实现已落盘，建议随 CONTEXT/ADR 一起提交） |
| 遗留 | mesh→USD 未做；自定义 ActionTerm/CommandTerm 接口未编译验证；Isaac 未装 |

### ✅ 完成（Δ 自骨架）

| 项 | 位置/产出 | 说明 |
|----|----------|------|
| 资产 | `assets/robots/unitree_g1d.py` | 7 关节限位/PD(kp 200/120/40,kd分级)/effort 直搬 XML，`usd_path` 待 mesh→USD |
| Δq 动作 | `mdp/actions.py` | 自建 `JointDeltaPositionAction`：target=clamp(current+dq_max·a)，忠实决策 9 |
| 目标命令 | `mdp/commands.py` | `TargetPoseCommand`：Rx(roll)·Rz(theta) 四元数 w>0，episode 内固定 |
| 观测 | `mdp/observations.py` | 28 维：q_norm/dq/ee_pos/ee_quat/goal，位置/pos_obs_scale |
| 奖励 | `mdp/rewards.py` | 8 项权重 -1.0/-0.3/-0.01/-0.6/-0.01/-5.0/+5.0/+2.0 直搬 |
| 终止/事件 | `mdp/terminations.py`,`events.py` | time_out 固定 episode；重置关节点扰动 0.02；push 预留 |
| 主配置 | `robots/g1d/default_env_cfg.py` | `G1DArmReachCfg`/`G1DArmPlayEnvCfg`，50Hz、episode 8s、num_envs 1024 |
| 注册 | `robots/g1d/__init__.py` | gym.register `G1DArm-Reach`（链：tasks→manipulation→robots→g1d） |
| 训练入口 | `train/train.py` | 自建，`--task` 不受 external 白名单限制，import g1d_rl.tasks |
| 评估 | `eval/eval_reach.py` | 从 obs 段位解包 ee/goal，算首次成功率(≥90% 验收)/pos/orient/步数 |
| 部署导出 | `utils/export_deploy_cfg.py` | 训练/部署归一化契约(deploy_cfg.json)，第二里程碑前置 |
| 脚本 | `scripts/train.sh`,`play.sh` | 指向自建 `-m g1d_rl.train.train` / `eval_reach` |

### 🧭 决策（本会话确定）

| 决策 | 结论 | 是否沉淀 CLAUDE.md |
|------|------|--------------------|
| 动作实现 | 自建 Δq 增量（Std JointPositionActionCfg 语义漂移，恒 0 会漂回 default 不符合决策 9） | 建议沉淀 |
| 目标命令 | 用 CommandTerm（reset 重采样、episode 固定）替代 env 内嵌采样 | 建议沉淀 |
| 训练入口 | 自建 train.py（external `--task` choices 仅 Unitree-*，白名单限制） | 建议沉淀 |
| 部署契约 | 训练即导出 deploy_cfg.json 落盘 obs 归一化/Δq 常量（保证 C++ 复刻一致） | 建议沉淀 |

### 🔴 坑（勿重踩）

| 现象 | 根因 | 解决 | #tag |
|------|------|------|------|
| external train.py 不接受 G1DArm-* | `--task` choices 硬编码 Unitree-* 白名单 | 自建 train.py（choices=None + import g1d_rl.tasks） | #tag: 训练入口 |
| 任务注册不触发 | import_packages 必须经 tasks→manipulation→robots→g1d 链 | robots/__init__ `from . import g1d` 已接 | #tag: 注册 |
| obs 位置漂移 | 位置量(量级10^-1)与四元数分量(±1)差3~4倍，MLP 首层淹没 | 位置/pos_obs_scale=0.5 同量纲（固定常数，部署复刻） | #tag: obs |
| 动作传感器量级 | stdout 只读；内存 15G 满不能装/跑 Isaac | 零资源只 py_compile，等 mujoco 训完装 Isaac 再编译核对 | #tag: 资源 |

### 💡 关键发现

- **obs 段位即验收指标解包通道**：28 维 layout（ee_pos[14:17],ee_quat[17:21],goal_pos[21:24],goal_quat[24:28]）×pos_obs_scale 可直接还原位置/姿态误差，eval 无需额外传感器。
- 复用 isaaclab 官方 `time_out`/`apply_external_force_torque`，其余 reaching 函数本域自建（不依赖官方全套）。
- ImplicitActuatorCfg 以分级 kp/kv/effort 列表承载真机 PD，sim2real 基座。

### 🚀 下会话指令

1. **时装机**：等 mujoco 释放内存 → 装 Isaac Lab + `pip install -e src/g1d_rl` → `conda activate env_isaaclab`。
2. **编译核对（首要）**：跑 `python src/g1d_rl/train/train.py --headless --task G1DArm-Reach --num_envs 16`，核对 4 个未验证点：
   - 自建 `JointDeltaPositionAction`（ActionTerm 接口 processed_actions/reset/num_actions）
   - `TargetPoseCommand`（CommandTerm 抽象方法集）
   - obs 段位顺序与 `_SL` 切片
   - `ImplicitActuatorCfg` 列表长度/命名匹配
3. **mesh→USD**：按 ADR 0002 把参考 STL 转 USD，填 `G1D_ARM_USD_PATH`，核对关节名顺序/限位。
4. **训练→验收**：`bash scripts/train.sh --task G1DArm-Reach` 收敛后 `bash scripts/play.sh --headless --num_episodes 200`，首次成功率 ≥90%。
5. **别碰**：external/unitree_rl_lab 官方脚本；内存枯竭时启动 Isaac。
6. 决策「动作实现/目标命令/训练入口/部署契约」建议沉淀进 CLAUDE.md 对应节。

> 承接 <骨架搭建>：遗留项 — 装 Isaac / 填 env_cfg 已部分推进（env_cfg 已填，编译未过）；🔴 仍未装 Isaac、mesh 未转。

