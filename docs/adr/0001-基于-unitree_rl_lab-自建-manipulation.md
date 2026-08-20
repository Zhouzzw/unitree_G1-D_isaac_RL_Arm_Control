# 0001: 基于 unitree_rl_lab 自建 manipulation 任务

**状态**：accepted（2026-08-20）

## 决策

本项目在 `external/unitree_rl_lab`（Isaac Lab manager-based 框架）基础上，自建独立的 `src/g1d_rl` 环境包，在其中实现 G1D 左臂的单臂 manipulation（reaching）任务，而非向官方 unitree_rl_lab 仓库内直接添加任务代码。

## 背景与理由

- unitree_rl_lab 官方仅提供 locomotion（足式）与 mimic 任务，**无单臂 manipulation**，无法直接复用。
- 直接在 `external/unitree_rl_lab` 内的 `tasks/` 下添加代码，会被 `git pull`/重克隆冲掉（`external/` 不入库可重克隆），且污染官方参考仓库。
- 独立 `src/g1d_rl` 包通过 `gym.register` + `import_packages` 的同一套机制注册任务，结构对齐 unitree_rl_lab 的 `tasks/` 布局，后续可回投上游或保持独立。

## 备选方案（已排除）

1. **向官方 unitree_rl_lab 内添加任务代码** —— 会被重克隆冲掉，不可维护。
2. **直接基于 Isaac Lab 官方模板**（如 `Isaac-Lift-Cube-Franka`）独立建包，不参考 unitree_rl_lab —— 会丢失 unitree 资产配置、`unitree_rl_lab.sh` 训练链路、rsl_rl 入口的现成处理。

## 影响

- 训练入口需**自建**：官方 `scripts/rsl_rl/train.py` 的 task 过滤黑名单为 `"Unitree" in task_spec.id`，无法发现 `G1DArm-*` 任务（不修改 external 官方脚本）。
- `src/g1d_rl` 通过 `pip install -e`（pyproject.toml）以可编辑模式安装，能与 unitree_rl_lab 共存。