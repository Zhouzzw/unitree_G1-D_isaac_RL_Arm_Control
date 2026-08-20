# CONTEXT.md — G1D 机械臂 Isaac 项目 术语表 + 决策

> **用途**：记录领域术语表与关键架构/训练决策（ADR）。
> **当前状态**：项目需求尚未明确。此文档将在 `/grill-with-docs` 之后填充。
> 决策记录规范参照参考项目：每项决策带日期、背景、选择、替代方案、影响。

---

## 术语表

_待 grill-with-docs 后填充（如：obs / reward / 动作空间 / 目标采样 / sim2sim / sim2real 等）。_

## 决策记录

_待 grill-with-docs 后填充（编号决策，如参考项目 CONTEXT.md 的 21 项决策）。_

## 环境与资源

| 项 | 值 | 备注 |
|----|----|------|
| GPU | RTX 4060 Ti 8GB | 显存偏小，训练规模需评估 |
| 物理引擎 | Isaac Sim / Isaac Lab (GPU) | 与参考项目 MuJoCo 不同 |
| RL 框架 | rsl_rl (PPO) via Isaac Lab | unitree_rl_lab 采用 |
| 参考框架 | unitree_rl_lab | `external/unitree_rl_lab` |
| 参考空间 | G1D_Arm_RL_ws (MuJoCo) | 本项目的"前身"，顶层组织仿照 |
