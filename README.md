# README.md — G1D 机械臂 Isaac RL 工作空间

> ⚠️ **开发期**：README 到最终交付时才写。开发背景见 [CLAUDE.md](CLAUDE.md) + [PROGRESS.md](PROGRESS.md)。
> 当前阶段：项目骨架搭建完成，需求待 grill-with-docs 明确。

## 进度状态

- [x] 项目骨架（目录 + CLAUDE.md + PROGRESS.md）
- [x] clone [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) → `external/`
- [ ] 需求明确（grill-with-docs）→ 填充 env_cfg
- [ ] 安装 Isaac Lab + 配置 G1D 资产
- [ ] 跑通训练

## 快速参考

```bash
# 激活 Isaac Lab 环境
conda activate env_isaaclab

# 训练 / 回放（详见 CLAUDE.md）
bash scripts/train.sh --task XXX
bash scripts/play.sh --task XXX
```
