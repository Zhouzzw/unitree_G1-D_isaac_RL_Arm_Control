# ADR 0005：best model 判据改为 eval 环境评估（训练中定期 eval）

## 状态

**已拍板，待实现**（2026-08-28 决策；本次 50k 云端训练跑完后再改代码执行）

## 背景

当前 `BestModelOnPolicyRunner`（train.py）用**训练 reward 均值**（`logger.rewbuffer`，最近 ≤100 episode）
判 best 并落盘 `model_best.pt`。用户指出：训练 reward 受课程/DR 干扰（质量随机、PD 增益±20%、
动作延迟、push），不能代表真实能力；**best 应该基于 eval 环境评估**（Play 版，关课程/DR，口径干净）。

## 决策

**以后训练采用「训练中定期跑 eval，eval 分数创新高才存 best」框架**，具体参数（用户拍板）：

| 参数 | 值 |
|------|-----|
| eval 频率 | 每 **500 iter** 跑一次 |
| eval 规模 | **128 envs × 100 episodes**（Play 版 cfg，关课程/DR） |
| best 判据 | **eval 平均 reward**（非成功率） |
| eval 环境 | 训练中临时起 Play 版小环境（复用 `eval_reach.py` 逻辑，同 GPU 并行，显存余量充足） |
| 比较逻辑 | eval 平均 reward > 历史 best → 覆盖 `model_best.pt` |

## 动机 / 为什么改

1. **训练 reward ≠ 真实能力**：训练版课程/DR 全开，reward 是「有干扰下的表现」；eval 版旁路，
   是「干净口径」，与 ≥90% 基线定义一致（见 CLAUDE.md eval 语义）。
2. **业界标准做法**：legged_gym 等主流框架即「定期 eval + eval 分数判 best」，比训练 reward 代理指标可靠。
3. **本轮实测证据**：训练 reward 已到平台期（+12 左右），但 eval 成功率才能反映是否真的学会。
   当前 best（iter 10100, train_reward 13.33）未必是 eval 最优。

## 技术要点（实现时注意）

- **显存可行性**：4090 训练 4096 envs 仅用 ~4GB/24GB，开 128 envs eval 环境（<1GB）余量充足。
- **eval 复用**：`eval_reach.py` 已有 Play cfg 加载 + 确定性推理范式
  （`load_cfg_from_registry(task, "play_env_cfg_entry_point")` + `get_inference_policy`），可直接复用。
- **不打断训练**：eval 在 `save()` 钩子里按频率触发（对齐现 best 机制位置），或用独立线程；
  eval 期间训练主循环可暂停或并行（同 GPU 需协调）。
- **旧的训练 reward 判据**：改为仅作参考指标记录，不再作为 best 保存判据。
- **兼容性**：`model_best.pt` 格式不变（含 `alg.save()` + `iter` + `infos`），eval 加载逻辑不变。

## 后果

- 训练侧：训练中多一块 eval 开销（每 500 iter 跑一次 ~1 分钟，占比小）。
- best 语义：从「训练 reward 最优」变为「eval 干净口径最优」——更接近最终验收指标。
- 部署/回放侧：零改动。eval_reach.py 仍优先加载 `model_best.pt`。
- 本轮云端 50k 训练：**保持旧逻辑跑完**（不中断），新框架从下轮训练起生效。

## 否决项（评估过未采纳）

- 用 eval **成功率**判 best：用户本轮选了平均 reward（更综合，含各项奖励）。成功率可作辅助指标记录。
- eval 频率更高（每 100 iter）：开销占比大，可能拖慢训练，性价比低。
- 训练结束统一跑一次 eval 选 best：best 无法中途覆盖，且只能评估「最终模型」而非「过程最优」。

## 待办（本次训练跑完后执行）

- [ ] 改造 `BestModelOnPolicyRunner`：`save()` 内按 eval_interval 触发 Play 版 eval，用 eval 平均 reward 判 best
- [ ] 从 `eval_reach.py` 提取可复用的 eval 函数（Play cfg 加载 + 推理 + 平均 reward 计算）
- [ ] 参数化：`eval_interval=500`、`eval_envs=128`、`eval_episodes=100`
- [ ] 冒烟验证：短训跑通 eval 触发 + best 覆盖逻辑
