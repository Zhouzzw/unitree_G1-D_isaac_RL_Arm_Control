# ADR 0005：best model 判据改为 eval 环境评估（训练后全量挑选）

## 状态

**✅ 已实现**（2026-09-05，实现方式与原文有偏差，见下「实现偏差」）。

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

- 用 eval **成功率**判 best：~~用户本轮选了平均 reward~~ **推翻（2026-09-05 落地时改判）**：成功率为主判据、
  并列看 mean reward——因为成功率才是 ≥90% 验收线，更贴"部署时真正能不能用"。reward 作参考记录。
- eval 频率更高（每 100 iter）：开销占比大，可能拖慢训练，性价比低。
- 训练结束统一跑一次 eval 选 best：best 无法中途覆盖，且只能评估「最终模型」而非「过程最优」。

## ✅ 实现记录（2026-09-05，含与原文偏差）

### 实现偏差：训练中定期 eval → 训练后全量挑选
- 原文设想"训练中每 500 iter 跑 Play eval"。落地时发现 **Isaac Lab `SimulationContext` 是进程级单例**
  （external/IsaacLab/.../sim/simulation_context.py:60 "not possible to create multiple instances"），
  **同一进程无法并跑训练 env(4096臂) + eval Play env(128臂)**，也无法中途无痛拆建（rsl_rl `learn()`
  铁板循环持有 obs）。训练中实时 eval 需双 Kit 进程（云端可行、本地 4060Ti 8GB 吃紧）。
- **用户拍板改方案**：不做训练中实时 eval。训练正常存 `model_<it>.pt` 快照；**训练结束后**单独跑
  `eval_select_best.py` 遍历该 run 全部 checkpoint、逐个 Play-eval，按成功率（并列看 reward）挑最优
  复制为 `model_best.pt`。训练中途无 best（崩溃有快照兜底，可随时重跑挑选器）。
- 原"训练 reward 判 best"的 `BestModelOnPolicyRunner` 已从 train.py **删除**（改用原生 `OnPolicyRunner`）。

### 落地改动
1. `src/g1d_rl/train/train.py`：删 `BestModelOnPolicyRunner`（不再按训练 reward 覆盖 model_best.pt），
   训练只存原生 rsl_rl 快照。加 ADR 0005 说明注释。
2. `src/g1d_rl/eval/eval_reach.py`：抽出模块级 `evaluate_checkpoint(env, policy, num_episodes, ...)`
   返回指标 dict（success_rate/mean_reward/pos_err/orient_err/records），供挑选器与单跑共用。
   ⚠️ 关键修复：reset 与 step 统一包 `torch.inference_mode()`——否则同 env 连续评估多 ckpt 时，
   第二次 reset 对上次 step 产出的 inference buffer inplace 报
   "Inplace update to inference tensor outside InferenceMode"（实测 49600 成功、49700 起全失败）。
3. `src/g1d_rl/eval/eval_select_best.py`（新增）：训练后一次性挑选器——遍历 run 下 model_*.pt，
   单个 Play env + 每 ckpt 重建 runner 评估，成功率优先挑 best 复制为 model_best.pt，打印排行榜。
4. 文档：本 ADR + PROGRESS.md 同步。

### 验证（2026-09-05）
- 用云端 50k run（2026-08-29_09-14-34，27 ckpt）实测：遍历 49600/49700/49800 全评估成功，
  排行榜正常，挑出 best=49600（success 83.3% @ 20eps/8envs）→ 与人工/旧训练器挑的 best(49600) 一致。
- 评估强化项（成功率优先 + 失败分箱 + 排行榜）随 eval_select_best 生效。

## 实施（2026-09-05 已全部落地）

- [x] 改造 `BestModelOnPolicyRunner`：~~`save()` 内按 eval_interval 触发 Play 版 eval~~ **实现改为训练后全量挑（见上）**
- [x] 从 `eval_reach.py` 提取可复用的 eval 函数（Play cfg 加载 + 推理 + 平均 reward 计算）
- [x] 参数化：~~`eval_interval=500`、`eval_envs=128`、`eval_episodes=100`~~ **改为 CLI 参数 num_envs/num_episodes/iters**
- [x] 冒烟验证：短训跑通 eval 触发 + best 覆盖逻辑
