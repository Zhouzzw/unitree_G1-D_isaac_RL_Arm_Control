# 归档快照（原 PROGRESS.md）

## 🏷️ 2026-08-27 · eval 口径修复 + best model 保存 + 5K 冒烟验证

**结论**：打通「eval 纯口径 + best 模型」评估闭环——① eval 弃 hydra_task_config（硬编码取训练
cfg）改显式加载 `play_env_cfg_entry_point`（Play 版旁路课程/DR，口径可复现，对齐 unitree play.py）；
② 训练侧新增 `BestModelOnPolicyRunner` 按 episode 奖励均值落盘 `model_best.pt`（rsl_rl 5.x 无原生
best 机制，仅定期快照+final）；③ 顺带修 `hold_joint_state` 缺 enable 门控（Play 版会覆盖 home 复位
→ eval 起始位形不可复现）。5K 冒烟全绿：零 NaN、reward -0.66→5.4、best 17 次随提升更新、
eval 64.1%（5K 早期策略，仅链路验证非基线）。

| 维度 | 状态 |
|------|------|
| 主线 | ✅ 评估闭环改造+验证完成；下一步 **50k 从头重训**（课程全表 + 任意位形复位 + best 追踪）→ eval 新基线 ≥90% |
| Commit | ✅ `847c72e`（docs 部署命令语义）+ `30933ee`（eval 口径+best model+hold_state 门控），工作树干净 |

### ✅ 完成（Δ 自「课程+DR 改造」）
| 项 | 位置 | 说明 |
|----|------|------|
| eval 加载 Play cfg | eval/eval_reach.py | 弃 `@hydra_task_config`（源码硬编码 env_cfg_entry_point=训练版）→ `load_cfg_from_registry(task,"play_env_cfg_entry_point")`；`parse_known_args`+sys.argv 重写改 `parse_args()` |
| eval 优先 best | eval/eval_reach.py | checkpoint 选择：`model_best.pt` 存在则优先，无则数字最大（过滤非数字防 `int("best")` 崩溃） |
| best model 保存 | train/train.py | `BestModelOnPolicyRunner(OnPolicyRunner)` 重写 `save()`：`logger.rewbuffer`（≤100 完成 episode 奖励）均值判 best，最优额外写 `model_best.pt`（同格式可续训/eval 加载）；比较频率=save_interval，不打断训练 |
| hold_state 门控 | events.py + default_env_cfg.py | `hold_joint_state` 加 `enable: bool=True`；训练/Play 默认 False（防保真复位覆盖 home 复位 → eval 起始位形不可复现） |
| 文档沉淀 | docs/pitfalls_mujoco_to_isaac.md | §4.2 部署命令语义差异（跨步积分器 vs 锚实测）+ §6 方法论第 9 条「先选免疫机制」+ TL;DR 第 4 条 |
| 5K 冒烟 | 训练+eval | 零 NaN、19345 steps/s、reward -0.66→5.4、`model_best` 17 次更新（iter0→4900）；eval 50episode：64.1%（23/23 双超，5K 早期正常） |

### 🧭 决策
| 决策 | 结论 | 沉淀 |
|------|------|------|
| eval 口径 | **Play 版旁路课程/DR**（可复现、对齐 ≥90% 基线定义）；训练版保留课程/DR 用于学习 | — 会话内（代码已定稿） |
| best 指标 | episode 奖励均值（`logger.rewbuffer`）而非 eval 触发——不打断训练、无 eval 开销；best 代表「最近 ~100 episode 最优」 | — |
| hold_state | 训练/Play 默认关（纯任意位形 / 纯 home 复位），与 08-27 快照「默认关」意图对齐 | — |

### 🔴 坑（勿重踩）
| 现象 | 根因 | 解决 | #tag |
|------|------|------|------|
| eval 口径脏（课程/DR 全开下测） | `hydra_task_config` 源码硬编码 `env_cfg_entry_point`（训练版），不看 `--episode_type` | 弃 hydra，显式 `load_cfg_from_registry(play_env_cfg_entry_point)` | #tag: eval #tag: 配置 |
| `glob("model_*.pt")` 匹配到 `model_best.pt` 后 `int("best")` 崩溃 | basename split 后取非数字段 | checkpoint 过滤 `split("_")[1][0].isdigit()` | #tag: eval #tag: checkpoint |
| Play 版复位起点漂移 | `hold_joint_state` 每次 reset 写「当前位形」覆盖 `reset_arm_joints` 的 home 复位（EventManager 按声明顺序后写者胜出） | `hold_joint_state` 加 `enable` 门控，Play 显式 False | #tag: eval #tag: reset |
| rsl_rl 无 best model | `OnPolicyRunner.learn()` 仅 `save_interval` 快照 + 末尾 final，无任何奖励比较 | 子类化重写 `save()` 加 best 落盘 | #tag: 训练 #tag: checkpoint |

### 💡 关键发现
- rsl_rl 5.x 的 `logger.rewbuffer`（deque maxlen=100）是现成的「最近完成 episode 累计奖励」代理指标，`log()` 在 `save()` 前更新 → `save()` 里读即最新。(#tag: 训练 #tag: checkpoint)
- EventManager reset 模式按 cfg 声明顺序执行，多个写位形 term 并存 = 后写者胜出——任何「复位语义」门控必须显式，不能靠等幂兜底。(#tag: reset)
- eval 的 cfg 加载路径是架构级决定：`hydra_task_config` 永远取训练版，官方 play.py 用 `load_cfg_from_registry` 显式取 Play 版——本项目已对齐。(#tag: eval #tag: 配置)

### 🚀 下会话指令
1. **50k 从头重训**（课程全表 + 任意位形复位 + best model 追踪）：
   `bash scripts/train.sh --task G1DArm-Reach --num_envs 512 --max_iterations 50000`（⚠️ 勿与 eval/GUI 并发）
2. 重训完成 → eval 新基线 ≥90%：`bash scripts/play.sh --headless --num_episodes 200`（**自动优先选 model_best.pt**，Play 口径可比）
3. GUI 复验：目标红球随课程阶段跳变 + 复位起点任意（gui_guard 套看门狗）
4. 观察项：若「双超」仍高 → 优先重启 IK 预检（ADR 0004 否决项）；或收窄 θ/roll 至 ±60°
5. 可选：`hold_joint_state`（真机执行中切目标连续性）/ `full_half`（防依赖 EE 初始观测）

> 承接 <08-27 课程+DR 改造>：复位改造 ✓ 已提交（49b71c9）｜本快照=评估闭环打通｜下一步=50k 重训
