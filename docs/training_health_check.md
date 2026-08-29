# 训练健康度速查表（G1D RL）

> **用途**：训练中快速判断是否健康。每个字段含义 + 健康/危险判断。
> **数据来源**：训练日志 `train_50k.log`（或 `tail -f` 实时看）。
> **方法**：SSH 云端 → `grep -E "关键字段" train_50k.log | tail -N`。

---

## 一、字段速查（逐项拆解）

### 1. 进度类
| 字段 | 含义 | 判断 |
|------|------|------|
| `Learning iteration x/50000` | 当前训练轮数 | 看进度百分比 |
| `Total steps: N` | 累计环境步数（训练量） | = 全局步数（课程用这个） |
| `ETA: xx:xx:xx` | 预计剩余时间 | 参考，不必细看 |

### 2. 性能类（GPU 吃饱没）
| 字段 | 含义 | 健康 | 危险 |
|------|------|------|------|
| `Steps per second` | 每秒环境步数（吞吐量） | 稳定（本项目 4096 envs ~11万） | 骤降（卡死/OOM 前兆） |
| `Collection time` | 采集经验耗时（跑机械臂） | 占总时长大头（~90%） | 异常增长 |
| `Learning time` | 更新网络耗时 | 占比小（GPU 算力够） | 骤增（卡顿） |

> **看这组**：Collection >> Learning = 瓶颈在物理仿真，不在网络。加 envs 提速有限（物理管线饱和）。

### 3. 学习质量类（网络学得好不好）
| 字段 | 含义 | 健康 | 危险 |
|------|------|------|------|
| `Mean value loss` | 价值网络预测误差 | 低（~0.02） | 飙到巨大值（>1） |
| `Mean surrogate loss` | PPO 目标函数值 | 接近 0 或微负 | 不单独判断 |
| `Mean entropy loss` | 策略熵（探索程度，负号） | 早期高，**平稳缓慢下降** | **骤降到接近 0 = 策略坍缩** |
| `Mean action std` | 动作噪声（探索大小） | 正常 0.1~0.5 | 骤降 0（坍缩）或发散 |

### 4. 任务表现类（机器人干得怎么样）——最重要
奖励分解：**正=该项做得好，负=在罚**。

| 字段 | 含义 | 健康 | 危险 |
|------|------|------|------|
| `reach_pos_l2` | 末端位置误差惩罚 | 接近 0（如 -0.01） | 长期大（如 -0.5+） |
| `reach_orient_l2` | 末端姿态误差惩罚 | 接近 0（如 -0.05） | 长期大 |
| `action_l2` | 动作幅度惩罚（防猛动） | 小 | 大（动作粗暴） |
| `action_rate` | 动作变化率惩罚（防抖） | 小 | 大（抖动） |
| `path_penalty` | 路径惩罚（防绕远） | 很小 | 大（绕远） |
| `joint_out_of_bound` | 关节出界惩罚 | **恒 0** | 非 0（越界 bug） |
| `near_bonus` | 接近目标奖励 | 正（靠近中） | 恒 0 |
| `success_bonus` | **达成目标奖励** | **正且大（如 +1.2）** | 恒 0（没学会） |
| `Mean reward` | 总奖励（各项加权和） | **正且高，趋势上升** | 持续暴跌/长期不动 |

### 5. 终止类
| 字段 | 含义 | 健康 |
|------|------|------|
| `Episode_Termination/time_out` | 是否撑满 episode 超时结束 | 接近 1.0（撑满） |

---

## 二、30 秒健康速查口诀

```
看 3 组就够：
1. Mean reward 总和    → 升了没（整体趋势）
2. success_bonus       → 有没有真学会（是否达成目标）
3. entropy / action_std → 有没有学死（坍缩）
外加：value loss 低、reach 误差小、无 NaN、time_out=1
```

**危险信号清单**（任一出现立即处理）：
- ❌ `NaN` / `nan`（数值爆炸）
- ❌ `out of memory` / `CUDA error`（显存爆）
- ❌ entropy 骤降到 0（策略坍缩）
- ❌ value loss 飙到 >1
- ❌ reward 持续暴跌（-100+）
- ❌ 进程退出 / 日志 2 分钟无更新（卡死）

---

## 三、怎么查「学到哪一课程阶段」

### 课程表（写在代码 `mdp/commands.py: default_follow_curriculum()`）

| 阶段 | 进入步数（全局） | 对应 iter | 内容 |
|------|---------------|-----------|------|
| **0** | 0 | 0 | 静态到位（目标固定） |
| **1** | 200,000 | 8333 | 小幅跳变 ±2cm / 0.5Hz |
| **2** | 500,000 | 20833 | 中幅跳变 ±5cm / 0.67Hz |
| **3** | 800,000 | 33333 | 大幅跳变 ±15cm / 0.83Hz + push 0.15 |
| **4** | 1,000,000 | 41666 | 全范围重采样 + push 0.30 |

**注**：步数 = 全局控制步数（Total steps），÷24 = 对应迭代数（因为 24 步/env/iter）。

### 怎么看当前阶段

**方法 1：看日志的阶段切换记录**（切换时才打一行）
```bash
grep "课程阶段" /root/train_50k.log | tail -1
# 输出: [TargetPoseCommand] 课程阶段 X @ global_step=N: ...
```

**方法 2：按当前 Total steps 对照表**（最准，不用等日志）
```bash
grep -oE "Total steps: [0-9]+" /root/train_50k.log | tail -1
# 拿 N 对照上表
```

---

## 四、课程阶段是写死的吗？

**是，但可调**：
- **写死**：`default_follow_curriculum()`（commands.py）定义了默认 5 阶段表
- **可调**：`G1D_CURRICULUM_SCALE` 环境变量可以缩放所有阶段的 `step` 阈值（冒烟时用 1e-6 快速跳阶段）
- **旁路**：Play/eval 配置 `curriculum_enable=False`，课程不生效

---

## 五、30 分钟速查命令（一条搞定）

```bash
# SSH 到云端后
grep -oE "Learning iteration [0-9]+/50000" /root/train_50k.log | tail -1            # 进度
grep -E "Mean reward|success_bonus|Mean entropy loss" /root/train_50k.log | tail -6  # 健康3项
grep -oE "Total steps: [0-9]+" /root/train_50k.log | tail -1                         # 全局步数
ps aux | grep "max_iterations" | grep -v grep | head -1                              # 进程
grep -icE "nan|out of memory|traceback" /root/train_50k.log                          # 异常（0=好）
```
