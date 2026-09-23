# 开发进度日志 — G1D 机械臂 Isaac RL 工作空间

> **用途**：记录当前开发进度，方便迁移到新对话时快速恢复上下文。
> **用法**：新对话开始时，让 Claude 先读此文件和 CLAUDE.md（CLAUDE.md 管不变的规则，本文件管变化的进度）。
> **更新时机**：每完成一个阶段 / 遇到一个关键问题 / 切换工作方向时（同步进度触发语）。
> ⚠️ 本文件**不入 git**（.gitignore 排除），仅本地保留。

---

## 📋 快照索引

| 日期 | 主题 | 摘要 | 状态 |
|------|------|------|------|
| 09-18 | **部署侧球域预检 + 定点演示脚本 + 执行层日志级别决策** | 域外 goal 立即 `code=1`（不再白等满 `exec_timeout` 报 `code=3`）；新增 `demo_goals.sh`（`--check` 三级校验）；日志先降 DEBUG 后**全恢复 INFO**，静音版存档于 git | ✅ 4 提交；🔴 待 NX 真机复验 |
| 09-15 | **全项目维护清扫（反过度设计 + 负面回声）** | 4 批次：修 3 处 P0（policy_export 默认导出崩 / setup_env 安装路径错）+ 删 6 文件与 15 处死代码死参数 + 契约单一来源收敛与部署前 cmp 门禁 + 文档过时矛盾 20 处与注释历史回声 40 处清理；58 文件 +327/−924，NX real 编译验证通过（分支 maintenance/cleanup） | ✅ 完成；🔴 未合并 |
| 09-11 | **开源前维护：Apache LICENSE + 从零依赖编译指南 + TODO + P3 清扫** | 参照 tesseract 项目补开源门面：LICENSE(Apache-2.0) + docs/依赖编译指南.md（从零构建三条工具链权威入口）+ TODO.md；P3 清扫=62 源文件加 SPDX 头 + maintainer 邮箱落真值；docker 否决(YAGNI) | ✅ 已实现；✅ 已提交 |
| 09-11 | **一键部署脚本 deploy_to_nx.sh 落地 + 7926677 编译 bug 修复** | 仿参考脚本+既有链路：本地 sim 编译→rsync 包+onnx→NX real 编译，端到端验证（MD5 全一致）；Step1 暴露 7926677 `node_` 未声明编译 bug → 已修 | ✅ 已实现+NX 验证；✅ 已提交 |

> 历史快照（09-11 action 到位判定及更早）已归档 → docs/archive/INDEX.md；本表列最近快照（上限 5 条）。

---

## 🏷️ 2026-09-18 · 部署侧球域预检 fail-fast + 定点演示脚本 + 执行层日志级别决策

**结论**：修掉「域外目标白等 10s、且报错码不对」的语义错——action server 收到 goal 先做球域预检，域外不转发
`/target_pose`、**立即** `PLANNING_TIMEOUT(1)`；新增 `demo_goals.sh` 定点序列演示（`--check` 做球域/姿态三级校验）；
执行层日志先按要求全降 DEBUG，随后**全部恢复 INFO**（排障优先），静音版作为存档提交留在 git 历史。

| 维度 | 状态 |
|------|------|
| 主线 | ✅ 4 提交（`01bd41d` `b8a98e3` `2436dc7` `deecbc3`）；本机 sim 冒烟 5 PASS / 0 FAIL |
| 遗留 | 🔴 NX 真机复验（C++/launch 改动尚未重新部署）；🟢 震颤验收(P1)、slamware 观察(P2) |

### ✅ 完成（Δ 自「全项目维护清扫」）

| 项 | 位置/commit | 说明 |
|----|------------|------|
| 球域预检 fail-fast | `arm_move_action_server.cpp` / `b8a98e3` | 域外 goal → 不转发 + `code=1`（实测 0.00s 返回；旧行为白等满 `exec_timeout` 10.5s 才报 `code=3`） |
| 球域参数注入 | `real_robot.launch.py` | `shell_center/r/elev/az` + `ws_pad_m` 由 launch 从 `deploy_contract` 注入；`ros2 param get` 实测逐值一致 |
| 冒烟扩到 4 场景 | `smoke_action_arrival.py` | 新增 T4 域外→立即 `code=1`；T2 改用契约采样取球域内远点；假位形换到球域内；修孤儿进程（`start_new_session`+`killpg`） |
| 定点演示脚本（新） | `scripts/demo_goals.sh` | 固定 SEQ 表逐点串行走 `/arm_move`；四元数由契约 `quat_from_rx_rz` 现算；`--check` 三级判定（实测用户 7 点表 → 0 FAIL / 4 注意） |
| target_publisher `--action` | `01bd41d` | 上一会话遗留：串行发目标 + 逐点到位结果/耗时 + 到位率汇总；两侧契约副本逐字节一致 |
| 执行层日志级别 | `2436dc7` → `deecbc3` | 先因刷屏把 6 处按拍日志降 DEBUG（存档提交），再按要求全恢复 INFO；净差异只剩启动日志多一项 `Velocity scale: on/off` |

### 🧭 决策

| 决策 | 结论 | 沉淀 |
|------|------|------|
| 执行层热路径日志 | **保留 INFO**（排障优先；降级运行时不可逆，见坑表）；安静需求走存档 cherry-pick 或 `--log-level WARN` | ✅ 已写入 CLAUDE.md「开发注意」 |
| 静音版保留方式 | 存档 = 独立 git 提交（`git log --grep="静音版·存档"` 可检索），不落补丁文件/额外分支 | ✅ 同上（CLAUDE.md 已写检索命令） |
| 域外目标处理 | Action 路径**进入执行前即失败**（`code=1`）；topic 直发仍由策略侧忽略 | ✅ 包 README §4.4/§8.4（单一来源） |

### 🔴 坑（勿重踩）

| 现象 | 根因 | 解决 | #tag |
|------|------|------|------|
| 发域外目标（如 `(0.150,0.500,0.250)`）机械臂不动，`趋近中: pos_err=0.037m` 却每 2s 重复、10s 后回 `code=3` | `rl_policy_node` 拒收时只 `return`、不清旧目标 → 保持轨迹仍 50Hz 外流 → action server「首帧轨迹=策略已启动」判据必真 → 目标没进执行却要等满 `exec_timeout` | action server 侧球域预检（`b8a98e3`） | #tag: 部署 #tag: 诊断 |
| 冒烟第二次运行客户端告警「more than one action server」 | `p.terminate()` 只杀 `ros2 launch/run` 包装进程，真节点成孤儿常驻 domain 0 | `start_new_session=True` + `os.killpg` 整组杀 | #tag: 仿真 #tag: 构建 |
| 冒烟 T1/T3 突然变 `code=1` | 假位形 `Q_FAKE` 的末端在球域外（el −71°），被预检改道 | 换成 FK 验过的球域内位形，并让脚本打印「末端在球域内」 | #tag: 仿真 |
| 日志降 DEBUG 后想临时看回来：`set_logger_level` 服务不存在、`RCUTILS_LOGGING_MIN_SEVERITY_THRESHOLD=DEBUG` 无效、`ros2 launch` 无 `--ros-args` 透传 | 本 build 未提供运行时切级手段 | 只能 `ros2 run … --ros-args --log-level DEBUG`，或套用存档提交整体切换 | #tag: 诊断 #tag: 命令格式 |

### 💡 关键发现

- #tag: 部署 — 「首帧轨迹 = 策略已启动」这类**间接判据**在有「保持流」的链路上天生不可靠；判据应绑到「本 goal 的目标是否被消费」，否则上游安全层拒收会被静默吞掉
- #tag: 校准 #tag: 采样 — 演示点要同时满足「训练原域内 + |姿态角|≤45°」：仅靠 `ws_pad` 放行的外圈点（`[0.37,0.43)` 可达率 35.4%）与 ±90° 姿态（联合可行率 28%）大概率超时；`demo_goals.sh --check` 会把这两类标「注意」
- #tag: 命令格式 — 录屏 webm（VP8、VFR、**奇数高**）转 mp4：需 `crop=trunc(iw/2)*2:trunc(ih/2)*2` 取偶 + `-vsync vfr` 保时长，否则 libx264/yuv420p 报错或补帧膨胀
- #tag: 诊断 — 上游「静默忽略」型安全层必须配一条**显式反馈**（日志/ack），否则下游只能靠超时反推

### 🚀 下会话指令

> 承接 <全项目维护清扫>：`maintenance/cleanup` 仍未合并、未 push；遗留 🟢 震颤验收、slamware 观察

1. **NX 真机复验**（P2 → TODO.md）：`bash scripts/deploy_to_nx.sh` 重编译部署后复验两条 —— ① 域外目标应立即 `code=1`（不再等 10s 报 `code=3`）；② `demo_goals.sh` 跑一遍表内 7 点到位率（02/04/05/06 为低可达风险点，见 `--check` 注意）
2. **合并前**：`maintenance/cleanup` 只验到编译层，真机起栈 + 发目标的运行验证仍待做
3. 可选：launch 加 `log_level` 参数（默认 `info`）——目前静音只能靠存档提交或 `ros2 run --log-level`
4. 可选：执行层加「>200ms 无新轨迹 → 进入保持」单次事件日志（真事件、不刷屏）
5. 已否决：把执行层常态日志长期降 DEBUG（运行时不可逆 + 丢排障信息）——静音改走存档/`--log-level`

---

## 🏷️ 2026-09-15 · 全项目维护清扫（反过度设计 + 负面回声）

**结论**：按「反过度设计（YAGNI）+ no-negative-echo」全量 review 全仓（源码/注释/文档），分 4 批次落地：
修 3 处 P0、删 6 文件与 15 处死代码死参数、契约口径收敛 + 部署前 cmp 门禁、清理文档过时/矛盾约 20 处
与历史回声注释约 40 处。**58 文件 +327/−924（0 新增文件）**，功能零退化，NX real 编译验证通过。
改动在独立分支 `maintenance/cleanup`（远程已发布），`main` 原版保持不动、未合并。

| 维度 | 状态 |
|------|------|
| 主线 | ✅ 4 批次清扫 + NX 部署验证通过（分支 `maintenance/cleanup`，未合并） |
| Commit | `f1561af`(A) `da4b1d6`(B) `7e80127`(C-1) `d9777bb`(C-2)，均已 push 分支 |
| 遗留 | 🔴 URDF 死引用 / meshes 瘦身（P3）；🟢 震颤验收(P1)、slamware 观察(P2) |

### ✅ 完成（Δ 自「开源前维护」）

| 项 | 位置 | 说明 |
|----|------|------|
| P0 修复 ×3 | `policy_export.py` / `setup_env.sh` / `g1d_rl/__init__.py` | ① 默认导出遇 `model_best.pt` 时 `int('best')` 崩溃 → 改为优先取 best；② 导出语义对齐 ADR 0005（现部署物本就是 best=iter 49600 导出）；③ 安装路径指向不存在的 `src/g1d_rl/setup.py` → `pip install -e src` |
| 死代码/死参数 ×15 | 训练侧 + 部署侧 + yaml | `out_of_reach` / `_frame_indices` / `apply_external_force_torque` re-export / `sendTrajectoryToRobot` / `disableArm` / `arm_group_name` / **`network_if` 参数链** / `ament_index_cpp` / 失效 `[build-system]` 等；`joint_limits.yaml` 只留被消费的 `soft_lower/upper` |
| 文件删除 ×6 | — | 3 个零引用调试脚本 + `imitations/` 空包 + 空占位 `config/` + `export_deploy_cfg.py` |
| 单一来源收敛 | deploy_contract 消费方 | `eval_reach` / `calibrate_workspace` 改为引用契约（绑定值实测逐位相同）；删无消费者的 `TOPIC_TRAJECTORY`；3 处「受运行约束必须重复」已注明原因 |
| 部署前门禁（新） | `deploy_to_nx.sh` Step 0 | 契约三脚本两侧 `cmp` 逐字节校验，不一致即中止（真实部署路径首验通过） |
| 文档/注释清理 | 根文档 + docs/ + 代码注释 | 文档确定性过时/矛盾约 20 处（含会导致 tar 报错的打包清单、脚本数三口径、坑1/坑3 矛盾）；注释历史回声约 40 处（保留约束、删变更日志；修掉 `target_freeze_enable` / `dds_link_test` 失效指涉） |
| 分支发布 | `origin/maintenance/cleanup` | 4 commit 迁出 main（main 退回 `0a5bf35` 与上游一致） |

### 🧭 决策

| 决策 | 结论 | 沉淀 |
|------|------|------|
| 导出默认 checkpoint | 优先最新 run 的 `model_best.pt`，无则退化取最大 iter + 告警 | ✅ 已写入 CLAUDE.md「训练/评估语义」 |
| 契约同步机制 | 两侧各存一份逐字节相同拷贝 + `deploy_to_nx.sh` Step 0 cmp 门禁 | ⏳ 见文末待确认 diff |
| 文档历史边界 | `docs/pitfalls_*` / `docs/archive/` / ADR / PROGRESS 保留历史（只修矛盾）；代码注释与当前口径文档只讲当前事实 | ⏳ 见文末待确认 diff |

### 🔴 坑（勿重踩）

| 现象 | 根因 | 解决 | #tag |
|------|------|------|------|
| `policy_export` 默认导出抛 `ValueError: invalid literal for int() with base 10: 'best'` | `glob("*/model_*.pt")` 命中 `model_best.pt`，排序键对其 `int()` 解析失败 | 排除非数字后缀 + 优先 best（ADR 0005 流程下 run 目录必有该文件） | #tag: checkpoint #tag: 部署 |
| 删根 `config/` 后云端打包命令 `tar` 报错 | 文档里的打包清单未随目录变更同步 | 已修；**改动目录/文件/符号后须 grep 全仓引用**（md 最易漏） | #tag: 文档 #tag: 构建 |
| 契约脚本两侧漂移无任何告警 | 两份拷贝靠人工记得同步 | 加 Step 0 cmp 门禁（不一致 exit 1 + 打印修复命令） | #tag: 部署 #tag: 架构 |

### 💡 关键发现

- #tag: 文档 — 删除目录/文件/符号后必须 grep 全仓引用，否则留下失效指引（本次抓到云端 tar 清单与 3 处脚本数口径）
- #tag: 架构 — "重复实现"分两类：可共享的改 import（eval/calibrate）；受运行约束必须重复的**注明原因**（免 Kit 不 import isaaclab、契约须自包含、torch vs numpy 计算栈）
- #tag: 文档 — 踩坑实录 / ADR / archive 是"历史应许之地"：no-negative-echo 不应清空它们，否则等于销毁可检索经验；只修其中的自相矛盾
- #tag: 部署 — ADR 0005 之后任何 `glob model_*.pt` 的排序/选取代码都要排除 `model_best.pt`

### 🚀 下会话指令

> 承接 <09-11 开源前维护>：遗留 🟢 仍在观察（震颤验收、slamware 域冲突）

1. **震颤验收**（P1）：NX 高抬目标保持 >5min 确认「少量偶发、不渐强」→ `TODO.md` P1
2. **URDF 死引用 / meshes 瘦身**（P3）：28 处缺失 `meshes/dex1_1/*.STL`、约 49/72 STL 未引用仍全量 install → `TODO.md` P3
3. 🟢 **slamware 域冲突观察**（P2）：常开场景偶发段错误先查 Slamware 是否换 domain/RMW → `TODO.md` P2
4. **合并前**：本次只验证到编译层（NX real 编译 ✅）；真机起栈发目标的运行验证仍待做。`maintenance/cleanup` 已在远程，未合并
5. **否决项**：docker/dev 容器（依赖走 conda + 云镜像，无重复建环境需求）；`commands.py` 的 box 采样分支不删（保留回滚能力）

### 📎 已沉淀 CLAUDE.md（2026-09-15）

**契约同步** + **文档分层** 两条规则已写入根 `CLAUDE.md`「开发注意」节（用户确认后落地）。

---

## 🏷️ 2026-09-11 · 开源前维护：Apache LICENSE + 从零依赖编译指南 + TODO + P3 清扫

**结论**：参照 `G1_D_Arm_tesseract_ws` 补齐开源门面——① 补 **Apache-2.0 LICENSE**（与 package.xml 已声明的
license 字段对齐）；② 新写 **`docs/依赖编译指南.md`**（从零构建权威入口：训练侧 IsaacLab / 云 4090 /
部署侧 ROS2 三条工具链 + DDS 一致性 + 坑速查，命令全部溯源既有实档）；③ 建 **TODO.md**（项目级待办/风险
唯一住所）；④ **P3 工程债清扫**：62 个第一方源文件加 SPDX 头 + maintainer 邮箱落真值。docker 容器评估后否决。

| 维度 | 状态 |
|------|------|
| 主线 | ✅ 开源门面 + P3 清扫 + 交付文档同步；🔴 **待**：震颤验证、slamware 观察（跨会话保留） |
| Commit | ✅ `2683132`(开源门面) `bc02175`(P3) `5f40d7f`(状态行) `5bf3c10`(resume 清理) `e7bca63`(交付文档同步)，均未 push |

### ✅ 完成（Δ 自「一键部署脚本」）
| 项 | 位置 | 说明 |
|----|------|------|
| 许可证 | `LICENSE` | Apache-2.0 全文，对齐 `package.xml` 已声明的 license |
| 从零依赖指南 | `docs/依赖编译指南.md` | 三块依赖域（训练/云/部署）→ 各平台编译 → ONNX 导出 → DDS 一致性 → 坑速查；细坑链接既有文档 |
| 项目待办清单 | `TODO.md` | P1 震颤/resume、P2 slamware、P3 开源清扫、P4 远期 |
| SPDX 头 | 62 第一方源文件 | .py/.cpp/.hpp/.sh/CMakeLists；上游 `cloud_patch/*.py`(BSD-3) 保持原样 |
| maintainer 邮箱 | `package.xml` | `dev@example.com` → `2661762781@qq.com` |
| 文档收敛 | README/CLAUDE.md/src-README | 新指南置顶 ⭐；src/README §9 与 CLAUDE.md 状态行收敛为单一来源 |
| 许可约定沉淀 | CLAUDE.md §开发注意 | 新增第一方源文件带 SPDX 头；上游衍生保留原许可 |
| resume 核实 | agent_cfg | 默认 False（上游默认，无显式设置），无需改代码，三处过期记录已清 |
| 交付文档同步 | datasheet+README | datasheet v09-11 新增 §5.1 /arm_move Action 协议 + §6 量化更新；README 补 Action 调用协议 |

### 🧭 决策（本会话确定）
| 决策 | 结论 | 是否沉淀 CLAUDE.md |
|------|------|--------------------|
| 开源许可证 | **Apache-2.0**（与参考项目一致；专利授权明确、Isaac 生态兼容） | 是（许可约定行） |
| docker 容器 | **不加**（YAGNI：依赖走 conda + 云平台镜像，无重复建环境需求；GPU 镜像+商业许可体积/复杂度不划算） | 否（已记 TODO P4 否决） |
| SPDX 范围 | **仅第一方源文件**；上游衍生文件（cloud_patch/IsaacLab BSD-3）**不得改标** | 是（同上） |

### 💡 关键发现
- **批量加 SPDX 头前先排查上游衍生文件**：`scripts/cloud_patch/*.py` 是 IsaacLab **BSD-3-Clause** 文件（自带头），改标 Apache 构成许可误标——按「已有 SPDX 即跳过 + 排除上游目录」过滤。(#tag: 文档 #tag: 架构)
- **上游许可无冲突**：`unitree_rl_lab` = Apache-2.0（同源，`train.py` 移植合规）；IsaacLab = BSD-3（依赖调用）。衍生文件 docstring 注明"移植自"。(#tag: 架构 #tag: 文档)
- **SPDX 头在 shebang 后、docstring 前**：注释非语句不破坏 `__doc__`（`ast.get_docstring` 实测通过）。(#tag: 构建)
- **文档职责分层**：README 对外门面、`docs/依赖编译指南.md` 从零构建入口、CLAUDE.md 开发期背景——职责分离避免重复维护。(#tag: 文档)

### 🚀 下会话指令
1. ~~git commit~~ ✅ 已提交 5 个（开源门面 `2683132` / P3 `bc02175` / 状态行 `5f40d7f` / resume 清理 `5bf3c10` / 交付文档同步 `e7bca63`）；**均未 push**（要推再确认）
2. **震颤验证**（09-02 遗留）：NX 高抬目标保持 >5min 确认「少量偶发、不渐强」；仍震则策略侧到位冻结 → TODO.md P1
3. **slamware 域冲突观察项**：launch 未崩但裸测 domain 0 崩过（gdb 实锤 libddsc）；常开场景偶发段错误先查 Slamware → TODO.md P2
4. ~~agent_cfg resume 改回 False~~ ✅ 已核实默认 False（上游默认、无显式设置、git 无 True 固化），无需改代码；三处过期文档（CLAUDE.md 头部/src-README/TODO）已同步

> 承接 <一键部署脚本 deploy_to_nx.sh + 编译 bug 修复>：本轮=开源门面补齐 + P3 清扫 + resume 复位核实｜🔴 待办=震颤验证 + slamware 观察（均在 TODO.md）

---

## 🏷️ 2026-09-11 · 一键部署脚本 deploy_to_nx.sh + 7926677 编译 bug 修复

**结论**：新增 `scripts/deploy_to_nx.sh`（仿 G1D_Arm_RL_ws / tesseract 参考脚本 + 既有手工部署链路）——
**本地 sim 编译 → rsync 部署包+onnx → NX 嵌套 ws real 编译**，端到端验证通过（NX 产物 aarch64、四文件 MD5 全一致）。
脚本 Step1 暴露 7926677 引入的真实编译 bug（`node_` 未声明）→ 已修，NX 新编译已并入。

| 维度 | 状态 |
|------|------|
| 主线 | ✅ 部署脚本落地 + NX 端到端验证；🔴 **待**（跨会话保留）：震颤验证、slamware 域冲突观察 |
| Commit | 🔴 未提交（脚本 + bug 修复 + CLAUDE.md 同步待 commit） |

### ✅ 完成（Δ 自「action 真实到位判定修复」）
| 项 | 位置 | 说明 |
|----|------|------|
| 一键部署脚本 | `scripts/deploy_to_nx.sh` | 四步：本地 sim 编译 / NX 连通 / rsync（包整传 + onnx+json）/ NX real 编译；结尾回显启动命令（含环境前提） |
| NX 端到端验证 | NX 嵌套 ws | rsync 幂等（mtime 保留=内容无漂移）+ `install/g1_arm_controller_rl/lib/` aarch64 可执行文件 + MD5 四文件全一致 |
| CLAUDE.md 同步 | 当前状态段 | 部署方式=手动 scp → 一键脚本；ADR 0005 段改「已实现」、下一步收敛为 resume 复位 |

### 🔴 坑（勿重踩）
| 现象 | 根因 | 解决 | #tag |
|------|------|------|------|
| 本地 `colcon build --packages-select g1_arm_controller_rl` 报 unknown package | `src/setup.py`（g1d_rl pip 包）让 colcon 把 `src/` 判为 python 包根 → 递归**跳过同级兄弟包** | `--base-paths src/g1_arm_controller_rl --packages-select g1_arm_controller_rl`（显式 base 只发现本包） | #tag: 构建 |
| 7926677 后任何模式编译报 `node_: not declared` | `RCLCPP_INFO_THROTTLE(... *node_->get_clock() ...)` 照搬老代码，本类无 `node_` 成员（`RobotInterfaceNode : rclcpp::Node`） | 改 `*(this->get_clock())` | #tag: 构建 #tag: 编译 |

### 💡 关键发现
- 部署接收方 = NX isolated 布局嵌套 ws（`install/g1_arm_controller_rl/lib/`）；rsync 同内容保留 mtime 是幂等成功的标志。(#tag: 部署)
- 本机无 unitree_sdk2 → **本机只编 sim**（默认 OFF，已验证 C++ 链路），**真机能力只在 NX real 编译验证**（CMakeLists 注释即此语义）。(#tag: 构建)

### 🚀 下会话指令
1. **git commit**（当前未提交）：脚本 + 7926677 bug 修复 + CLAUDE.md 同步，分离或合并由用户定
2. **震颤验证**（09-02 遗留）：NX 上高抬目标保持 >5min 确认「少量偶发、不渐强」；仍震则策略侧到位冻结
3. **slamware 域冲突观察项**（09-11 遗留）：launch 未崩但裸测 domain 0 崩过（gdb 实锤 libddsc 解析异构 SPDP）；常开场景偶发段错误先查 Slamware
4. **agent_cfg resume 改回 False**（部署前）

> 承接 <09-11 action 真实到位判定修复>：一键部署脚本落地 + 编译 bug 修复｜🔴 待 NX = 震颤验证 + slamware 观察

---


