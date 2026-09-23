# 2026-08-21 · G1DArm-Reach 编译验证（Isaac 0.54 接口修正）

> 从 PROGRESS.md 归档（2026-08-22）。tags: 环境, 资产, 注册

**结论**：GPU 释放后用 `isaaclab.sh -p` 拉 Kit 跑 `verify_compile.py`（M1 注册→M2 转 USD→M3 env 实例化+step），6 轮迭代修掉 **6 个旧接口错误**；**M1✅ M2✅（单臂 USD 顺带生成完成）、M3❌ 最后一关**，过了即进训练。

| 维度 | 状态 |
|------|------|
| 主线 | M1/M2 已 PASS；M3 env 实例化仍挂在关节命名对齐、Action/Command term 实例化、obs/reward 运行时 |
| 遗留 | 验证未全绿；⚠️ 存在「未定位并行改动源」（actions/commands 已是修复态但非本会话所改）；生成 USD 缺 defaultPrim 需重生成 |
| Commit | ⚠️ 未 commit（6 文件改动 + USD 产物，待 M3 全绿随实现一并提交） |

### ✅ 完成（Δ 自环境配置）

| 项 | 位置 | 说明 |
|----|------|------|
| M1 注册 | verify_compile.py | `gym.registry` 列到 G1DArm-Reach ✅ |
| M2 转 USD | 仓库根 `assets/robots/g1d/g1d_left_arm.usd` | convert 修复后首次跑通，mesh→USD 提前完成 ✅ |
| 接口修正 ×5 | actions/commands/events/unitree_g1d/convert | 详见「坑」表 |

### 🧭 决策（本会话确定，建议沉淀）

| 决策 | 结论 |
|------|------|
| IsaacLab 0.54 接口事实 | ActionTerm/CommandTerm 从 `isaaclab.managers`；gym1.2 用 `gym.registry`；ArticulationCfg **无 `MetaInfo`** / UsdFileCfg **无 `physics_material`·`fix_base`**；event reset 用 `func(env,env_ids,**params)` → 建议入 docs 接口笔记，避免下会话重踩 |

### 🔴 坑（勿重踩）

| 现象 | 根因 | 解决 | #tag |
|------|------|------|------|
| `import ActionTerm from isaaclab.envs` 失败 | 0.54 该处不再导出 term 基类 | 改 `isaaclab.managers` | #tag: 环境 |
| `gym.specs` 报错 | gymnasium 1.2.1 改 registry API | 用 `gym.registry.values()` | #tag: 环境 |
| `UsdFileCfg` 缺 physics_material | 0.54 已移除（仅 GroundPlane 带）；`fix_base` 无字段 | spawn 删参数；fix_base 靠 USD 内 FixedJoint 锚世界 | #tag: 资产 |
| `FileNotFoundError meshes/torso_link` | mesh 名≠文件名（torso↔`torso_link_rev_1_0.STL`） | convert 建 `<asset><mesh>` name→file 映射 | #tag: 资产 |
| event term 参数不匹配 | reset 事件以 `func(env,env_ids,**params)` 调用 | 事件函数补 `env_ids` 参数 | #tag: 注册 |
| USD 缺 defaultPrim | Articulation 定位根需要 defaultPrim | convert `stage.SetDefaultPrim("/Root")` | #tag: 资产 |

### 💡 关键发现

- `isaaclab.sh -p` 冷启动 ~3min/轮；孤儿后台任务（exit 144/无 completion 记录）是 harness 残留非命令失败 → pgrep 分步清、前台重跑，勿用长链。
- 单臂 USD 生成路径=仓库根 `assets/robots/g1d/`，恰与 `G1D_ARM_USD_PATH` 相对 cwd 匹配，加载 `defaultPrim` 修复后即可。

### 🚀 下会话指令

1. **干完 M3**：删缺 defaultPrim 的旧 USD → 第 7 轮重跑让 M2 重生成 → 逐个解 M3 剩余（关节名 `*_joint` 与 link 名对齐、Command/Action term 实例化、obs/reward 运行时）。
2. 建议补 `docs/isaac_lab_0.54_notes.md`：把 6 条接口事实沉淀，CLAUDE.md 只留指针。
3. **别碰**：#tag:资源 下载坑；孤儿后台 pkill 长链；M3 未绿前 commit。
4. 尽头：M3 全绿 → 编译验证完成 → 训练 `train.sh --task G1DArm-Reach` → eval 验收（首次成功率≥90%）。

> 承接 <Isaac Lab 环境配置完成>：遗留项——GPU 编译验证已推进（M1/M2 过，M3 未完）；✔ 顺带完成 mesh→USD。
