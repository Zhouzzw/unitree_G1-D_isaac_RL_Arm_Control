# 归档快照 — 2026-08-22 G1DArm-Reach 编译验证全绿

> 自 PROGRESS.md 移出归档（2026-08-22），tags: 资产, 注册, 环境

## 🏷️ 2026-08-22 · G1DArm-Reach 编译验证全绿（2 卡点解决）

**结论**：run7 实测 M1/M2/M3 **全 PASS**——`is_fixed_base=True`、关节限位回正 `[-3.089,2.67]rad`、torso 5 步位移 `0.0m`、step/obs/action 全对。**编译验证彻底通过，可进训练**。两个卡点根因均为 convert 资产层 bug，非 framework 问题。

| 维度 | 状态 |
|------|------|
| 主线 | M1✅ M2✅ M3✅（is_fixed_base + 限位实测通过）→ 编译验证完成 |
| 遗留 | ⚠️ 未 commit（convert/unitree_g1d/mdp×4 + 新增 scripts/assets）；collision 用 convexHull 回退（精度略降，Reaching 够用） |
| Commit | ⚠️ 未 commit（建议随训练一并或本阶段单独） |

### ✅ 完成（Δ 自突破快照）
| 项 | 位置 | 说明 |
|----|------|------|
| is_fixed_base 实测 | verify = True | ArticulationRootAPI 移 /Root 生效（之前 False） |
| 限位属性名修复 | `_apply_joint_limits` | `physics:lowLimit/highLimit`(错)→`physics:lowerLimit/upperLimit`(schema 内建,PhysX 才读) |
| 限位单位修复 | 同上 | usdPhysics 限位单位=**度**，XML range=弧度 → `math.degrees()` 换算（否则缩小 57×） |
| 编译验证加稳 | verify_compile + `PYTHONUNBUFFERED=1` | Isaac 下 print 丢 stdout 缓冲（勿用 `print(flush=True`) |

### 🧭 决策（本会话确定，**已建议沉淀 CLAUDE.md**）
| 决策 | 结论 |
|------|------|
| 限位正确写法 | 直接写 schema 内建 `physics:lowerLimit/upperLimit`，**无需 LimitAPI**（8-22 突破快照“需 LimitAPI”是误判） |
| 限位单位 | usdPhysics joint 角度单位=**度**；XML/Isaac 内部=弧度，写入必须 `math.degrees()` |
| isaaclab.sh 用法 | 必须先 `conda activate env_isaaclab`（依赖 `CONDA_PREFIX` 找 python），再 `-p` |
| Isaac 打印 | 用 `PYTHONUNBUFFERED=1` 防 print 缓冲丢；`print(flush=True,`（kwarg 在前）是 SyntaxError |

### 🔴 坑（勿重踩）
| 现象 | 根因 | 解决 | #tag |
|------|------|------|------|
| 限位缩小 57× | usdPhysics 限位单位=度，XML=弧度 | `math.degrees()` 换算 | #tag: 资产 |
| 限位无界(±3.4e38) | `physics:lowLimit` 非 schema 属性 | 改 `physics:lowerLimit/upperLimit` | #tag: 资产 |
| is_fixed_base=False | ArticulationRootAPI 施加在根 link 本体 | 移到父 prim(/Root) | #tag: 资产 |
| print 丢失 | stdout block-buffer 重定向文件 | `PYTHONUNBUFFERED=1` | #tag: 环境 |
| isaaclab.sh 找不到 python | 未激活 conda（CONDA_PREFIX 空） | `conda activate env_isaaclab` 再 `-p` | #tag: 环境 |

### 💡 关键发现
- 限位运行时值 = `root_physx_view.get_dof_limits()` 从 USD 读；实测能区分属性名/单位对错（run6 名对单位错→±0.05，run7 双修→±3.09）。
- `HasAPI("ArticulationRootAPI")` 传**简名字符串**返回 False 是误判，应传 `UsdPhysics.ArticulationRootAPI` 或用 appliedSchemas(`['PhysicsArticulationRootAPI']`) 看全名。
- Independent pxr（`usd_env.sh`）+ Kit 跑 verify 双层验证：属性/结构用独立 pxr 秒级，运行时正确性用 Kit。

### 🚀 下会话指令
1. ~~训练~~ → 已由下一快照完成（训练入口打通）。
2. 运行前确认 `train.sh`/`eval` 脚本存在并读 `ISaacEnvCfg` 超参；`unitree_g1d.py` 的 `G1D_ARM_USD_PATH` 指向 `assets/robots/g1d/g1d_left_arm.usd`（已生成）。
3. ~~建议沉淀 CLAUDE.md~~ ✅ 已沉淀（转换要点 7 条规则）。
4. **别碰**：`pkill -f`（杀自己）；`print(flush=True,`（SyntaxError）；未激活 conda 跑 isaaclab.sh；刚生成的 USD 勿手动删（会重生成）。

> 承接 <08-22 编译验证突破>：遗留 ✓ is_fixed_base（run7 True）✓ 限位（run7 正确 rad）→ **编译验证全绿，主线从验证→训练**。
