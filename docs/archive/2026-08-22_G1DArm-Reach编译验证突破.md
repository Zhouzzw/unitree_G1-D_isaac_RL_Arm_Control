# 归档快照：2026-08-22 · G1DArm-Reach 编译验证突破（M3 功能跑通，剩 2 正确性问题）

> 自 PROGRESS.md 归档于 2026-08-22。tags: 资产, 注册, 环境

**结论**：M2 重写后**彻底通过**（USD 结构完整：8 关节/独立 prim/resetXformStack/四元数恢复），M3 env 实例化+reset+**step 已实测成功**（run2 验证）；但暴露 **is_fixed_base=False**（已定位根因并修，待 run4 验证）与**关节限位无界**（±3.4e38，阻断 obs 归一化，**解法未找到**）。编译验证已实质达成，仅剩这 2 点收尾才算可训。

| 维度 | 状态 |
|------|------|
| 主线 | M1✅ M2✅；M3 功能✅（step 通），正确性❌（is_fixed_base、限位） |
| 遗留 | 限位未解决；is_fixed_base 修复改动未验证（run4 被中断）；run3 非确定性死亡(疑 OOM) |
| Commit | ⚠️ 未 commit（convert 大重构 + actions/rewards/verify 修复 + scripts/usd_env 新增） |

### ✅ 完成（Δ 自上次）
| 项 | 位置 | 说明 |
|----|------|------|
| pxr 独立导入 | 新增 `scripts/usd_env.sh`+`inspect_usd.py` | **免 Kit 冷启动**秒级生成/检查 USD，12+ 轮迭代关键 |
| convert 大重构 | convert_arm_to_usd.py | 关节类型名 `Physics*` 前缀、关节独立 prim、link 四元数恢复、resetXformStack、ArticulationRootAPI 上移父 prim、限位/驱动改原生属性 |
| mdp 修复 | actions.py / rewards.py | `limits[...,0/1]` 形状、`joint_out_of_bound` `.any()` 归约 |
| verify 修复 | verify_compile.py | step 用 `env.unwrapped`（gym wrapper 无 num_envs）、obs dict 打印 |
| events.py | 并行会话已修 | slice→arange（interface bug） |

### 🧭 决策（本会话确定，**建议沉淀 CLAUDE.md**）
| 决策 | 结论 |
|------|------|
| USD 关节类型名 | 带 `Physics` 前缀（`PhysicsRevoluteJoint`/`PhysicsFixedJoint`），非 `RevoluteJoint`；PhysX 按 prim 类型名识别 |
| ArticulationRootAPI 位置 | 施加在根 link（torso）**父** prim 上，非根 link 本体；否则 PhysX 按 maximal-coordinate 树判 fixed_base=False（isaaclab schemas.py） |
| 关节结构 | joint 必须独立 prim（兄弟于子 link，dof 名=prim 名=`*_joint`），不可贴在 RigidBody 上 |
| resetXformStack | 每个 RigidBody link 都须 `AddResetXformStackOp()`，缺否则 PhysX 报 nesting 警告+dof=0 |
| 关节四元数 | 必须恢复（参考 XML 8 link 非单位 quat），用独立 translate+orient xformOp（含 Gf.Quatf float 精度坑） |

### 🔴 坑（勿重踩）
| 现象 | 根因 | 解决 | #tag |
|------|------|------|------|
| `SetTypeName` 不改类型 | `Xform.Define` 后 `GetTypeName()`="Xform" 非空，`if not` 恒False | 对新建 joint prim **无条件 SetTypeName** | #tag: 资产 |
| system 报 attribute Apply 缺失 | USD24 部分 joint schema 无 `Apply` | SetTypeName+`cls(prim)` 兜底 | #tag: 资产 |
| `CreateBody0Rel().Set()` 报错 | `Usd.Relationship` 无 `.Set`（setter 是 `AddTarget`/`SetTargets`） | 改 `AddTarget(path)` | #tag: 资产 |
| `physics:axis` 期望 token | RevoluteJoint axis 是轴名（"X"~"-Z"）非 GfVec3f | `_axis_to_token()` 映射 | #tag: 资产 |
| `XformOp.Precision.Double` 不存在 | orient op 默认 float 精度 | 去掉 precision arg + `Gf.Quatf` | #tag: 资产 |
| 关节限位读不出(±3.4e38) | raw `physics:lowLimit` PhysX 不读，需 JointLimitAPI；此版 `JointLimit.Apply` 无、`JointLimit()` 无法实例化 | **未解**，待研究 | #tag: 资产 |
| is_fixed_base=False | ArticulationRootAPI 在根 link 本体 | 移到父 prim（已修待验证） | #tag: 资产 |
| `pkill -f` 杀自己 | 模式匹配到当前 bash cmdline | 用 `pgrep -af` 后精确 kill，勿 `pkill -f 脚本名` | #tag: 基础设施 |

### 💡 关键发现
- **pxr 可独立导入**：`source scripts/usd_env.sh` 即让裸 python `import pxr`（PXR_PLUGINPATH_NAME 指 usd 插件目录 + LD 加 conda lib）；免 Kit 秒级迭代 USD。
- run2 证明同 USD 能 step：M3 编译基本达成；run3 死因疑 OOM（系统 firefox 等占内存），非代码必崩。
- `verify_compile.py` 用 `env.unwrapped` 避开 gym wrapper（OrderEnforcing 无 num_envs）。

### 🚀 下会话指令
1. **跑 run4 确认 M3 全绿**（M2 已删待 Kit 重建 + M3；is_fixed_base 修复在本次改动里）→ 打印 `is_fixed_base`、`位移` 应为 ~0。
2. **攻关节限位**：研究 JointLimitAPI 正确施加方式（可能靠 `PhysxSchema` 或 `edit_articulation_root_properties`），或改用 `ArticulationCfg` 侧限位；限位决定 `joint_pos_norm`/`joint_out_of_bound` 是否可用。
3. 全绿后：`train.sh --task G1DArm-Reach` → eval 验收（首次成功率≥90%）。
4. 建议沉淀 CLAUDE.md：上文 5 条决策 + pxr 独立导入法 + `scripts/usd_env.sh` 用法。
5. **别碰**：`pkill -f`；外部官方脚本；GPU 满时启动 Isaac。

> 承接 <08-21 G1DArm-Reach 编译验证>：遗留 ✓ M3 env 实例化已实质跑通（step 成功）；🟢 剩 is_fixed_base + 限位正确性。
