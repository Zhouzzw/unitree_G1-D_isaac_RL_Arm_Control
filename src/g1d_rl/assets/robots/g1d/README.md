# G1D 单臂资产（g1d/）

复用的参考项目资产（来源 `~/G1D_Arm_RL_ws/src/envs/assets/`），本项目 assets 目录。

## 素材清单

| 文件 | 类型 | 入库 | 用途 |
|------|------|------|------|
| `g1_left_arm.xml` | 文本 | ✅ | **单臂语义基准**：7 关节、PD、visual/collision 类、weld 锚定 |
| `g1_d.urdf` | 文本 | ✅ | **v2 权威参考源**（整机：AGV+立柱+双臂+dex 手），2026-08-22 已交叉验证与 xml 同源 |
| `meshes/*.STL`（11 个） | 二进制 mesh | ❌ (gitignored) | 视觉 + 碰撞几何，与 xml 一一对应 |

> `meshes/` 已被 `.gitignore` 忽略；git clone 后需从参考项目重新复制：
> ```bash
> mkdir -p src/g1d_rl/assets/robots/g1d/meshes
> cp ~/G1D_Arm_RL_ws/src/envs/assets/meshes/*.STL src/g1d_rl/assets/robots/g1d/meshes/
> ```

## 转换：XML/mesh → USD

`unitree_g1d.py` 的 `G1D_ARM_USD_PATH` 指向产物 `g1d_left_arm.usd`（✅ 已生成并入库于
`assets/robots/g1d/`，编译验证+训练冒烟均通过）。重生成：
`source scripts/usd_env.sh && python src/g1d_rl/assets/robots/g1d/convert_arm_to_usd.py -o ...`
（pxr 免 Kit 秒级）；生成后用 `scripts/verify_compile.py` 三步断言复核运行时正确性。

**三条可用路线**（按忠实度排序）：
1. **参考 mesh → 单臂 USD（推荐，ADR 0002）**：读 `g1_left_arm.xml` 的关节树 + 11 STL 装配单臂 USD；
   物理/PD 与已调 reward 完全一致。
2. **整机 URDF importer（v2 权威源，已验证同源）**：`g1_d.urdf`（本目录，源自
   `~/G1_D_Arm_tesseract_ws/src/g1_arm_controller/urdf/`，2026-08-22 拷贝）。**已交叉验证与 `g1_left_arm.xml`
   同一数据源**：7 关节限位逐位一致、effort 一致（肩肘腕roll=25 / 腕pitch·yaw=5）、质量 6/7 link 逐位一致
   （wrist_yaw 差异 = URDF 把 dex 手拆独立 body；torso 为固定基座不影响动力学）、惯性为真实非对称张量。
   覆盖面：AGV 底盘 + 升降立柱 + 双臂 + dex 灵巧手（三引擎通用：tesseract make_convex + mujoco 标签）。
   **v2 迁移清单**（走 Isaac Lab `UrdfFileCfg` 直转时）：
     ① mesh 路径 `package://g1_arm_controller/meshes/` → 实际在 tesseract ws 根 `meshes/`（dex 手在其 `dex1_1/` 子目录），需改写；
     ② 自碰撞矩阵显式配置——PhysX 不过滤任何 pair（含 importer 产物）；
     ③ `armature=0.01` 显式写入 actuator cfg——标准 URDF 无此字段，而腕 roll/yaw 惯量 ~5e-5 缺它必 NaN；
     ④ joint damping=1.0/friction=0.5 是手工统一值，PD 以 `unitree_g1d.py` 真机对齐值为准，勿信 URDF dynamics。
   适用场景：dex 手抓取、双臂协同、整机任务、convex decomposition 提升碰撞精度。
3. **官方 unitree USD**（HuggingFace `unitree_model`）：现成但需核对 PD/关节名与参考对齐。

转出后核对：关节名顺序 = `G1D_JOINT_ORDER`（unitree_g1d.py）、限位/PD 与 xml 一致、`fix_base`。

## 目录
- `g1_left_arm.xml`      参考单臂定义（文本，入库）
- `g1_d.urdf`            整机权威参考源（文本，入库；v2 迁移清单见上）
- `meshes/*.STL`         11 个左臂 mesh（二进制，gitignore）
- `convert_arm_to_usd.py` 单臂转换器（✅ 已验证：编译全绿+冒烟过；v2 时由 URDF 路线接替退役）