# G1D 单臂资产（g1d/）

复用的参考项目资产（来源 `~/G1D_Arm_RL_ws/src/envs/assets/`），本项目 assets 目录。

## 素材清单

| 文件 | 类型 | 入库 | 用途 |
|------|------|------|------|
| `g1_left_arm.xml` | 文本 | ✅ | **单臂语义基准**：7 关节、PD、visual/collision 类、weld 锚定 |
| `meshes/*.STL`（11 个） | 二进制 mesh | ❌ (gitignored) | 视觉 + 碰撞几何，与 xml 一一对应 |

> `meshes/` 已被 `.gitignore` 忽略；git clone 后需从参考项目重新复制：
> ```bash
> mkdir -p src/g1d_rl/assets/robots/g1d/meshes
> cp ~/G1D_Arm_RL_ws/src/envs/assets/meshes/*.STL src/g1d_rl/assets/robots/g1d/meshes/
> ```

## 转换：XML/mesh → USD（Isaac Lab 环境内执行）

`unitree_g1d.py` 的 `G1D_ARM_USD_PATH` 指向待转换 `g1_left_arm.usd`。转换需在 Isaac Lab 环境的
USD/Kit 管线中运行（本机装 Isaac 前不可行），脚本骨架见 `convert_arm_to_usd.py`。

**三条可用路线**（按忠实度排序）：
1. **参考 mesh → 单臂 USD（推荐，ADR 0002）**：读 `g1_left_arm.xml` 的关节树 + 11 STL 装配单臂 USD；
   物理/PD 与已调 reward 完全一致。
2. **整机 URDF importer**：参考 `~/G1D_Arm_RL_ws/src/g1_arm_controller/urdf/g1_d.urdf` 用 Isaac 的
   URDF→USD 现转，但带整机冗余，需裁/只激活左臂链，且核对关节名。
3. **官方 unitree USD**（HuggingFace `unitree_model`）：现成但需核对 PD/关节名与参考对齐。

转出后核对：关节名顺序 = `G1D_JOINT_ORDER`（unitree_g1d.py）、限位/PD 与 xml 一致、`fix_base`。

## 目录
- `g1_left_arm.xml`      参考单臂定义（文本，入库）
- `meshes/*.STL`         11 个左臂 mesh（二进制，gitignore）
- `convert_arm_to_usd.py` 转换脚本骨架（零资源未验证，需 Isaac 环境）