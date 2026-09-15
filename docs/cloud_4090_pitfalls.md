# 云端 4090 部署踩坑实录（算力自由平台 · 2026-08-27）

> **来源**：首次在算力自由平台 RTX 4090 实例跑 G1D 训练的完整过程。
> **结论**：云端 `IsaacSim5.1 + IsaacLab 2.3.2.post1`（pip 版）与本地 `IsaacLab git main` 存在
> **3 处 rsl_rl 配置 API 差异**，需打补丁后才能跑通。非「零改动」。
> **配套**：部署步骤见 `docs/cloud_4090_deploy.md`；本文只记坑。

---

## 坑 1：云端 `handle_deprecated_rsl_rl_cfg` 不存在

**现象**：`train.py` 启动即崩：
```
ImportError: cannot import name 'handle_deprecated_rsl_rl_cfg' from 'isaaclab_rl.rsl_rl'
```

**根因**：该函数是 **IsaacLab git main（本地 2.3.2+dev）新增**的 deprecated cfg 迁移 API。
云端 pip 版 `isaaclab_rl`（2.3.2.post1）的 `utils.py` 没有它（其 `__init__.py` 也不导出）。

**解法**：本项目 agent_cfg 已是新格式（actor+critic+obs_groups），迁移函数非必需。
`train.py` 用 try/except 导入，云端缺该 API 时跳过：
```python
try:
    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
except ImportError:
    handle_deprecated_rsl_rl_cfg = None
# 调用处：
if handle_deprecated_rsl_rl_cfg is not None:
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
```

**现状**：`src/g1d_rl/train/train.py` 保留该保护（两种环境均可导入）。
注意它与坑 3 的文件覆盖方案**互补而非二选一**——覆盖 `utils.py` 是为了拿到
`RslRlMLPModelCfg` 等新类（见坑 2），该函数本身仍需调用以清理 deprecated 字段。

---

## 坑 2：云端 `RslRlMLPModelCfg` 等新格式类不存在

**现象**：`handle_deprecated_rsl_rl_cfg` 坑过后，新崩：
```
ImportError: cannot import name 'RslRlMLPModelCfg' from 'isaaclab_rl.rsl_rl'
```

**根因**：rsl_rl 5.x 新格式的模型配置类（`RslRlMLPModelCfg`/`RslRlOnPolicyRunnerCfg`/
`RslRlPpoAlgorithmCfg`）在云端 `rl_cfg.py`（**7395 字节**）里是旧版，没有这些类。
本地 git main 的 `rl_cfg.py`（**13412 字节**）有。

**解法**：用**本地 git main 的 `isaaclab_rl/rsl_rl/` 下 4 个文件**覆盖云端同名文件：
```
__init__.py  rl_cfg.py  rnd_cfg.py  symmetry_cfg.py
```
（云端 2.3.2.post1 与本地 git main 同是 IsaacSim 5.1，此 4 文件相互依赖，须一起覆盖。）
✅ 已覆盖，`rl_cfg.py` 变 13412 字节。

---

## 坑 3（最深）：`MLPModel got unexpected keyword 'stochastic'`

**现象**：前两个坑过后，环境全部建好（scene/观测/奖励/命令全激活），训练构造时崩：
```
TypeError: MLPModel.__init__() got an unexpected keyword argument 'stochastic'
```

**根因**（层层排查，最有价值的一条）：
- 本地和云端 `rsl_rl` **都是 5.0.1，MD5 完全一致**（`ppo.py`/`mlp_model.py`/`__init__.py` 三个文件哈希相同）——**不是 rsl_rl 版本差异**。
- 本地能跑、云端不能，唯一差异是：**本地 train.py 调用了 `handle_deprecated_rsl_rl_cfg`，它在内部 `_update_distribution_cfg()` 里 `del model_cfg.stochastic`（删除 deprecated 字段）**。
- 云端降级跳过了该函数 → `stochastic` 残留在 `cfg["actor"]` → `**cfg["actor"]` 传给 `MLPModel.__init__`（其签名只有 `distribution_cfg`，无 `stochastic`）→ 报错。

**关键认识**：
1. `rsl_rl` 5.x 的 `MLPModel.__init__` 只认 `distribution_cfg`，**不认 deprecated 的 `stochastic`/`init_noise_std` 等旧字段**。
2. 本项目 agent_cfg 里 actor **用的是 `distribution_cfg`（新格式）**，但 `RslRlMLPModelCfg` 类里 `stochastic` 字段默认 `MISSING`——**MISSING 字段在 `to_dict()` 时会被排除**，所以本地 cfg 里本来没有 stochastic。
3. 但 `handle_deprecated_rsl_rl_cfg` 的 `_update_distribution_cfg` 会**删除** `stochastic` 字段（即使它是 MISSING），确保后续构造不残留。

**解法**：不能只跳过迁移函数——它负责清理 deprecated 字段。正确做法是**把本地 `utils.py`（含完整 `handle_deprecated_rsl_rl_cfg`）也覆盖到云端**（`scripts/cloud_patch/` + `apply_cloud_patch.sh`），覆盖后该函数可用，`train.py` 的 try/except 保护仍保留（云端未打补丁时也能导入）。

**现状**：`utils.py` 等文件已覆盖，冒烟 500 iter 零 NaN。

---

## 坑 4：云端无 `isaaclab.sh`，需直接 python 启动

**现象**：本地 `train.sh` 用 `./external/IsaacLab/isaaclab.sh -p train.py`，云端没有这个脚本。

**根因**：云端是 **pip 版 IsaacLab**（`/opt/conda/envs/isaaclab/lib/python3.11/site-packages/isaaclab`），
不是 clone 仓库，没有 `isaaclab.sh`。但 pip 版 IsaacSim 的 Kit 会**自动初始化**（import isaacsim 即可），
不需要 `isaaclab.sh` 那层环境变量注入。

**解法**：云端直接用 conda python 跑：
```bash
python src/g1d_rl/train/train.py --headless --task G1DArm-Reach --num_envs 2048 --max_iterations 50000
```
`train.py` 自带 `--headless`（AppLauncher 处理），本地 `isaaclab.sh -p` 只是便捷包装。

---

## 坑 5：EULA 需手动接受

**现象**：`import isaacsim` 卡住，打印 Omniverse EULA 协议等待输入。

**解法**：
```bash
echo Yes | python -c "import isaacsim"
```

---

## 坑 6：云端默认 rsl_rl 是 3.0.1，需升到 5.0.1

**现象**：云端 `pip show rsl-rl-lib` = **3.0.1**（镜像预装），与本地 5.0.1 不符。

**解法**：
```bash
pip uninstall -y rsl-rl-lib
pip install "rsl-rl-lib==5.0.1"
```
（本项目 `BestModelOnPolicyRunner` 按 rsl_rl 5.x 编写，3.x 没有相应 API。）

---

## 坑 7：云端 pip 安装目录结构差异

- 云端 IsaacLab 在 `/opt/conda/envs/isaaclab/lib/python3.11/site-packages/isaaclab/source/isaaclab_rl/isaaclab_rl/rsl_rl/`
- 覆盖补丁时注意**这个路径**（不是本地的 `external/IsaacLab/source/...`）
- 覆盖前**务必备份**：`cp xxx.py xxx.py.bak`

---

## 快速上云清单（明天直接用，不用重踩）

```bash
# 1. 租卡选镜像：IsaacSim5.1+IsaacLab-2.3.2 pip安装版（208）
# 2. 传包 + 解压
scp -P 30801 ~/G1D_Arm_isaac_RL_ws/g1d_rl_upload.tar.gz root@<IP>:/root/
cd /root && tar xzf g1d_rl_upload.tar.gz

# 3. EULA + rsl_rl 升级
echo Yes | python -c "import isaacsim"
pip uninstall -y rsl-rl-lib && pip install "rsl-rl-lib==5.0.1"

# 4. 打 isaaclab_rl 补丁（本地文件覆盖云端；scripts/apply_cloud_patch.sh 已封装此步）
#    train.py 的 try/except 保护保留（缺 API 时可导入），但坑 2/3 的文件覆盖仍必需
#    （RslRlMLPModelCfg 等新类只有覆盖后才有）
RLDIR=/opt/conda/envs/isaaclab/lib/python3.11/site-packages/isaaclab/source/isaaclab_rl/isaaclab_rl/rsl_rl
# 从本地补丁包解压覆盖（含 __init__/rl_cfg/rnd_cfg/symmetry_cfg/utils）
tar xzf patch_rsl_cfg2.tar.gz -C $RLDIR/

# 5. 装包 + 冒烟 + 全量
pip install -e src --quiet
python src/g1d_rl/train/train.py --headless --task G1DArm-Reach --num_envs 128 --max_iterations 500
nohup python src/g1d_rl/train/train.py --headless --task G1DArm-Reach --num_envs 2048 --max_iterations 50000 > train_50k.log 2>&1 &
```

---

## 实施状态（2026-08-29 起逐项落地）

- [x] `patch_rsl_cfg2.tar.gz`（4 文件补丁）→ 已固化 `scripts/cloud_patch/` + `scripts/apply_cloud_patch.sh`，不再手打
- [x] 一键初始化 → `scripts/init_cloud.sh`（自动补丁 + 装包 + 冒烟）；`train_cloud.sh` 专注训练启动
- [x] 云端 2048 envs 全量训练 → 完整跑完（4096 envs × 49955 iter），eval 90.9% 达标
- [x] 云端 `model_best.pt` 续训路径 → 08-29 定时关机后 Resume 衔接成功
