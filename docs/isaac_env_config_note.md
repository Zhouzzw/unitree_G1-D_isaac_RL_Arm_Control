# Isaac Lab 环境全量配置记录（2026-08-21）

> **结论**：环境 100% 装配完毕，仅剩「等 GPU 空闲后做编译验证」这一件实事。
> 本文件记录从零到可用的完整过程、所有踩过的坑与解法，供后续会话直接复用。

## 一、最终装好的组件（全部 ✅）

| 组件 | 版本 | 说明 |
|------|------|------|
| conda 环境 | `env_isaaclab` | **Python 3.11**（Isaac Sim 5.X 强制要求，非 3.10）|
| Isaac Sim | **5.1.0.0** | pip wheel，含 extscache-kit(3GB)+kit-sdk(1.3GB)|
| CUDA torch | **2.7.0+cu128** | IsaacLab 脚本 `ensure_cuda_torch` 强制从 cu126 升级到 cu128|
| IsaacLab | **main, 0.54.4** + tasks/assets/mimic/contrib | `source/` 分模块 editable 安装|
| rsl_rl | **rsl-rl-lib 5.0.1** | PPO 学习框架|
| 本地包 `src/g1d_rl` | 0.1.0 | **补了缺失的 setup.py**（见坑 6）|
| 本地包 `unitree_rl_lab` | 0.2.1 | 参考仓库|
| NVIDIA EULA | 已接受 | `echo Yes \| python -c "import isaacsim"` 完成|

## 二、配置流程分阶段

### 阶段 0：前置检查（装机前）
- glibc 2.35（达标），conda 已装，磁盘 468G 充足
- 发现 `env_isaaclab` 尚不存在；pip 全局源是清华镜像 tuna
- **关键决策**：官方文档要求 Isaac Sim 5.X 用 **Python 3.11**（CLAUDE.md 里记的 3.10 是旧规则）

### 阶段 1：建环境 + 装 Isaac Sim 大件（最难点）
```
conda create -n env_isaaclab python=3.11
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
```

### 阶段 2：CUDA torch + clone IsaacLab
```
pip install torch==2.7.0 torchvision==0.22.0 --index-url .../whl/cu128
git clone https://github.com/isaac-sim/IsaacLab.git external/IsaacLab --branch main
```

### 阶段 3：isaaclab.sh 装 rsl_rl
```
cd external/IsaacLab
./isaaclab.sh --install rsl_rl     # 需 TERM=xterm 解决 terminal 报错
```

### 阶段 4：本地包 editable 安装
```
pip install -e src/                # g1d_rl（setup.py 放 src/）
pip install -e external/unitree_rl_lab/source/unitree_rl_lab/
```

### 阶段 5：EULA + import 验证（部分完成）
```
echo Yes | python -c "import isaacsim"    # 接受 EULA ✅
python -c "import g1d_rl"                 # ✅ 纯包 import 通
# ⏳ isaaclab.sh -p 拉起 Kit 的编译验证——等 GPU 空闲
```

## 三、踩过的坑 & 解法（按严重度）

### 坑 1 🔴 代理→nvidia 源反复 SSLEOF、直连也挂起（30+ min 兜圈）
- **现象**：extscache-kit(3GB) 下到 1093MB/3021MB 后速度跌到 0.7MB/s、断 3 次、`SSLEOFError` 反复撞墙；`--dry-run` 又卡在真下载上永远出不来 report。
- **根因**：clash 代理对 pypi.nvidia.com 的连接质量差（TLS 层被反复掐断），且 nvidia 的 simple/JSON API 对 curl 返回 S3 `NoSuchKey`（404），**拿不到裸 URL 就喂不了 aria2**。
- **解法**：**由用户更换 clash 节点(切换成美国节点成功)** → 新节点能一次拉过半（1803MB 才断一次）且 pip 断点续传接上，逐个拿下 GB 级大件。aria2 方案因拿不到 URL 放弃。
- **经验**：nvidia 源的下载瓶颈在代理节点质量，**让用户切节点是最直接解法**；aria2 多段并行无对象可用（URL 拿不到）。

### 坑 2 🔴 `isaaclab.sh` 报 `'ansi+tabs': unknown terminal type`
- **现象**：`./isaaclab.sh` 第一行就报 TERM 错误退出。
- **根因**：后台/非交互 shell 没设 `TERM`。
- **解法**：脚本前置 `export TERM=xterm`。

### 坑 3 🔴 后台脚本 `exit code 144`（无输出）
- **现象**：多次 Bash 命令返回 144 且无 stdout，TaskStop 后 pkill/验证都被吞。
- **根因**：后台 wrapper + TaskStop 的会话残留（144=128+16 SIGTERM 类），非命令本身失败。
- **解法**：分步拆开 pkill（勿用 `;` 长链），前台重跑验证避免继承坏状态。

### 坑 4 🟡 pip 装的是 cu126 而非 cu128 的 torch
- **现象**：阶段 2 手装 torch 显示 `+cu126`，与 IsaacSim 5.1 的 CUDA 运行时需求可能不匹配。
- **解法**：`isaaclab.sh` 的 `ensure_cuda_torch` 自动升级到 `2.7.0+cu128`（读 GPU 驱动判断）。**该信官方脚本的复检**。

### 坑 5 🟡 `isaaclab.sh -i rsl_rl` 收尾卡在 VSCode/EULA 交互
- **现象**：装完所有模块后 `update_vscode_settings` 触发 EULA/IDE 交互，阻塞退出。
- **解法**：rsl_rl 等核心已装完，直接 TaskStop 收尾（VSCode 设置为非必需）。

### 坑 6 🟡 `g1d_rl` import 失败 `ModuleNotFoundError`（骨架期遗留缺陷）
- **现象**：editable 装成功但 `import g1d_rl` → 找不到；finder 的 `MAPPING` 为空。
- **根因**：`src/g1d_rl/pyproject.toml` 只有 isort/pyright/flake8 工具配置，**无 `[project]`/打包定义**；且 setup.py 放错位置，`find_packages` 找不到名为 `g1d_rl` 的包。
- **解法**：**新增 `src/setup.py`**（用 `find_packages(include=["g1d_rl","g1d_rl.*"])`），从 `src/` 目录 `pip install -e src` 安装 → import 正常。**已落盘，是本次对代码库的唯一改动**。

### 坑 7 🟢 `import pxr` 不可用
- **现象**：深层 `isaaclab.envs` import 需要 `pxr`（USD），但裸 python import 没有。
- **根因**：`pxr`/omni/carb 由 Isaac Sim 的 Kit 运行时引导注入，非普通 pip 包。
- **解法**：必须用 `isaaclab.sh -p`（Kit 引导的 python）运行验证；裸 `python -c "import isaaclab"` 能过是因为顶层不碰 pxr。**留到 GPU 空闲的编译验证阶段**。

## 四、遗留 & 下一步

> ✅ 本节遗留已于 2026-08-22 起全部消化：G1DArm-Reach 编译验证 → 训练跑通 → 可视化联调全绿（见 PROGRESS.md 快照 / docs/pitfalls_mujoco_to_isaac.md）；CLAUDE.md 的 py3.10→3.11 与「已装毕」也已同步。

- **唯一剩项**：等 ACT 训完释放 GPU → `isaaclab.sh -p` 拉起 Kit → 跑 `G1DArm-Reach` 核对 4 未验证点（ActionTerm/CommandTerm 接口、obs 段位、ImplicitActuatorCfg 列表、gym 注册触发）。
- 顺带发现需更新 CLAUDE.md：py3.10→3.11；环境安装状态从「未装」→「已装毕」。

## 五、一句话给后续会话

环境已 100% 配好（含补上 g1d_rl 的 setup.py），唯一的墙是 GPU 被 ACT 占满；ACT 一释放即可用 `isaaclab.sh -p` 进编译验证，最快路径照 PROGRESS.md 的 4 未验证点逐条核对。
