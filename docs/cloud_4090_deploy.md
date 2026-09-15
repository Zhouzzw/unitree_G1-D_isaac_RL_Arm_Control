# 云端 4090 训练部署手册（算力自由平台）

> **结论**：云端 `IsaacSim5.1 + IsaacLab-2.3.2` 镜像（208/209）与本地同代（IsaacSim 5.1.0.0 +
> IsaacLab 2.3.2），**但需 3 处 API 适配**（rsl_rl 配置类差异，见 [cloud_4090_pitfalls.md](cloud_4090_pitfalls.md)）。
> 适配后即可跑通全量训练。
>
> **成本**：RTX 4090 / 24GB **138 分/时（≈1.38 元/时）**，12 核 / 50GB 内存。
> 本地 4060Ti 8GB 跑 512 envs，4090 24GB 可上 **1024~2048 envs**，训练快 3~5 倍。

> ⚠️ **重要**：云端 pip 版 IsaacLab 与本地 git main 有 3 处 rsl_rl 配置 API 差异，
> 上传后**必须先打补丁**：`bash scripts/apply_cloud_patch.sh`（细则见踩坑文档）。

---

## 〇、前置清单（本地准备，一次做齐）

| 产物 | 位置 | 说明 |
|------|------|------|
| `g1d_rl_upload.tar.gz` | 项目根 | **4.9MB**，已含 USD/XML/STL/全部脚本 |
| `scripts/init_cloud.sh` | 项目根 | 云端一键初始化（探测/symlink/装包/冒烟） |
| `scripts/train_cloud.sh` | 项目根 | 云端训练（GPU 预检/后台/日志） |

重新打包命令（如需增删内容）：
```bash
cd ~/G1D_Arm_isaac_RL_ws
tar czf g1d_rl_upload.tar.gz \
    --exclude='external' --exclude='logs' --exclude='log' \
    --exclude='outputs' --exclude='build' --exclude='install' \
    --exclude='models' --exclude='.git' --exclude='__pycache__' \
    --exclude='*.pyc' --exclude='*.npy' --exclude='*.npz' --exclude='*.csv' \
    --exclude='PROGRESS.md' --exclude='docs/archive' \
    --exclude='src/g1_arm_controller_rl/meshes' --exclude='src/g1_arm_controller_rl/log' \
    src/ scripts/ assets/ docs/ CLAUDE.md README.md .gitignore
```

---

## 一、租卡 + 选镜像

1. 打开 [gpufree.cn](https://www.gpufree.cn) → 注册/登录 → 充值（建议先充 20~50 元试跑）
2. **算力市场** → 选 **RTX 4090 / 24GB**（`100207` SKU，138 分/时）
   - ⚠️ 别选错：L40/L40S 是 1004/1005 系，价格更高，本项目 4090 足够
   - 时长：先按小时试跑，稳定后再续长
3. **镜像选择** → 镜像仓库 → 搜索 **`IsaacSim5.1+IsaacLab-2.3.2`**，选：
   - ✅ **`IsaacSim5.1+IsaacLab-2.3.2 pip安装版`**（40GB，纯净，**推荐**）
   - 或 `IsaacSim5.1+IsaacLab2.3.2 workstation版+ROS2 jazzy`（45GB，要连 ROS2 才选）
   - ⚠️ **不要选** `IsaacSim5.0+IsaacLab-2.2.1`（旧版，API 与本地 2.3.2 不兼容）
4. 启动实例 → 等状态变「**运行中**」（右上角绿点）→ 点 **Desktop** 进浏览器桌面

---

## 二、上传项目

进桌面后右键开终端（镜像默认 `isaac` conda 环境），上传 `g1d_rl_upload.tar.gz` 到 `/root/`：

**方式 A：平台自带文件上传**（推荐，无需本机装工具）
- 在实例控制台找「文件上传/OSS 上传」入口，直接传 tar.gz

**方式 B：scp**（本机执行）
```bash
scp ~/G1D_Arm_isaac_RL_ws/g1d_rl_upload.tar.gz root@<实例IP>:/root/
```

传完解压：
```bash
cd /root
tar xzf g1d_rl_upload.tar.gz
ls   # 应看到 src/ scripts/ assets/ docs/ CLAUDE.md
```

---

## 三、一键初始化（init_cloud.sh）

在 `/root` 下执行（自动完成：探测 conda 环境 → 验证版本 → 定位 IsaacLab →
建立 symlink → 装 g1d_rl 包 → 冒烟验证）：

```bash
cd /root
bash scripts/init_cloud.sh
```

> ⚠️ **云端部署前必须先打 rsl_rl 配置补丁**（pip 版 IsaacLab 与本地 git main 有 API 差异）：
> ```bash
> bash scripts/apply_cloud_patch.sh   # 覆盖 isaaclab_rl/rsl_rl 的 5 个配置文件（自动备份 .bak）
> ```
> 不打会崩：`ImportError: RslRlMLPModelCfg` / `TypeError: 'stochastic'`。详见
> [cloud_4090_pitfalls.md](cloud_4090_pitfalls.md)。

**脚本做的事**：
| 步骤 | 说明 |
|------|------|
| 0. 环境探测 | 自动找含 isaacsim 的 conda 环境并激活；打印 IsaacSim/IsaacLab/torch 版本 |
| 1. 定位 IsaacLab | 探测 `/root/IsaacLab` 等候选路径，建立 `external/IsaacLab -> 镜像IsaacLab` symlink（train.sh 依赖此路径） |
| 2. 装包 | `pip install -e src`（g1d_rl） |
| 3. 冒烟 | 注册表检查 + 500 iter 短训练（验证版本兼容 + 零 NaN） |

**期望输出**：
```
[SMOKE] 已注册 G1D 任务: ['G1DArm-Reach']
[SMOKE] G1DArm-Reach 任务可发现 ✓
```
冒烟 500 iter 跑完即环境就绪。

> **故障排查**：
> - `未找到 IsaacLab 目录` → 镜像选错了（没有 2.3.2），或 IsaacLab 不在 /root。手动找：
>   `find / -name isaaclab.sh 2>/dev/null`，找到后把路径传给脚本
> - `未探测到含 isaacsim 的 conda 环境` → 手动 `conda env list` 看环境名，`conda activate <名>` 后重跑
> - 冒烟报 API 错误 → 确认选的是 2.3.2 镜像（不是 2.2.1）

---

## 四、全量训练（train_cloud.sh）

初始化成功后，直接训练：

```bash
cd /root
# 前台跑（终端关了就中断）
bash scripts/train_cloud.sh

# 或后台跑（关终端不中断，推荐长训练）
bash scripts/train_cloud.sh --background
#   → 日志: logs/cloud_<时间戳>/train.log
#   查看进度: tail -f logs/cloud_<时间戳>/train.log

# 显存够可以加大批量（4090 24GB）
bash scripts/train_cloud.sh --num_envs 2048 --max_iterations 50000
```

**脚本预检**：
- nvidia-smi 验证 GPU 是 4090 且显存 ≥20GB（选了错机型会警告）
- torch.cuda.is_available() 确认 CUDA 可用
- 前置文件/symlink/包都就位

**训练参数参考**：
| 环境 | num_envs | 预期 steps/s |
|------|----------|-------------|
| 本地 4060Ti 8GB | 512 | ~19000 |
| 云端 4090 24GB | 1024 | ~40000+（估） |
| 云端 4090 24GB | 2048 | ~60000+（估） |

> 从 0 训 50k iter，1024 envs 预计 **6~10 小时**；2048 envs 可缩到 3~5 小时。

---

## 五、下载训练结果

训练产物在云端 `/root/logs/rsl_rl/<实验名>/<时间戳>/`：
- `model_<iter>.pt` —— 定期快照（训练侧唯一产物）
- `params/env.yaml` `params/agent.yaml` —— 训练配置
- **`model_best.pt`** —— 需在本地用 `eval_select_best.py` 逐 ckpt Play-eval 挑选后生成（ADR 0005）
- 部署契约 json 由 `src/g1d_rl/deploy/policy_export.py` 导出到 `models/`，不在训练日志内

打包下载：
```bash
# 云端
cd /root
tar czf train_out.tar.gz logs/
# 下载到本地（本机执行）
scp root@<实例IP>:/root/train_out.tar.gz ~/G1D_Arm_isaac_RL_ws/
```

解压到本地项目，用本地环境评估（Play 口径旁路课程/DR，与 ≥90% 基线可比）：
```bash
cd ~/G1D_Arm_isaac_RL_ws
tar xzf train_out.tar.gz   # 解出 logs/
bash scripts/play.sh --headless --num_episodes 200
```

---

## 六、计费与安全提醒

| 提醒 | 说明 |
|------|------|
| **按时计费** | 上电即扣费，训练完**立刻关机**（平台停机不扣） |
| **断线风险** | 长时间训练建议 `--background` + nohup，或隔段时间把模型下载回本地 |
| **磁盘上限** | 30G 系统盘，日志定期清理/下载（`rm -rf logs/cloud_*`） |
| **数据隐私** | 代码含 ROS2 部署层已从包里剔除；上传时留意 |

---

## 七、回本地继续开发

云端训练 = 把「本地卡被占用」的瓶颈挪到云端。开发仍在本地：
- 云端只跑训练，本地继续改代码/调参
- 模型下载后本地 eval 验收（第五节）
- 若要迭代训练（从 model_best 续训）：
  ```bash
  # 云端
  bash scripts/train.sh --task G1DArm-Reach --num_envs 1024 \
      --load_run <实验名> --load_checkpoint model_best.pt
  ```

---

## 附：镜像版本对照（为什么 2.3.2 才能用）

| 版本 | 本地 | 云端推荐 | 云端勿选 |
|------|------|---------|---------|
| Isaac Sim | 5.1.0.0 | 5.1 | 5.0 |
| IsaacLab | **2.3.2**（VERSION 文件）/ 0.54.4（python 包） | **2.3.2** | 2.2.1 |
| 原因 | — | 与本地同代（rsl_rl 配置 API 需打补丁，见踩坑文档） | 2.2→2.3 API 有迁移，g1d_rl 会报错 |

> 镜像 `100114` = IsaacSim5.0+IsaacLab2.2.1，与本地不同代（API 有迁移，g1d_rl 会报错）。
> 选 `IsaacSim5.1+IsaacLab-2.3.2`（208/209）与本地对齐。
