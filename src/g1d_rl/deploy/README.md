# G1DArm-Reach 部署侧（ONNX 导出 → ROS2 真机）

> 训练/部署契约单一定义源 = [deploy_contract.py](deploy_contract.py)。
> 一致性由 [test_obs_replication.py](test_obs_replication.py) 对活环境校验兜底
> （2026-08-25 全绿：限位 6e-08 / obs 1.2e-07 / 动作语义 0）。

## 链路总览

```
训练机(本机)                                机器人侧(NX, ROS2)
─────────────────────────────              ─────────────────────────────────
model_49999.pt                             rl_policy_node.py ──┐
   │ policy_export.py                        ↑↑ /joint_states   │ /planned_joint_trajectory
   ▼                                         └─ TF torso<-ee    ▼
models/g1d_arm_reach_policy.onnx           target_publisher.py  robot_interface_node
+ *_deploy_cfg.json                        （台架联调发目标）    （既有 C++ 包，驱动真机）
+ src/g1d_rl/deploy/deploy_contract.py ──────拷贝到机器人侧──→
```

上游/下游不变：真机侧 `g1_arm_controller` 包（老项目已部署 NX）的
`robot_interface_node`（订阅 `/planned_joint_trajectory` 驱动硬件）、
`arm_move_action_server`（收上层 Goal 转发 `/target_pose`）原样复用，
新策略节点只守住同一话题契约（见 deploy_contract.py TOPIC_*）。

## 文件清单

| 文件 | 跑在哪 | 作用 |
|------|--------|------|
| `deploy_contract.py` | 两边 | 契约常量 + obs 组拼公式（纯 numpy，无 isaaclab/torch） |
| `policy_export.py` | 训练机 | ckpt → ONNX + 契约 json（免 Kit，秒级） |
| `rl_policy_node.py` | 机器人 | ROS2 策略节点：obs 组拼 → onnxruntime 推理 → Δq 轨迹 |
| `target_publisher.py` | 机器人/台架 | 模拟上游发 `/target_pose`（随机/指定/角点序列） |
| `test_obs_replication.py` | 训练机 | obs/动作/限位 vs 训练环境逐位对表（守门员） |

## 操作手册

### 训练机：导出产物

```bash
conda activate env_isaaclab
python src/g1d_rl/deploy/policy_export.py
# 缺省取 logs/rsl_rl/G1DArm-Reach/*/ 最新 ckpt（数值排序）
# 产物: models/g1d_arm_reach_policy.onnx + models/g1d_arm_reach_policy_deploy_cfg.json
```

改了 env_cfg/mdp/资产后**必跑**对表测试再导出：

```bash
python src/g1d_rl/deploy/test_obs_replication.py --headless --steps 300
# 三项 PASS 才允许部署；FAIL 说明训练侧改动未同步进 deploy_contract.py
```

### 机器人侧：上机

```bash
# 1. 拷三个文件到 NX 同一目录（无 ROS 包依赖，直接跑）
scp models/g1d_arm_reach_policy.onnx \
    src/g1d_rl/deploy/{deploy_contract.py,rl_policy_node.py,target_publisher.py} \
    g1-robot:~/rl_deploy/
# NX 需: pip3 install onnxruntime numpy（ROS2 humble 自带 rclpy/tf2）

# 2. 起 robot_state_publisher + robot_interface_node（既有 launch，略）

# 3. 起策略节点
python3 rl_policy_node.py --ros-args -p model_path:=~/rl_deploy/g1d_arm_reach_policy.onnx

# 4. 另开终端发目标（台架联调；正式链路由 arm_move_action_server 发）
python3 target_publisher.py --pos 0.30 0.25 0.20 --theta 0.0 --roll 1.5708 --once
# 或连续随机: python3 target_publisher.py --random --interval 12.0
```

参数（rl_policy_node）：`control_rate`(50.0) / `velocity_limit_rad_s`(4.0，
命令限速安全层) / `action_smooth`(0=关，EMA 平滑) / `ws_pad_m`(0，采样盒放宽量)。

## 与老 MuJoCo 部署节点的语义差异（勿按老代码改回！）

| 项 | 老(G1D_Arm_RL_ws) | 新(本项目) | 原因 |
|----|-------------------|-----------|------|
| ee 定义 | wrist_yaw_link + site EE_OFFSET[0.0415,0.003,0] | **wrist_yaw_link 本体原点，无偏移** | Isaac 训练末端=body 原点 |
| ee_pos | 双偏移 (ee-torso)-torso 复刻训练 bug | **单偏移 ee−root**（TF lookup 直接给） | 新训练无双偏移 bug |
| 动作积分 | q_target 跨步累积+到位冻结+迟滞 | **每拍 clip(q_实测+dq_max·act)**，无积分器状态 | 训练 JointDeltaPositionAction 锚定当前实测位 |
| 推理 | SB3 PPO.load(py 原型)/onnxruntime(C++) | 统一 onnxruntime（py 节点直接消费 ONNX 产物） | 部署物即验证物 |
