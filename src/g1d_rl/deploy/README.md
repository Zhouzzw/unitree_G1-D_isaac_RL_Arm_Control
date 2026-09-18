# G1DArm-Reach 部署侧（ONNX 导出 → ROS2 真机）

> 训练/部署契约单一定义源 = [deploy_contract.py](deploy_contract.py)。
> 一致性由 [test_obs_replication.py](test_obs_replication.py) 对活环境校验兜底
> （2026-08-25 全绿：限位 6e-08 / obs 1.2e-07 / 动作语义 0）。

## 链路总览

```
训练机(本机)                                机器人侧(NX, ROS2 Foxy)
─────────────────────────────              ─────────────────────────────────
model_49999.pt                             rl_policy_node.py ────┐
   │ policy_export.py                        ↑↑ /joint_states    │ /planned_joint_trajectory_L
   ▼                                         └─ TF torso<-ee     ▼ (2点流式)
models/g1d_arm_reach_policy.onnx           target_publisher.py  robot_interface_node
+ *_deploy_cfg.json                        （台架联调发目标）    (g1_arm_controller_rl 包)
+ src/g1d_rl/deploy/deploy_contract.py ──拷贝到机器人侧(scripts/)──→
```

执行层 = **本项目 `src/g1_arm_controller_rl/` 包**（2026-08-25 从老 MuJoCo 项目
G1D_Arm_RL_ws/src/g1_arm_controller 复制适配：订阅话题改分臂 `_L`、rl_policy 改用
本项目 python 版）。包内自带老项目真机验证过的流式语义——**执行中替换（不拒收，
`current_traj_index_=replacing?1:0` 跳过 p0 直发 p1）+ 2 点流式轨迹豁免速度检查**
——RL 50Hz 每拍 2 点轨迹全部 Accepted（本机 sim 冒烟实测 7154 条零拒绝），
另有软停全链路（hang 标定→缓降→weight 失能，SIGINT 接管防坠臂）。
**NX 现役 g1_arm_controller(g1_d) 双臂栈不动、不依赖**（跑 RL 时只起新包）。

## 文件清单

| 文件 | 跑在哪 | 作用 |
|------|--------|------|
| `deploy_contract.py` | 两边 | 契约常量 + obs 组拼公式（纯 numpy，无 isaaclab/torch） |
| `policy_export.py` | 训练机 | ckpt → ONNX + 契约 json（免 Kit，秒级） |
| `rl_policy_node.py` | 机器人 | ROS2 策略节点：obs 组拼 → onnxruntime 推理 → Δq 轨迹 |
| `target_publisher.py` | 机器人/台架 | 模拟上游发 `/target_pose`（随机/指定/角点序列），或 `--action` 串行走 `/arm_move` 并打印到位率汇总 |
| `demo_goals.sh` | 机器人/台架 | 定点序列演示：固定 SEQ 表逐点串行走 `/arm_move`（`--check` 先校验球域，防域外点被拒） |
| `test_obs_replication.py` | 训练机 | obs/动作/限位 vs 训练环境逐位对表（守门员） |

## 操作手册

### 训练机：导出产物

```bash
conda activate env_isaaclab
python src/g1d_rl/deploy/policy_export.py
# 缺省取 logs/rsl_rl/G1DArm-Reach/ 最新 run 的 model_best.pt（ADR 0005，由 eval_select_best.py 挑）
# 无 model_best.pt 时退化取迭代号最大 ckpt，并打印提示（未经 eval 挑选）
# 产物: models/g1d_arm_reach_policy.onnx + models/g1d_arm_reach_policy_deploy_cfg.json
```

改了 env_cfg/mdp/资产后**必跑**对表测试再导出：

```bash
python src/g1d_rl/deploy/test_obs_replication.py --headless --steps 300
# 三项 PASS 才允许部署；FAIL 说明训练侧改动未同步进 deploy_contract.py
```

### 机器人侧：上机

```bash
# 1. 拷新包 + onnx 到 NX 远程工作区（工作区嵌套在 qs_arm_vision 下）
scp -r src/g1_arm_controller_rl \
    g1-robot:~/qs_arm_vision/src/G1D_Arm_isaac_RL_ws/src/
scp models/g1d_arm_reach_policy.onnx \
    g1-robot:~/qs_arm_vision/src/G1D_Arm_isaac_RL_ws/models/

# 2. NX 上编译（real 模式需 unitree_sdk2，NX 已有；Foxy 环境）
cd ~/qs_arm_vision/src/G1D_Arm_isaac_RL_ws
colcon build --base-paths src/g1_arm_controller_rl --cmake-args -DG1_REAL_ROBOT=ON
source install/setup.bash

# 3. 一键起整链（RSP + robot_interface + action_server + rl_policy[py]）
#    先 sim 冒烟验证链路（无真机动作），再 real
ros2 launch g1_arm_controller_rl real_robot.launch.py robot_mode:=sim
ros2 launch g1_arm_controller_rl real_robot.launch.py   # 默认 real 真机

# 4. 另开终端发目标（台架联调）
python3 install/g1_arm_controller_rl/share/g1_arm_controller_rl/scripts/target_publisher.py \
    --pos 0.30 0.25 0.20 --theta 0.0 --roll 1.5708 --once
# 或连续随机: ... --random --interval 12.0   （球域内采样，2026-08-26 起与训练同分布）
```

**目标位置有效域（ADR 0003）**：训练目标已从盒采样改为「以肩关节为心的球形厚壳」，
torso 系参数：center=(0.004, 0.100, 0.248)，**r∈[0.11, 0.37]**（IK 校准定稿 2026-08-26），
仰角≈(-60°,+60°)，方位角≈(-30°,+100°)（左前半球）。`--pos` 手动目标请落在该域内，
否则被 rl_policy_node 的 `in_target_shell` 门禁拒收。定稿依据见 `docs/workspace_calibration.md`。

参数（rl_policy_node)：`control_rate`(50.0) / `velocity_limit_rad_s`(**3.0**，
命令限速安全层。⚠️ 锚定实测增量语义下 v_lim·dt = 伺服最大跟踪误差 →
kp×该值 = 可用力矩：曾用老项目调参值 1.2 → 肩仅 4.8 N·m < 重力矩 8~13 N·m，
真机臂抬不起来；3.0→12 N·m 实测够用，2026-08-26 真机实证。0=纯训练语义，
每拍增量仍有 DQ_MAX·|act| 兜底) / `action_smooth`(0=关，EMA 平滑) /
`ws_pad_m`(0.05，目标球域放宽量。2026-08-29 真机实测放宽后工作区验证通过，已固化为默认；含义=整个球域边界面各向外放 pad 米：半径直接±pad、角度按该点半径换算 pad/r)。launch 参数另见
`src/g1_arm_controller_rl/launch/real_robot.launch.py` 头注释。

## 与老 MuJoCo 部署节点的语义差异（勿按老代码改回！）

| 项 | 老(G1D_Arm_RL_ws) | 新(本项目) | 原因 |
|----|-------------------|-----------|------|
| ee 定义 | wrist_yaw_link + site EE_OFFSET[0.0415,0.003,0] | **wrist_yaw_link 本体原点，无偏移** | Isaac 训练末端=body 原点 |
| ee_pos | 双偏移 (ee-torso)-torso 复刻训练 bug | **单偏移 ee−root**（TF lookup 直接给） | 新训练无双偏移 bug |
| 动作积分 | q_target 跨步累积+到位冻结+迟滞 | **每拍 clip(q_实测+dq_max·act)**，无积分器状态 | 训练 JointDeltaPositionAction 锚定当前实测位 |
| 推理 | SB3 PPO.load(py 原型)/onnxruntime(C++) | 统一 onnxruntime（py 节点直接消费 ONNX 产物） | 部署物即验证物 |
| 命令限速语义 | 老积分器下限速只影响指令平滑度，**不影响力矩**（误差可无限攒大） | **锚定实测后 v_lim·dt=伺服最大误差=kp×该值=力矩上限**，1.2 会饿死力矩抬不起臂，默认 3.0 | 两代动作语义不可共用同一组「真机调参值」 |
