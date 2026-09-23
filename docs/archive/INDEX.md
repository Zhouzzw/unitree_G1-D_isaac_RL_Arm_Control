# 归档索引（PROGRESS.md 移出的历史快照）

> 归档 = 移动不是删除，历史永远可 grep。格式：日期 | 主题 | 摘要 | tags。

| 日期 | 主题 | 摘要 | tags |
|------|------|------|------|
| 09-11 | action 真实到位判定修复 + NX 部署复现 + 真机验证 | 弃「首帧+0.5s 时间窗」假成功，改 TF 真实位姿（位置3cm/姿态5° 连续3拍）+ 执行超时 code=3；容差从 deploy_contract 注入；NX launch real send_goal → result=0 实锤 | 部署, tf, dds, 构建, eval |
| 09-05 | ADR 0005 落地：best 改由训练后 Play-eval 全量挑选 | 弃训练 reward 判 best，改干净口径（Play cfg）eval 决定；Isaac SimulationContext 单例约束→训练后一次性全量挑；新增 eval_select_best.py（成功率优先）；修多 ckpt 连续评估 inference tensor 崩溃 | eval, checkpoint, rslrl, 架构, adr |
| 09-02 | 常量持位版部署 NX + action 跑通 + 到位判定待修 | 震颤回退常量持位并部署 NX（移除 measured-hold）；py3.13 构建污染修复；/arm_move 跑通；action 到位=时间窗假成功记待办（09-11 已修） | 部署, 环境, 构建, 震颤, action |
| 08-29 | 新基线模型 NX 真机部署验证通过 + 工作区拓宽 | model_best(49600)→ONNX→scp NX；对表三项全绿；球域契约三脚本 MD5 同步；ws_pad_m 0→0.05 固化；偶发震颤未根治 | 部署, 版本, 路径, 震颤, 门禁 |
| 08-29 | 云端 50k 全量训练完成 + eval 新基线 90.9% | 4096 envs×49955 iter 全跑完（零 NaN/OOM，含 resume 续训）；eval 首次成功率 90.9%≥90% 验收线；课程 5 阶段全推进 | 云端, checkpoint, resume, eval, 课程 |
| 08-27 | 云端 4090 实测补坑（rsl_rl 配置 API 差异） | pip 版 IsaacLab 与 git main 3 处 rsl_rl 配置 API 差异→cloud_patch 补丁固化；500 冒烟全绿；踩坑实录 cloud_4090_pitfalls.md | 云端, 版本, rslrl |
| 08-27 | eval 口径修复 + best model 保存 + 5K 冒烟验证 | eval 弃 hydra 改显式加载 play_env_cfg_entry_point（旁路课程/DR 口径可复现）；BestModelOnPolicyRunner 按 rewbuffer 均值落盘 best；hold_joint_state 加 enable 门控；5K 冒烟 64.1% 链路通；提交 847c72e+30933ee | eval, checkpoint, 训练, reset |
| 08-27 | 课程 + DR 全家桶改造落地（ADR 0004） | 步数驱动 5 阶段跳变课程（2cm/5cm/15cm/full+push 渐进）+ DR 全家桶（延迟/质量/PD±20%/摩擦/push）；复位起点改造 full 安全子空间（limit_margin=0.08）+hold_joint_state；四连冒烟零 NaN | 课程, dr, 事件, reset, adr |
| 08-26 | IK 校准完成 + r 定稿（0.11, 0.37） | 校准 0% 三 bug 修复（FK torso 系起算/_quat_log 共轭/pose 阻尼 I6）；全量 78.7% 可达落档 workspace_calibration.md；拍板 r=(0.11,0.37)+el±60°+姿态±90° 暂不动；提交 be1f415 | 校准, 坐标系, 姿态, adr |
| 08-26 | 球域目标采样改造核心落地 | 盒→肩心厚壳球域（ADR 0003）：训练 sphere 双模式 + 部署 5 触点同步 + IK 校准脚本；校准 0% 卡点由 08-26 校准快照修复定稿（r=(0.11,0.37)） | 采样, 校准, adr |
| 08-26 | NX真机首验+力矩饥饿修复 | 部署链真机首验成功（臂追目标）；v_lim 1.2→3.0 根治抬臂无力（命令限速=力矩上限语义）；launch 写死 /usr/bin/python3 防 conda py3.13 抢 | nx, ros2, 部署, sim2real |
| 08-25 | 单臂部署执行层包落地 | 复制老 MuJoCo 执行层入包 g1_arm_controller_rl（6 处适配）；决策点①=老流式语义化解（执行中替换+2点豁免）；本机 sim 冒烟 7154 条零拒绝；由 08-26 NX 首验承接 | 部署, ros2, 执行层 |
| 08-25 | NX侦察+部署适配 | 远程 g1-robot(Foxy/py3.8/ORT1.16.3已装)环境侦察；现役栈=g1_arm_controller 分臂 _L/_R、执行中拒收、限速0.5 三硬约束 → 决策点①化解=新增独立执行层包（见 08-25 单臂部署快照） | nx, ros2, 部署 |
| 08-25 | 部署侧代码落地（ONNX 导出 + ROS2 节点） | policy_export 导 ONNX(1.9e-05)；rl_policy_node/target_publisher 守老契约；test_obs_replication 三全绿(限位6e-08/obs1.2e-07/动作0)已提交 11104e9；上机部分由 08-26 快照接续 | 部署, onnx, ros2 |
| 08-25 | 正确ckpt验收71% + 红球/close双修 | model_49999 验收 71.1%（平台化，9900→49999 仅+1pp）；失败 135/135 全「双超」、x 向失败率 18→41% 单调升→可达边界嫌疑；红球钉死=占位球未接线→debug_vis 修复(0cm)；点X关不掉=close() 挂死→os._exit 根治（用户实测通过） | eval, 可视化, gui, 训练 |
| 08-25 | 训练完成 + 验收 eval 三重根因修复 | 训练 50000/50000 跑完(reward 12.91 零 NaN)；「eval 卡死」三连根因=hold 循环空转+stdout 缓冲+checkpoint 字典序取错(非内存)；70.1% 系 model_9900 中途策略作废；正确 ckpt=model_49999 验收重跑待执行 | eval, 诊断, checkpoint |
| 08-24 | 训练中期检查+提前验收卡壳 | iter27.4k 健康(reward平台12-13/显存3.7GB)；速度倍率实为~5.8x非32x；「eval卡壳」当时误判内存、08-25 定案=hold循环+缓冲 | eval, 诊断, 资源 |
| 08-24 | 完整训练启动+观测体系部署 | nohup 512envs×50k 后台跑（TB:6006+双哨兵+25min体检）；--video 离屏录制核实；✅ 训练跑满完成(reward 12.91) | 训练入口, 资源 |
| 08-24 | 双臂重合修复落地（root_joint 定稿） | 根因=根 link resetXformStack 忽略 env 偏移（非 weld 结构本身）；fixed-base 对齐官方 UrdfConverter 结构；复验三连全绿(FK 0.034m/2env 分离零漂移/30iter 冒烟)+GUI 复验 | 资产, 诊断, 环境 |
| 08-24 | 关节帧+驱动双坑修复 | revolute joint 帧带 body 偏移(localPos0/Rot0)修 FK 塌缩；DriveAPI.Apply("angular")+type=force+kp/kd×π/180 修驱动死（属性名/类型双错的假象掩护）；FK 验收 PASS | 资产, 诊断 |
| 08-22 | 可视化链路跑通 + 关节帧 bug 现形 | GUI 回放全通+gui_guard 看门狗+16G swap；joint prim 缺 localPos0/Rot0→FK 塌缩臂嵌躯干，数值验证与视觉正确性解耦；eval_reach 七连修(hydra/obs/TensorDict 等) | 资产, 注册, 环境, 可视化 |
| 08-22 | 经验沉淀成文 + URDF 权威源验证入库 | 25 坑复盘归因三重叠加入 docs/pitfalls_mujoco_to_isaac.md；g1_d.urdf 实证与 MJCF 同源(限位7/7、惯性真实)入库 v2 权威源；commit 9c2e5e2+263acf8 | 资产, 文档 |
| 08-22 | 训练入口打通（NaN 双根因修复） | 30iter 冒烟全绿（4942 steps/s、episode331、time_out=1.0）；NaN=actuator 缺 armature + USD 自碰撞未排除（8 body 全互斥）；train/play 走 Kit+PPO 新格式；基线后因关节帧 bug 作废 | 资产, 注册, 环境 |
| 08-22 | G1DArm-Reach 编译验证全绿（run7） | M1/M2/M3 全 PASS：is_fixed_base=True、限位回正[-3.089,2.67]rad、torso 位移 0；2 卡点=convert 层 bug（限位属性名/单位、ArticulationRoot 位置） | 资产, 注册, 环境 |
| 08-22 | G1DArm-Reach 编译验证突破（M3 通） | M2 重写彻底过+M3 step 实测通；曾剩 is_fixed_base+限位无界 2 正确性问题（后被 run7 解决）；pxr 免 Kit 发现、convert 大重构、SetTypeName/Relationship/axis/Quatf 等 8 坑 | 资产, 注册, 环境 |
| 08-21 | G1DArm-Reach 编译验证（0.54 接口修正） | 6 轮修 6 个旧接口错（ActionTerm 导出/gym.registry/UsdFileCfg/mesh 映射/event 签名/defaultPrim），M1✅M2✅M3 挂（后被超越） | 环境, 资产, 注册 |
| 08-21 | Isaac Lab 环境配置完成 | env_isaaclab(py3.11)+IsaacSim5.1+IsaacLab0.54+rsl_rl5.0 全装好，补 g1d_rl setup.py；pxr 需 Kit 引导；曾等 GPU 编译验证 | 环境, 资源 |
| 08-20 | 骨架搭建与 reaching 需求明确 | 建骨架→调研→grill 明确 5 决策→建 CONTEXT+2ADR→推远程；当时遗留=装 Isaac | 训练入口, 资源 |
| 08-20 | G1DArm-Reach 实现填充 | 零资源 codegen 全量落盘（资产/Δq动作/目标/28维obs/8奖励/…/gym.register/自建train/eval/导出），py_compile 过，未在 Isaac 运行；遗留 mesh→USD + 4 未验证点 | codegen, 注册 |
| 08-20 | G1D 单臂资产准备 | 复用参考 g1_left_arm.xml+11 STL 到 assets/robots/g1d，写好 convert_arm_to_usd.py(XML 层已 dry-run)；遗留=Isaac 转 USD | 资产, mesh |
