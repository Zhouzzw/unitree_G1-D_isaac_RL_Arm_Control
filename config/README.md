# config/

环境 / 任务级配置文件（如关节限位、安全层、部署参数等），待需求明确后填充。

- 参考项目 G1D_Arm_RL_ws 的 config/ 含 `joint_limits.yaml`（部署安全层）+ `g1_d.srdf`（规划组）
- 本项目 Isaac 侧：关节限位通常在 env_cfg 的 `meta_info` / `actuator` 中定义，部署安全层另行维护
