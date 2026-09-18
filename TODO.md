# TODO.md — 项目级待办 / 风险清单

> 跨会话未完成事项与已知风险的**唯一住所**（去重合并后的项目状态）。
> 优先级 `P0`(阻塞/严重bug)·`P1`(核心缺口)·`P2`(完善/正确性)·`P3`(技术债/工程化)·`P4`(远期)；状态 `[ ]`待处理 `[~]`进行中 `[!]`已知bug/风险 `[-]`暂缓/否决。

## P1 核心功能缺口
- [ ] **NX 高抬保持震颤验证** —— 高抬目标保持 >5min，确认「少量偶发、不渐强」定性；仍震则走策略侧「到位冻结」方向

## P2 功能完善 / 正确性
- [ ] **NX 真机复验 09-18 球域预检 + demo_goals 到位率** —— `bash scripts/deploy_to_nx.sh` 重编译部署后复验两条：① 域外目标应立即回 `code=1`（旧行为白等满 10s 才报 `code=3`）；② `demo_goals.sh` 跑表内 7 点看实际到位率（`--check` 标「注意」的 02/04/05/06 为低可达风险点）
- [~] **slamware 域冲突观察项** —— NX 常驻 Slamware 视觉栈(root+FastRTPS+domain 0)的异构 SPDP 与 CycloneDDS 同域互操作；launch 实测未崩但裸测 domain 0 崩过（gdb 实锤 libddsc 解析崩）。常开场景偶发段错误**先查 Slamware** 是否换 domain/RMW；再现则隔离域或协调

## P3 技术债 / 工程化
- [ ] **URDF 死引用** —— `urdf/g1_d.urdf` 有 28 处引用不存在的 `meshes/dex1_1/*.STL`（目录缺失），以及指向旧包名 `g1_arm_controller` 的 `gz_ros2_controllers.yaml`（本包无此文件）。改 URDF 会动 NX 端 TF 树，需先确认 robot_state_publisher 是否受影响
- [ ] **meshes 资产瘦身** —— 72 个 STL 中约 49 个未被 URDF 引用（约 45MB），仍随 `CMakeLists` 的 `install(DIRECTORY meshes)` 全量同步到 NX

## P4 远期 / 调研
- [-] docker/dev 容器 —— 已否决：依赖走 conda + 云平台镜像，无重复建环境需求
- [ ] 动态追踪路线（卡片跟随）—— 见 `docs/project_datasheet.md` §10，当前 reaching 已达标，暂缓

> 同步纪律：快照「坑」表「解决」列为空 → 登本条风险清单；已解决 → 两头一起收。
