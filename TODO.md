# TODO.md — 项目级待办 / 风险清单

> 跨会话未完成事项与已知风险的**唯一住所**（去重合并后的项目状态）。
> 格式与词汇规范见 CLAUDE.md（progress skill）：优先级 `P0`(阻塞/严重bug)·`P1`(核心缺口)·`P2`(完善/正确性)·`P3`(技术债/工程化)·`P4`(远期)；状态 `[ ]`待处理 `[~]`进行中 `[x]`完成 `[!]`已知bug/风险 `[-]`暂缓/否决。

## P1 核心功能缺口
- [ ] **NX 高抬保持震颤验证** —— 高抬目标保持 >5min，确认「少量偶发、不渐强」定性；仍震则走策略侧「到位冻结」方向（清来源：09-02 遗留）
- [x] **agent_cfg `resume` 复位核实** —— 已核实本地默认 False（上游默认、cfg 无显式设置、git 无 True 固化），**无需改代码**；三处过期文档（CLAUDE.md 头部/src-README）已同步

## P2 功能完善 / 正确性
- [~] **slamware 域冲突观察项** —— NX 常驻 Slamware 视觉栈(root+FastRTPS+domain 0)的异构 SPDP 与 CycloneDDS 同域互操作；launch 实测未崩但裸测 domain 0 崩过(gdb 实锤 libddsc 解析崩)。常开场景偶发段错误**先查 Slamware** 是否换 domain/RMW；再现则隔离域或协调

## P3 技术债 / 工程化（开源维护）
- [x] **源码补 Apache-2.0 SPDX 头** —— 62 个第一方源文件已加 `SPDX-License-Identifier: Apache-2.0`（.py/.cpp/.hpp/.sh/CMakeLists；shebang 脚本标在其后）。**上游衍生文件保持原样**：`scripts/cloud_patch/*.py`（5 个，IsaacLab BSD-3-Clause）未改动
- [x] **`package.xml` maintainer email 占位符替换** —— 已改 `2661762781@qq.com`
- [x] **`src/README.md` 末尾「环境交付口径」核对** —— 已完成：§9 收敛为「从零重装走 docs/依赖编译指南.md」指针，安装命令块去重，无冗余冲突

## P4 远期 / 调研
- [-] **docker/dev 容器** —— 已否决（YAGNI）：本依赖走 conda + 云平台镜像，无重复建环境需求，不预支
- [ ] 动态追踪路线（卡片跟随）—— 见 docs/project_datasheet §10 后续方向，当前 reaching 已达标，暂缓

> 同步纪律：快照「坑」表「解决」列为空 → 登本条风险清单；已解决 → 两头一起收。