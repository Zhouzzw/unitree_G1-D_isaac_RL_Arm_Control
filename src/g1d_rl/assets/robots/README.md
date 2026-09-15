# G1D 机械臂资产

存放 G1D 机械臂的资产与配置模块：

- [`unitree_g1d.py`](unitree_g1d.py) — `ArticulationCfg`（关节顺序 / 限位 / PD 增益 / effort，来源参考 `g1_left_arm.xml`）
- [`g1d/`](g1d/README.md) — 单臂 USD 装配工具链（`g1_left_arm.xml` + STL → USD），含生成、检查、诊断脚本

资产三条路线与复现步骤见 [g1d/README.md](g1d/README.md)。
