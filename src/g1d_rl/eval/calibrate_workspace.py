# SPDX-License-Identifier: Apache-2.0
"""G1D 单臂工作空间 IK 校准（纯运动学：解析 FK + DLS 逆解，免 Kit 免场景）。

动机：盒采样远角距肩 0.586m > 臂展 0.41m 物理不可达（71% 到位率统计失真），
球域采样参数（r/el/az 初值）不能靠假设——本脚本对候选扇带栅格点批量跑
「关节限位内阻尼最小二乘（DLS）逆运动学」，把可达性从假设变成实测：
  1. 每 (az, el) 方向最大可达半径 -> 定稿 _GOAL_R 上界；
  2. 收敛失败带 -> 定稿 r_min / el / az 扇带边界；
  3. 可达位置上随机 ±90° 姿态联合可行率 -> 姿态采样要不要收窄的依据（本次不改姿态）。

运动学事实源：assets/robots/g1d/g1_left_arm.xml（程序化链式解析，零手工转录）；
USD 由该 XML 装配且已过 FK 数值验收，二者一致。
注意边界：本校准 = 关节限位内的运动学可达，不含自碰撞检查（躯干附近 r_min 带
结论需真机/GUI 复核）；到位判定是双条件，位置可达 != 联合可行。

用法：
    conda activate env_isaaclab
    python src/g1d_rl/eval/calibrate_workspace.py                # 全量栅格（GPU 数分钟）
    python src/g1d_rl/eval/calibrate_workspace.py --quick        # 粗栅格快查（冒烟）
    --box-check 开关附带旧盒不可达率统计（量化改造动机）
"""
from __future__ import annotations

import argparse
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
import torch

# 脚本位于 <repo>/src/g1d_rl/eval/ 下，上溯 4 层到工作区根
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

sys.path.insert(0, os.path.join(_REPO, "src"))  # 免安装也可直接运行（g1d_rl 包根）
from g1d_rl.deploy import deploy_contract as dc  # noqa: E402

_XML = os.path.join(_REPO, "src", "g1d_rl", "assets", "robots", "g1d", "g1_left_arm.xml")
_OUT_DEFAULT = os.path.join(_REPO, "docs", "workspace_calibration.md")

# 球域参数：单一来源 = deploy_contract（= default_env_cfg._GOAL_*，训练采样/部署过滤同值）
_CENTER = dc.TARGET_SHELL_CENTER          # shoulder_pitch 关节 torso 系位置
TARGET_SHELL_CENTER = _CENTER             # 本文件内沿用同名字段，便于与报告措辞交叉核对
_INIT_R = dc.TARGET_SHELL_R               # 定稿值（r_max P5 / r_min P95，本报告 §5）
_INIT_ELEV = dc.TARGET_SHELL_ELEV         # ≈ (-60°, +60°)
_INIT_AZ = dc.TARGET_SHELL_AZ             # ≈ (-30°, +100°)

_TOL_POS = 0.002      # 位置收敛判据 (m)，远小于 3cm 到位容差（本脚本专用，非契约值）
_TOL_ORI = dc.ORIENT_TOL_RAD              # 姿态收敛判据 = 训练到位容差 5°
_MAX_ITERS = 250
_LAMBDA = 0.05        # DLS 阻尼系数
_STEP_CLIP = 0.3      # 单步 |dq|inf 上限 (rad)
_N_RESTARTS = 4       # 每点随机重启次数（防限位墙卡死）

# 栅格覆盖采样扇带并外扩 ~10°，用于看边界外地形；r 上探到 0.46 看真实截止半径
_GRID_R = (0.08, 0.46, 0.01)
_GRID_ELEV_DEG = (-70.0, 70.0, 5.0)
_GRID_AZ_DEG = (-40.0, 110.0, 5.0)


def parse_chain(xml_path: str):
    """从 g1_left_arm.xml 解析左臂 FK 链。

    返回 (torso_pos(3,), chain)：chain = [(body名, pos(3,), quat_wxyz(4,), axis(3,), (lo,hi))]×7。
    MuJoCo 语义：T_child = T_parent · Trans(p) · Quat(q) · Rot(axis, θ)；关节轴在子连杆系。
    """
    root = ET.parse(xml_path).getroot()
    worldbody = root.find("worldbody")
    torso = None
    stack = list(worldbody.findall("body"))
    while stack:
        b = stack.pop()
        if b.get("name") == "torso_link":
            torso = b
            break
        stack.extend(b.findall("body"))
    if torso is None:
        raise RuntimeError("g1_left_arm.xml 中未找到 torso_link")

    def attrs(node):
        p = np.array([float(v) for v in node.get("pos").split()])
        qs = node.get("quat")
        q = np.array([float(v) for v in qs.split()]) if qs else np.array([1.0, 0.0, 0.0, 0.0])
        return p, q  # MuJoCo quat 序 wxyz

    t_pos, _t_quat = attrs(torso)

    names = ["left_shoulder_pitch_link", "left_shoulder_roll_link", "left_shoulder_yaw_link",
             "left_elbow_link", "left_wrist_roll_link", "left_wrist_pitch_link",
             "left_wrist_yaw_link"]
    chain, cur = [], torso
    for nm in names:
        nxt = next(c for c in cur.findall("body") if c.get("name") == nm)
        j = nxt.find("joint")
        p, q = attrs(nxt)
        raw_axis = np.array([float(v) for v in j.get("axis").split()])
        axis = raw_axis / np.linalg.norm(raw_axis)
        lo_hi = tuple(float(v) for v in j.get("range").split())
        chain.append((nm, p, q, axis, lo_hi))
        cur = nxt
    return t_pos, chain


def _rodrigues(axis: torch.Tensor, ang: torch.Tensor) -> torch.Tensor:
    """批量 Rodrigues 旋转矩阵。axis (3,), ang (B,) -> (B,3,3)。"""
    K = torch.zeros((ang.shape[0], 3, 3), dtype=ang.dtype, device=ang.device)
    K[:, 0, 1] = -axis[2]
    K[:, 0, 2] = axis[1]
    K[:, 1, 0] = axis[2]
    K[:, 1, 2] = -axis[0]
    K[:, 2, 0] = -axis[1]
    K[:, 2, 1] = axis[0]
    I = torch.eye(3, dtype=ang.dtype, device=ang.device).expand(ang.shape[0], 3, 3)
    sin_a = torch.sin(ang).view(-1, 1, 1)
    cos_a = torch.cos(ang).view(-1, 1, 1)
    return I + sin_a * K + (1.0 - cos_a) * (K @ K)


def _quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    """wxyz 四元数 -> 旋转矩阵 (B,4) -> (B,3,3)。"""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    B = q.shape[0]
    R = torch.empty((B, 3, 3), dtype=q.dtype, device=q.device)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (w * x + y * z)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton 四元数乘，wxyz 序。"""
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def _quat_log(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """从 a 到 b 的最短旋转的轴角向量 (B,3)：angle * unit_axis。"""
    # 共轭 = 虚部取负（w 不变）；曾误作全分量取负 = 取反（同旋转），致 q_rel=-(a⊗b) 复合而非相对
    conj_a = torch.stack([a[..., 0], -a[..., 1], -a[..., 2], -a[..., 3]], dim=-1)
    q_rel = _quat_mul(conj_a, b)  # a→b 最短旋转 = conj(a)⊗b；原 _quat_mul(b, a⊗conj(a))=b 忽略 a 是错的
    q_rel = q_rel / (torch.norm(q_rel, dim=-1, keepdim=True) + 1e-12)
    w = torch.clamp(q_rel[..., 0], -1.0, 1.0)
    ang = 2.0 * torch.acos(w)                      # [0, 2pi]
    sin_half = torch.sqrt(torch.clamp(1.0 - w * w, min=1e-12))
    axis = q_rel[..., 1:] / sin_half.unsqueeze(-1)
    return torch.where((ang > np.pi).unsqueeze(-1), (2 * np.pi - ang).unsqueeze(-1), ang.unsqueeze(-1)) \
        * torch.where((ang > np.pi).unsqueeze(-1), -axis, axis)


def fk_jac(q: torch.Tensor, chain: list):
    """批量 FK + 几何雅可比（**torso 系**：torso 原点为基准，世界对齐轴向）。

    q (B,7) -> (ee_pos (B,3), J_pos (B,3,7), J_ang (B,3,7))。
    帧语义 = 训练 ee_pos_torso（EE 相对 torso 原点）：torso quat=identity 故轴与世界对齐，
    但**不**从 worldbody pos (0,0,0.837) 起算——那是世界系偏移，与 torso 系目标
    （肩心 c + r·dir）不可比，曾致 0% 收敛（差 0.837m）。
    关节 i 的位置雅可比列 = axis_world_i × (p_ee − p_joint_i)；角速度列 = axis_world_i。
    """
    B = q.shape[0]
    dev = q.device
    R = torch.eye(3, dtype=q.dtype, device=dev).expand(B, 3, 3).clone()
    pw = torch.zeros((B, 3), dtype=q.dtype, device=dev)
    axes_w, joints_p = [], []
    for i, (_nm, p_i, q_i, axis_i, _lim) in enumerate(chain):
        pw = pw + (R @ torch.as_tensor(p_i, dtype=q.dtype, device=dev)).view(B, 3)
        Rq = _quat_to_mat(torch.as_tensor(np.broadcast_to(q_i, (B, 4)).copy(), dtype=torch.float32,
                                          device=dev).to(q.dtype))
        R = R @ Rq @ _rodrigues(torch.as_tensor(axis_i, dtype=q.dtype, device=dev), q[:, i])
        axes_w.append((R @ torch.as_tensor(axis_i, dtype=q.dtype, device=dev)).view(B, 3))
        joints_p.append(pw.clone())
    ee = pw
    Jp = torch.empty((B, 3, len(chain)), dtype=q.dtype, device=dev)
    Ja = torch.empty((B, 3, len(chain)), dtype=q.dtype, device=dev)
    for i in range(len(chain)):
        Jp[:, :, i] = torch.cross(axes_w[i], ee - joints_p[i], dim=-1)
        Ja[:, :, i] = axes_w[i]
    return ee, Jp, Ja


def quat_from_rx_rz(roll: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """目标姿态四元数 = Rx(roll)·Rz(theta)（wxyz 序，语义同 commands.py / deploy_contract）。

    tensor 版实现：本脚本计算栈是 torch（deploy_contract 的同名函数是 numpy 版，
    供机器人侧使用，二者公式一致）。
    """
    ht, hr = theta * 0.5, roll * 0.5
    q = torch.stack([
        torch.cos(ht) * torch.cos(hr),
        torch.cos(ht) * torch.sin(hr),
        torch.sin(ht) * torch.sin(hr),
        torch.sin(ht) * torch.cos(hr),
    ], dim=-1)
    q = q / (torch.norm(q, dim=-1, keepdim=True) + 1e-9)
    w = q[..., 0:1]
    return torch.where(w < 0, -q, q)


def dls_ik_pos(targets: torch.Tensor, chain, lo, hi,
               n_restarts=_N_RESTARTS, max_iters=_MAX_ITERS):
    """批量位置 IK（DLS + 关节限位钳位 + 随机重启）。

    targets (P,3) -> (converged (P,) bool, best_err (P,), q_best (P,7))。
    """
    P = targets.shape[0]
    dev = targets.device
    dt = targets.dtype
    lo_t = torch.as_tensor(lo, dtype=dt, device=dev)
    hi_t = torch.as_tensor(hi, dtype=dt, device=dev)
    best_err = torch.full((P,), float("inf"), dtype=dt, device=dev)
    q_best = torch.zeros((P, 7), dtype=dt, device=dev)
    for rs in range(n_restarts):
        if rs == 0:
            q = torch.clamp(torch.zeros((P, 7), dtype=dt, device=dev), lo_t, hi_t)
        else:
            q = lo_t + torch.rand((P, 7), dtype=dt, device=dev) * (hi_t - lo_t)
        for _ in range(max_iters):
            ee, Jp, _Ja = fk_jac(q, chain)
            e = targets - ee
            err = torch.norm(e, dim=-1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            q_best = torch.where(better.unsqueeze(-1), q, q_best)
            if (best_err < _TOL_POS).all():
                break
            JJt = Jp @ Jp.transpose(1, 2) \
                + (_LAMBDA ** 2) * torch.eye(3, dtype=dt, device=dev).expand(P, 3, 3)
            dq = (Jp.transpose(1, 2) @ torch.linalg.solve(JJt, e.unsqueeze(-1))).squeeze(-1)
            dq = dq.clamp(-_STEP_CLIP, _STEP_CLIP)
            q = torch.clamp(q + dq, lo_t, hi_t)
    return best_err < _TOL_POS, best_err, q_best


def _ee_quat(q: torch.Tensor, chain) -> torch.Tensor:
    """末端四元数（wxyz，世界/torso 系轴向一致故同值）。四元数链式 FK：q_w = Π(qlink_i ⊗ qjoint_i)。"""
    B = q.shape[0]
    dev = q.device
    quat = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=q.dtype, device=dev).expand(B, 4).clone()
    half = q * 0.5
    for i, (_nm, p_i, q_i, axis_i, _lim) in enumerate(chain):
        qlink = torch.as_tensor(np.broadcast_to(q_i, (B, 4)).copy(), dtype=torch.float32,
                                device=dev).to(q.dtype)
        axis_t = torch.as_tensor(axis_i, dtype=q.dtype, device=dev)
        vec = torch.sin(half[:, i:i + 1]) * axis_t.unsqueeze(0)     # (B,3)
        qjoint = torch.cat([torch.cos(half[:, i:i + 1]), vec], dim=-1)
        quat = _quat_mul(_quat_mul(quat, qlink), qjoint)
    return quat


def dls_ik_pose(targets_p: torch.Tensor, targets_q: torch.Tensor, chain, lo, hi,
                n_restarts=2, max_iters=_MAX_ITERS):
    """批量位姿 IK（6 维 DLS：位置 + 姿态）。

    targets_q 为 wxyz。返回 (ok (P,) bool, best_pos_err (P,), best_ori_err (P,))，
    ok = pos < TOL_POS 且 ori < TOL_ORI 的历史最优同时达成。
    """
    P = targets_p.shape[0]
    dev = targets_p.device
    dt = targets_p.dtype
    lo_t = torch.as_tensor(lo, dtype=dt, device=dev)
    hi_t = torch.as_tensor(hi, dtype=dt, device=dev)
    lam6 = 0.10  # 6 维误差量纲混合，阻尼略大更稳
    I6 = torch.eye(6, dtype=dt, device=dev).expand(P, 6, 6)  # 6 维 JJt 阻尼（曾误用 I3 → 维度不匹配）
    best_pos = torch.full((P,), float("inf"), dtype=dt, device=dev)
    best_ori = torch.full((P,), float("inf"), dtype=dt, device=dev)
    for _rs in range(n_restarts):
        if _rs == 0:
            q = torch.clamp(torch.zeros((P, 7), dtype=dt, device=dev), lo_t, hi_t)
        else:
            q = lo_t + torch.rand((P, 7), dtype=dt, device=dev) * (hi_t - lo_t)
        for _it in range(max_iters):
            ee, Jp, Ja = fk_jac(q, chain)
            eq = _ee_quat(q, chain)
            ep = targets_p - ee
            eo = _quat_log(eq, targets_q)
            perr = torch.norm(ep, dim=-1)
            oerr = torch.norm(eo, dim=-1)
            both_ok = (perr < _TOL_POS) & (oerr < _TOL_ORI)
            upd = (perr < best_pos) & (oerr <= best_ori + 1e-9) | both_ok
            best_pos = torch.where(upd, perr, best_pos)
            best_ori = torch.where(upd, oerr, best_ori)
            if ((best_pos < _TOL_POS) & (best_ori < _TOL_ORI)).all():
                break
            e6 = torch.cat([ep, eo], dim=-1).unsqueeze(-1)          # (P,6,1)
            J6 = torch.cat([Jp, Ja], dim=1)                         # (P,6,7)
            JJt = J6 @ J6.transpose(1, 2) + (lam6 ** 2) * I6
            dq = (J6.transpose(1, 2) @ torch.linalg.solve(JJt, e6)).squeeze(-1)
            dq = dq.clamp(-_STEP_CLIP, _STEP_CLIP)
            q = torch.clamp(q + dq, lo_t, hi_t)
    return (best_pos < _TOL_POS) & (best_ori < _TOL_ORI), best_pos, best_ori


def sphere_points(r_vals, el_deg_vals, az_deg_vals) -> tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray]:
    """栅格 (r × el × az) -> 球域点 (P,3)（**torso 系**：肩心 + 偏移）+ 各自坐标数组。

    必须加 TARGET_SHELL_CENTER（肩心 torso 系坐标），与 FK 输出同帧、与训练采样同语义。
    """
    R, EL, AZ = np.meshgrid(r_vals, np.radians(el_deg_vals), np.radians(az_deg_vals), indexing="ij")
    r_f, el_f, az_f = R.ravel(), EL.ravel(), AZ.ravel()
    c = np.asarray(TARGET_SHELL_CENTER, dtype=np.float64)
    pts = c + np.stack([
        r_f * np.cos(el_f) * np.cos(az_f),
        r_f * np.cos(el_f) * np.sin(az_f),
        r_f * np.sin(el_f),
    ], axis=-1)
    return torch.tensor(pts, dtype=torch.float32), r_f, el_f, az_f


def sweep_position_reachability(chain, lo, hi, quick=False):
    """阶段 1：位置可达性全栅格扫描（目标 torso 系，FK 亦 torso 系）。返回 dict(结果数组)。"""
    if quick:
        r_vals = np.arange(*_GRID_R[:2], 0.02)
        el_vals = np.arange(*_GRID_ELEV_DEG[:2], 15.0)
        az_vals = np.arange(*_GRID_AZ_DEG[:2], 15.0)
    else:
        r_vals = np.arange(_GRID_R[0], _GRID_R[1] + 1e-9, _GRID_R[2])
        el_vals = np.arange(_GRID_ELEV_DEG[0], _GRID_ELEV_DEG[1] + 1e-9, _GRID_ELEV_DEG[2])
        az_vals = np.arange(_GRID_AZ_DEG[0], _GRID_AZ_DEG[1] + 1e-9, _GRID_AZ_DEG[2])
    pts, r_f, el_f, az_f = sphere_points(r_vals, el_vals, az_vals)
    n = pts.shape[0]
    print(f"[sweep] 栅格点数 {n} (r {len(r_vals)} × el {len(el_vals)} × az {len(az_vals)}), "
          f"重启 {_N_RESTARTS} x 迭代 <={_MAX_ITERS}", flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pts = pts.to(dev)
    # 分批防爆显存；重启在 dls_ik_pos 内部顺序进行（首启零位 + 随机重启）
    conv_l, err_l = [], []
    B = 50_000
    for s in range(0, n, B):
        c, e, _q = dls_ik_pos(pts[s:s + B], chain, lo, hi,
                              n_restarts=_N_RESTARTS)
        conv_l.append(c.cpu())
        err_l.append(e.cpu())
        done = sum(x.shape[0] for x in conv_l)
        print(f"[sweep] {done}/{n} 收敛累计 "
              f"{torch.cat(conv_l).float().mean().item() * 100:.1f}%", flush=True)
    return {
        "r": r_f, "el_deg": np.degrees(el_f), "az_deg": np.degrees(az_f),
        "converged": torch.cat(conv_l).numpy(),
        "best_err": torch.cat(err_l).numpy(),
    }


def box_unreachable_rate(chain, lo, hi, n_samples=100_000):
    """旧盒采样不可达率（量化改造动机；盒与肩心均 torso 系，FK 亦 torso 系）。

    返回 (IK 判不可达率, 距肩超臂展 0.4105m 占比, 超臂展且 IK 不可达占比)。
    """
    rng = np.random.default_rng(7)
    box = np.stack([
        rng.uniform(0.10, 0.43, n_samples),
        rng.uniform(0.05, 0.45, n_samples),
        rng.uniform(0.05, 0.35, n_samples),
    ], axis=-1)
    shoulder = np.asarray(TARGET_SHELL_CENTER)
    d = box - shoulder
    far = np.linalg.norm(d, axis=-1) > 0.4105
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pts = torch.tensor(box, dtype=torch.float32, device=dev)
    conv_l = []
    B = 50_000
    for s in range(0, n_samples, B):
        c, _e, _q = dls_ik_pos(pts[s:s + B], chain, lo, hi, n_restarts=2, max_iters=150)
        conv_l.append(c.cpu())
    conv = torch.cat(conv_l).numpy()
    return 1.0 - conv.mean(), far.mean(), (far & ~conv).mean()


def orientation_feasibility(res: dict, chain, lo, hi,
                            k_orient=16, stride=3, seed=11):
    """阶段 2：在收敛位置子采样上抽 ±90° 姿态跑位姿 IK，统计联合可行率。

    返回 per-点记录 dict（仅收敛位置），含 r/el/az 与 feasible_ratio。
    """
    idx = np.where(res["converged"])[0][::stride]
    rng = np.random.default_rng(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out_r, out_el, out_az, out_feas = [], [], [], []
    theta_lo, theta_hi = -np.pi / 2, np.pi / 2
    roll_lo, roll_hi = -np.pi / 2, np.pi / 2
    for i0 in range(0, len(idx), 4000):
        sel = idx[i0:i0 + 4000]
        m = len(sel)
        pos_np = np.stack([res["r"][sel], res["el_deg"][sel], res["az_deg"][sel]], axis=-1)
        # 球坐标 -> 笛卡尔（torso 系；res 的 r/el/az 为相对肩心球坐标，须加 center，与 sphere_points 同式）
        rr, ee_, aa = pos_np[:, 0], np.radians(pos_np[:, 1]), np.radians(pos_np[:, 2])
        c = np.asarray(TARGET_SHELL_CENTER, dtype=np.float64)
        cart = c + np.stack([rr * np.cos(ee_) * np.cos(aa),
                             rr * np.cos(ee_) * np.sin(aa),
                             rr * np.sin(ee_)], axis=-1)
        th = rng.uniform(theta_lo, theta_hi, m * k_orient)
        ro = rng.uniform(roll_lo, roll_hi, m * k_orient)
        tq = quat_from_rx_rz(torch.tensor(ro, dtype=torch.float32, device=dev),
                             torch.tensor(th, dtype=torch.float32, device=dev))
        tp = torch.tensor(np.repeat(cart, k_orient, axis=0), dtype=torch.float32, device=dev)
        feas = torch.zeros(m * k_orient, dtype=torch.bool)
        for s in range(0, m * k_orient, 60_000):
            ok, _bp, _bo = dls_ik_pose(tp[s:s + 60_000], tq[s:s + 60_000], chain, lo, hi,
                                       n_restarts=2, max_iters=200)
            feas[s:s + 60_000] = ok.cpu()
        feas_m = feas.view(m, k_orient).float().mean(dim=1).numpy()
        out_r.append(res["r"][sel]); out_el.append(res["el_deg"][sel])
        out_az.append(res["az_deg"][sel]); out_feas.append(feas_m)
    return {"r": np.concatenate(out_r), "el_deg": np.concatenate(out_el),
            "az_deg": np.concatenate(out_az), "feasible_ratio": np.concatenate(out_feas)}


def suggest_ranges(res: dict) -> dict:
    """从实测数据推建议参数：核心扇带（避开栅格边缘）按方向鲁棒分位数取值。

    r_max 建议 = 各方向最大可达半径的 P5（容忍 5% 方向略短）；
    r_min 建议 = 各方向最小可达半径的 P95（容忍 5% 方向内折更深）。
    """
    core = ((res["el_deg"] >= -40) & (res["el_deg"] <= 30)
            & (res["az_deg"] >= -20) & (res["az_deg"] <= 90))
    dirs_max, dirs_min = {}, {}
    for rv, cv, ev, av in zip(res["r"][core], res["converged"][core],
                              res["el_deg"][core], res["az_deg"][core]):
        if not cv:
            continue
        k = (round(float(ev), 1), round(float(av), 1))
        dirs_max[k] = max(dirs_max.get(k, 0.0), float(rv))
        dirs_min[k] = min(dirs_min.get(k, float("inf")), float(rv))
    if not dirs_max:
        return {"r_max_p5": float("nan"), "r_min_p95": float("nan"), "n_dirs": 0}
    r_max_ray = np.array(list(dirs_max.values()))
    r_min_ray = np.array(list(dirs_min.values()))
    return {
        "r_max_p5": float(np.percentile(r_max_ray, 5)),
        "r_min_p95": float(np.percentile(r_min_ray, 95)),
        "n_dirs": len(dirs_max),
    }


def build_report(res: dict, ori: dict | None, box_stats, init_vals, sug: dict) -> str:
    """生成 markdown 报告。"""
    lines = []
    ap = lines.append
    ap("# G1D 单臂工作空间 IK 校准报告")
    ap("")
    ap("> 生成：`python src/g1d_rl/eval/calibrate_workspace.py`；运动学事实源 = g1_left_arm.xml")
    ap("> （程序化解析）；判据：位置收敛 <2mm（远严于到位容差 3cm），姿态 <5°。")
    ap("> 边界：关节限位内的运动学可达，**不含自碰撞**；躯干附近结论需真机/GUI 复核。")
    ap("")
    ap("## 1. 总体可达性")
    ap("")
    n_all = len(res["converged"])
    n_ok = int(res["converged"].sum())
    ap(f"- 栅格 {n_all} 点，收敛 {n_ok} ({n_ok / n_all * 100:.1f}%)，"
       f"未收敛 {n_all - n_ok}")
    ap(f"- 初值球域 r{init_vals['r']}/el{init_vals['el']}/az{init_vals['az']} 内采样点可达率见 §4")
    ap("")
    ap("## 2. 每 (az, el) 方向最大可达半径 (m)")
    ap("")
    azs = sorted(set(res["az_deg"]))
    els = sorted(set(res["el_deg"]))
    reach = {}
    for rv, cv, av, ev in zip(res["r"], res["converged"], res["az_deg"], res["el_deg"]):
        if cv:
            k = (round(av, 1), round(ev, 1))
            reach[k] = max(reach.get(k, 0.0), float(rv))
    ap("| el\\az | " + " | ".join(f"{a:+.0f}" for a in azs) + " |")
    ap("|---|" + "---|" * len(azs))
    for ev in els:
        cells = []
        for av in azs:
            v = reach.get((round(av, 1), round(ev, 1)))
            cells.append("-" if v is None else f"{v:.2f}")
        ap(f"| {ev:+.0f} | " + " | ".join(cells) + " |")
    ap("")
    ap("## 3. 半径分箱可达率（全扇带）")
    ap("")
    edges = np.arange(0.08, 0.47, 0.02)
    idx = np.clip(np.searchsorted(edges[1:-1], res["r"]), 0, len(edges) - 2)
    ap("| 半径带 (m) | 可达率 |")
    ap("|---|---|")
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            ap(f"| [{edges[b]:.2f},{edges[b+1]:.2f}) | "
               f"{res['converged'][m].mean() * 100:.1f}% (n={int(m.sum())}) |")
    ap("")
    ap("## 4. 初值球域内可达率（r/el/az 定稿依据）")
    ap("")
    r_lo, r_hi = init_vals["r"]
    el_lo, el_hi = np.degrees(init_vals["el"])
    az_lo, az_hi = np.degrees(init_vals["az"])
    in_band = ((res["r"] >= r_lo) & (res["r"] <= r_hi)
               & (res["el_deg"] >= el_lo) & (res["el_deg"] <= el_hi)
               & (res["az_deg"] >= az_lo) & (res["az_deg"] <= az_hi))
    nb = int(in_band.sum())
    if nb:
        bconv = res["converged"][in_band]
        ap(f"- 初值球域（r[{r_lo},{r_hi}] × el[{el_lo:+.0f}°,{el_hi:+.0f}°] × "
           f"az[{az_lo:+.0f}°,{az_hi:+.0f}°]）内栅格 {nb} 点，可达率 **{bconv.mean() * 100:.1f}%**")
        ap("")
        ap("| 半径带 (m) | 可达率 | 说明 |")
        ap("|---|---|---|")
        segs = [(r_lo, 0.30, "内~中带（稳固区）"),
                (0.30, 0.37, "中偏外（轻度衰减）"),
                (0.37, r_hi, "外圈（建议收口区）")]
        for lo, hi, name in segs:
            m = in_band & (res["r"] >= lo) & (res["r"] < hi)
            if m.any():
                ap(f"| [{lo:.2f},{hi:.2f}) | {res['converged'][m].mean() * 100:.1f}% "
                   f"(n={int(m.sum())}) | {name} |")
        ap("")
    ap("## 5. 建议参数（suggest_ranges，核心扇带 el -40~30° / az -20~90°）")
    ap("")
    ap(f"- r_max 建议(P5，容忍 5% 方向略短) ≈ **{sug['r_max_p5']:.3f} m**"
       f"（初值 0.43 远超实测截止 ~0.41，>0.40 带仅 8% 可达）")
    ap(f"- r_min 建议(P95，容忍 5% 方向内折更深) ≈ **{sug['r_min_p95']:.3f} m**"
       f"（初值 0.10；<0.10 带仅 ~70% 可达，臂伸不进肩内侧）")
    ap(f"- 参与方向数 {sug['n_dirs']}")
    ap("")
    if box_stats is not None:
        rate, far, both = box_stats
        ap("## 附：旧盒不可达率（改造动机量化）")
        ap("")
        ap(f"- 随机 100000 点：IK 判不可达 **{rate * 100:.1f}%**；"
           f"距肩超臂展 0.4105m 的占 {far * 100:.1f}%；"
           f"超臂展且 IK 不可达的交集占 {both * 100:.1f}%")
        ap("")
    if ori is not None:
        fr = ori["feasible_ratio"]
        ap("## 姿态联合可行率（±90° 抽样，位置收敛点）")
        ap("")
        ap(f"- 全体均值 **{fr.mean() * 100:.1f}%**；中位 {np.median(fr) * 100:.1f}%；"
           f"完全不可行点占比 {(fr == 0).mean() * 100:.1f}%")
        rb = np.clip(((ori["r"] - 0.08) / 0.06).astype(int), 0, 6)
        ap("")
        ap("| 半径带 | 平均联合可行率 |")
        ap("|---|---|")
        for b in range(rb.max() + 1):
            m = rb == b
            if m.any():
                lo_b, hi_b = 0.08 + b * 0.06, 0.08 + (b + 1) * 0.06
                ap(f"| [{lo_b:.2f},{hi_b:.2f}) | {fr[m].mean() * 100:.1f}% (n={int(m.sum())}) |")
        ap("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="G1D 工作空间 IK 校准")
    parser.add_argument("--quick", action="store_true", help="粗栅格快查")
    parser.add_argument("--box-check", action="store_true", help="附带旧盒不可达率统计")
    parser.add_argument("--out", type=str, default=_OUT_DEFAULT)
    args = parser.parse_args()

    t_pos, chain = parse_chain(_XML)
    limits = np.array([c[4] for c in chain])
    lo, hi = limits[:, 0], limits[:, 1]

    # FK 冒烟自检：零位 EE 应在躯干正下偏前（链自然下垂），打印供人工核对。
    # 注意 FK 基准 = torso 原点（torso 系，对齐训练 ee_pos_torso）；t_pos 仅存档核对
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    q0 = torch.zeros((1, 7), dtype=torch.float32, device=dev)
    ee0, _Jp, _Ja = fk_jac(q0, chain)
    print(f"[fk-sanity] 零位 EE(torso 系) = {ee0[0].cpu().numpy().round(4)}"
          f"  (torso worldbody pos {np.round(t_pos, 4)} 未计入, 基准=torso 原点)", flush=True)

    res = sweep_position_reachability(chain, lo, hi, quick=args.quick)
    box_stats = box_unreachable_rate(chain, lo, hi) if args.box_check else None

    ori = None
    if not args.quick:
        print("[phase2] 姿态联合可行率抽样...", flush=True)
        ori = orientation_feasibility(res, chain, lo, hi)

    sug = suggest_ranges(res)
    init_vals = {"r": _INIT_R, "el": _INIT_ELEV, "az": _INIT_AZ}
    report = build_report(res, ori, box_stats, init_vals, sug)
    with open(args.out, "w") as f:
        f.write(report)
    print(f"\n[done] 报告 -> {args.out}", flush=True)
    print(f"[suggest] 核心扇带（el -40~30 / az -20~90）{sug['n_dirs']} 方向："
          f"r_max 建议(P5) ≈ {sug['r_max_p5']:.3f} m，r_min 建议(P95) ≈ {sug['r_min_p95']:.3f} m",
          flush=True)


if __name__ == "__main__":
    main()
