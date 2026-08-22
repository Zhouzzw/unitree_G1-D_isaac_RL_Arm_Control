"""把参考 g1_left_arm.xml + 11 个 STL 装配成单臂 USD（Isaac Lab 资产）。

状态（2026-08-22）：✅ **已验证现役 v1 生成器**——M1/M2/M3 编译验证全绿 + 30iter 训练冒烟通过
（4942 steps/s、零异常终止），产物 g1d_left_arm.usd 已入库 assets/robots/g1d/。
XML 解析层可独立 dry-run（免 pxr）；USD 装配层需 pxr 环境
（推荐 source scripts/usd_env.sh 免 Kit 秒级迭代；运行时正确性用 scripts/verify_compile.py 复核）。

用法：
    python convert_arm_to_usd.py --dry-run            # 只解析打印关节/体树（无依赖，可验）
    python convert_arm_to_usd.py -o G1D_left_arm.usd  # 在 pxr 环境生成 USD

构建语义对齐 mujoco：每 link = RigidBody + MassAPI(质量/质心/主惯量对角)；
关节 = PhysicsRevoluteJoint 独立 prim + schema 内建限位 physics:lowerLimit/upperLimit
（单位是度，XML 弧度须 math.degrees 换算！）+ drive:angular 位置驱动(kp/kv=XML)；
torso 经 FixedJoint 锚定世界（fix_base）；8 body 全对 FilteredPairsAPI 自碰撞互斥
（28 对——PhysX 不像 MuJoCo 自动过滤直连父子）。踩坑规则全表见 docs/pitfalls_mujoco_to_isaac.md。

v2 权威路线：整机 g1_d.urdf（同目录，2026-08-22 实证与 xml 同源）走官方 URDF importer，
届时本脚本退役为历史文档——迁移清单见同目录 README.md「路线 2」。
"""
from __future__ import annotations

import argparse
import math
import os
import struct
from dataclasses import dataclass, field
from xml.etree import ElementTree

_MESH_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "meshes")


def quat_mul(q, r):
    """四元数乘法（w, x, y, z）。"""
    return (
        q[0] * r[0] - q[1] * r[1] - q[2] * r[2] - q[3] * r[3],
        q[0] * r[1] + q[1] * r[0] + q[2] * r[3] - q[3] * r[2],
        q[0] * r[2] - q[1] * r[3] + q[2] * r[0] + q[3] * r[1],
        q[0] * r[3] + q[1] * r[2] - q[2] * r[1] + q[3] * r[0],
    )


def quat_from_euler(vector):
    """由 mujoco-body quat 属性解析四元数（字符串 w x y z）。"""
    return tuple(float(x) for x in vector.split())


@dataclass
class Link:
    """单 link：本地位姿 + 质量 + 关节 + mesh。"""

    name: str
    pos: tuple = (0.0, 0.0, 0.0)
    quat: tuple = (1.0, 0.0, 0.0, 0.0)
    mass: float = 0.0
    com: tuple = (0.0, 0.0, 0.0)
    diaginertia: tuple = (0.0, 0.0, 0.0)
    joint_name: str | None = None
    joint_axis: tuple = (0.0, 0.0, 1.0)
    joint_range: tuple | None = None
    joint_effort: float = 0.0
    joint_kp: float = 0.0
    joint_kd: float = 0.0
    meshes: list = field(default_factory=list)  # [(meshfile, is_collision)]
    children: list = field(default_factory=list)


def parse_xml(xml_path: str) -> Link:
    """解析 g1_left_arm.xml → 根 Link 树。mujoco body 相对父的位姿即关节链。"""
    root = ElementTree.parse(xml_path).getroot()
    # asset 段 mesh 名→文件映射（torso mesh 名=`torso_link` 但文件=`torso_link_rev_1_0.STL`）
    mesh_map: dict[str, str] = {}
    asset_el = root.find("asset")
    if asset_el is not None:
        for m in asset_el.findall("mesh"):
            name = m.get("name")
            f = m.get("file")
            if name:
                mesh_map[name] = f
            elif f:
                mesh_map[os.path.splitext(f)[0]] = f  # 无 name 时按文件名基名引用
    world = root.find("worldbody")
    # torso 为锚定根（weld 语义）
    torso_el = [b for b in world.findall("body") if b.get("name") == "torso_link"][0]

    def walk(el):
        link = Link(name=el.get("name"))
        link.pos = tuple(float(v) for v in el.get("pos", "0 0 0").split())
        link.quat = quat_from_euler(el.get("quat", "1 0 0 0"))
        inert = el.find("inertial")
        if inert is not None:
            link.mass = float(inert.get("mass", 0.0))
            link.com = tuple(float(v) for v in inert.get("pos", "0 0 0").split())
            link.diaginertia = tuple(float(v) for v in inert.get("diaginertia", "0 0 0").split())
        jnt = el.find("joint")
        if jnt is not None:
            link.joint_name = jnt.get("name")
            link.joint_axis = tuple(float(v) for v in jnt.get("axis", "0 0 1").split())
            rng = jnt.get("range")
            link.joint_range = tuple(float(v) for v in rng.split()) if rng else None
            frc = jnt.get("actuatorfrcrange")
            link.joint_effort = abs(float(frc.split()[1])) if frc else 0.0
        # mesh：视觉 + 碰撞（解析 name→file）
        for g in el.findall("geom"):
            f = g.get("mesh")
            if not f:
                continue
            f = mesh_map.get(f, f)
            if not os.path.splitext(f)[1]:
                f += ".STL"
            cls = g.get("class", "")
            link.meshes.append((f, "collision" in cls))
        for child in el.findall("body"):
            link.children.append(walk(child))
        return link

    return walk(torso_el)


# --------------------------------------------------------------------------
# USD 装配（需 Isaac 环境的 pxr / omni 包）
# --------------------------------------------------------------------------


def _axis_to_token(axis) -> str:
    """关节轴向量 → USD RevoluteJoint 的 `physics:axis` token。

    PhysX USD 中 joint axis 是轴名称字符串（"X"~"-Z"），非 GfVec3f。
    参考 XML 的 7 个关节轴均为 ±轴对齐（sh_pitch/elbow/wrist_pitch=Y，sh_roll/wrist_roll=X，sh_yaw/wrist_yaw=Z）。
    """
    ax_map = {
        (1.0, 0.0, 0.0): "X", (-1.0, 0.0, 0.0): "-X",
        (0.0, 1.0, 0.0): "Y", (0.0, -1.0, 0.0): "-Y",
        (0.0, 0.0, 1.0): "Z", (0.0, 0.0, -1.0): "-Z",
    }
    key = tuple(round(float(v), 4) for v in axis)
    token = ax_map.get(key)
    if token is None:
        raise ValueError(f"关节轴 {axis} 非轴对齐，无法映射到 physics:axis token")
    return token


def _set_physics_attr(prim, name: str, value, vtype=None):
    """写 joint 的 `physics:<name>` 原生属性（不存在则 Create）。

    解析器/PhysX 按属性名读取，不走 schema 类 python 实例化（0.54/USD24 部分 joint
    schema 类无法从 python 直接实例化，`Apply` 也缺失/不稳，故统一写原生属性）。
    """
    from pxr import Sdf

    attr = prim.GetAttribute(f"physics:{name}")
    if not attr:
        attr = prim.CreateAttribute(f"physics:{name}", vtype or Sdf.ValueTypeNames.Float)
    attr.Set(value)


def _apply_joint_limits(prim, low: float, high: float):
    """对 joint prim 施加限位（physics:lowerLimit / physics:upperLimit）。

    **关键 1**：`RevoluteJoint` schema 的内建属性名是 `physics:lowerLimit`/`physics:upperLimit`
    （custom=False），而非 `physics:lowLimit`/`physics:highLimit`。后者是不存在的自定义属性，
    PhysX 读不到 → 关节限位退化为 ±3.4e38。这是 8-22 卡点「限位无界」的真正根因。

    **关键 2**：usdPhysics joint 角度限位单位是**度（degrees）**，而 XML `range` 是**弧度**。
    直接写 rad 会被 PhysX 当度→转弧，限位缩小 ~57.3 倍（实测 shoulder_pitch -3.089rad
    写成 -3.089，PhysX 读回 -0.054rad）。故必须 `math.degrees()` 换算。
    """
    _set_physics_attr(prim, "lowerLimit", float(math.degrees(low)))
    _set_physics_attr(prim, "upperLimit", float(math.degrees(high)))


def _apply_joint_drive(prim, jname: str, kp_map: dict, kd_map: dict, effort: float):
    """对 joint prim 施加位置驱动（physics:drive:angular:* 原生属性）。

    drive 基名 = `physics:drive:angular`（旋转驱动通道）。类型 token / 刚度 / 阻尼 / 最大力。
    """
    from pxr import Sdf

    _set_physics_attr(prim, "drive:angular:type", "rotational", Sdf.ValueTypeNames.Token)
    _set_physics_attr(prim, "drive:angular:stiffness", float(kp_map.get(jname, 0.0)))
    _set_physics_attr(prim, "drive:angular:damping", float(kd_map.get(jname, 0.0)))
    _set_physics_attr(prim, "drive:angular:maxForce", float(effort))


def _apply_joint_schema(stage, prim, joint_type: str):
    """对 prim 施加 Joint schema，返回 joint 包装。

    **关键**：usdPhysics 的 prim 类型名带 `Physics` 前缀（`PhysicsFixedJoint`/
    `PhysicsRevoluteJoint`），与 python 类名（`UsdPhysics.FixedJoint`/`RevoluteJoint`）不同。
    PhysX 按 prim 类型名识别关节，`SetTypeName("RevoluteJoint")` 会不被识别
    （症状：rigid body 嵌套警告 + dof 数为 0）。故兜底一律写 `Physics*` 类型名。

    部分 joint schema 在此 USD 版不暴露静态 `Apply`，先试 `Apply`，缺失则 SetTypeName 兜底。
    **注意**：prim 经 `UsdGeom.Xform.Define` 已带类型 `Xform`，`GetTypeName()` 恒非空，
    故这里**无条件 SetTypeName**（不可写成 `if not prim.GetTypeName()`，那会形同没改，
    关节 prim 仍是 Xform → PhysX 不识别 → dof=0）。
    """
    from pxr import UsdPhysics

    cls = {"FixedJoint": UsdPhysics.FixedJoint, "RevoluteJoint": UsdPhysics.RevoluteJoint}[joint_type]
    tn = {"FixedJoint": "PhysicsFixedJoint", "RevoluteJoint": "PhysicsRevoluteJoint"}[joint_type]
    if hasattr(cls, "Apply"):
        try:
            return cls.Apply(prim)
        except Exception:  # noqa: BLE001
            pass
    prim.SetTypeName(tn)
    return cls(prim)


def build_usd(torso: Link, out_path: str, kp_map: dict, kd_map: dict) -> None:
    # 仅导入实际使用的核心 pxr 模块（PhysxSchema/UsdShade 属 omni 扩展，独立 pxr 无则跳过）
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    # PhysxArticulationAPI 仅 Kit 环境有（独立 pxr 无）；有则一并施加，无则忽略
    try:
        from pxr import PhysxSchema
    except ImportError:  # pragma: no cover - 独立 pxr 下无此扩展插件
        PhysxSchema = None

    stage = Usd.Stage.CreateNew(out_path)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")

    world = UsdGeom.Xform.Define(stage, "/Root")
    # **关键**：ArticulationRootAPI 施加在根 link(torso) 的**父** prim(/Root)，而非 torso 本体。
    #   —— PhysX 对「fixed joint 挂在 rigid body 上」会按 maximal-coordinate 树处理而非 fixed-base；
    #      把 articulation root 移到父级才判 is_fixed_base=True（isaaclab schemas.py 明确说明）。
    #   勿再对 torso 施加（否则 resolver 报 "multiple articulation roots"）。
    UsdPhysics.ArticulationRootAPI.Apply(world.GetPrim())
    if PhysxSchema is not None:
        try:
            PhysxSchema.PhysxArticulationAPI.Apply(world.GetPrim())
        except Exception:  # noqa: BLE001
            pass
    stage.SetDefaultPrim(world.GetPrim())  # defaultPrim 指向 /Root，Isaac Articulation 定位根必需

    _stl_cache: dict = {}
    body_paths: dict = {}  # link 名 → prim path（供自碰撞排除引用）

    def _stl_mesh(filename):
        """二进制 STL → (points(list of 3-tuple), faces(list of idx tuples))。缓存。"""
        if filename in _stl_cache:
            return _stl_cache[filename]
        import numpy as np
        with open(os.path.join(_MESH_DIR, filename), "rb") as f:
            f.seek(80)  # header
            count = struct.unpack("<I", f.read(4))[0]
            verts, faces = [], []
            for i in range(count):
                f.read(12)  # normal
                v = struct.unpack("<9f", f.read(36))
                base = len(verts)
                for j in range(3):
                    verts.append((v[j*3], v[j*3+1], v[j*3+2]))
                faces.append((base, base+1, base+2))
                f.read(2)  # attr
        _stl_cache[filename] = (verts, faces)
        return _stl_cache[filename]

    def add_mesh(link_prim, mesh_file, collision):
        verts, faces = _stl_mesh(mesh_file)
        path = f"{link_prim.GetPath()}/{os.path.splitext(mesh_file)[0]}"
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr().Set([Gf.Vec3f(*v) for v in verts])
        mesh.CreateFaceVertexCountsAttr().Set([3] * len(faces))
        mesh.CreateFaceVertexIndicesAttr().Set([i for f in faces for i in f])
        if collision:
            # ⚠️ 未显式设 physics:approximation → PhysX 默认按 convexHull 近似（精度略降，
            # 相邻件贴合 ~1mm 穿透由下方全对 FilteredPairs 兜底）。Reaching 够用；
            # 碰撞保真升级属 v2 路线（URDF importer 支持 convex decomposition），见同目录 README。
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())

    def set_link_xform(xform, link: Link):
        """link 本地位姿 = T(pos)·Q(quat)（mujoco body quat wxyz → Gf.Quatd）。

        独立 xformOp 写 translate+orient，避免 XformCommonAPI 的欧拉角损坏任意四元数
        （参考 XML 8 个 link 含非单位 quat，之前只写 translate 曾导致运动链姿态错误）。
        """
        xform.ClearXformOpOrder()
        t_op = xform.AddTranslateOp()
        t_op.Set(Gf.Vec3d(*link.pos))
        o_op = xform.AddOrientOp()
        q = link.quat  # mujoco (w, x, y, z)；orient op 默认 float 精度，配 Gf.Quatf
        o_op.Set(Gf.Quatf(q[0], q[1], q[2], q[3]))

    def add_link(prim_path, link: Link):
        xform = UsdGeom.Xform.Define(stage, prim_path)
        body_paths[link.name] = prim_path
        set_link_xform(xform, link)
        # PhysX 要求层级中每个 RigidBody 都重置 xformStack
        # （缺否则报 "missing xformstack reset"、按嵌套 rigid body 解析 → dof=0）
        UsdGeom.XformCommonAPI(xform).SetResetXformStack(True)
        UsdPhysics.RigidBodyAPI.Apply(xform.GetPrim())
        mass = UsdPhysics.MassAPI.Apply(xform.GetPrim())
        mass.CreateMassAttr().Set(link.mass)
        mass.CreateCenterOfMassAttr().Set(Gf.Vec3f(*link.com))
        mass.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*link.diaginertia))
        for mesh_file, is_coll in link.meshes:
            add_mesh(xform, mesh_file, is_coll)
        return xform

    def add_joint(jpath, parent_path, child_path, child: Link):
        """独立关节 prim：dof 名 = prim 名（`left_*_joint`，与 unitree_g1d 的
        G1D_JOINT_ORDER / actuator `.*_joint` 对齐）。

        URDF importer 标准结构：joint 为父 link 下独立 prim（兄弟于子 link），
        frame = 子 body 本地原点（T·Q，mujoco joint pos=0 语义），body0=父 body1=子。
        之前把 RevoluteJoint 直接施加在子 body prim 上 → PhysX 不识别为关节
        （rigid body 嵌套警告 + dof 数为 0），本结构为规范修复。
        """
        jx = UsdGeom.Xform.Define(stage, jpath)
        set_link_xform(jx, child)
        jnt = _apply_joint_schema(stage, jx.GetPrim(), "RevoluteJoint")
        jnt.CreateBody0Rel().AddTarget(parent_path)
        jnt.CreateBody1Rel().AddTarget(child_path)
        jnt.CreateAxisAttr().Set(_axis_to_token(child.joint_axis))
        if child.joint_range:
            _apply_joint_limits(jx.GetPrim(), child.joint_range[0], child.joint_range[1])
        # 位置驱动（kp/kv from XML actuators；effort from frcrange），原生属性写盘
        jname = child.joint_name or (child.name + "_joint")
        _apply_joint_drive(jx.GetPrim(), jname, kp_map, kd_map, child.joint_effort)
        return jnt

    # --- 根 link（torso）：RigidBody + Mass（ArticulationRootAPI 已上移到 /Root）---
    torso_xf = add_link("/Root/torso_link", torso)
    # fix_base：独立 FixedJoint weld 锚 torso→世界（Body1 留空即锚到 stage 世界根）。
    # **关键**：weld 必须是 torso_link 的**子 prim**——Isaac 判 is_fixed_base 用
    # `find_global_fixed_joint_prim(PrimRange(根 prim))`，只搜根子树内单身体 joint；
    # 若把 weld 放成 /Root 下兄弟，就不会被找到 → is_fixed_base=False（手臂自由下坠）。
    weld_x = UsdGeom.Xform.Define(stage, "/Root/torso_link/weld_torso_world")
    weld = _apply_joint_schema(stage, weld_x.GetPrim(), "FixedJoint")
    weld.CreateBody0Rel().AddTarget("/Root/torso_link")

    def walk(parent_prim_path, link: Link):
        for child in link.children:
            child_path = f"{parent_prim_path}/{child.name}"
            # 先建关节 prim，再建子 link body（兄弟关系）
            jpath = f"{parent_prim_path}/{child.joint_name or (child.name + '_joint')}"
            add_joint(jpath, parent_prim_path, child_path, child)
            add_link(child_path, child)
            walk(child_path, child)

    walk("/Root/torso_link", torso)

    # --- 自碰撞全互斥（决策 18「零自碰撞」）---
    # 相邻 STL convexHull 碰撞体在中间位形贴合穿透（~1mm），接触巨力不受 effort_limit
    # 约束 → 第一步物理即爆炸（实测 step1 关节速度 ±2.6e3 rad/s→指数发散→NaN）。
    # 注意：MuJoCo 默认过滤 joint 直连父子碰撞（XML 只需 exclude 3 对隔代 pair），
    # 但 USD/PhysX **不过滤任何 link 对** → 必须 8 body 全对互斥，不能只搬 XML 3 对。
    # 写法对齐 omni.physx/scripts/utils.py addPairFilter（FilteredPairsAPI + rel）。
    _names = list(body_paths)
    _excl: dict[str, list[str]] = {n: [] for n in _names}
    for _i, _a in enumerate(_names):
        for _b in _names[_i + 1:]:
            _excl[_a].append(_b)
            _excl[_b].append(_a)
    for _name, _others in _excl.items():
        _prim = stage.GetPrimAtPath(body_paths[_name])
        _api = UsdPhysics.FilteredPairsAPI.Apply(_prim)
        _api.CreateFilteredPairsRel().SetTargets([Sdf.Path(body_paths[o]) for o in _others])

    stage.Save()
    print(f"[OK] USD 写入: {out_path}")


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

_JOINT_ORDER = [
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
]
# 参考 XML position actuators：kp/kd 分级（与 unitree_g1d.py 一致）
_KP = {n: k for n, k in zip(_JOINT_ORDER, [200, 200, 80, 120, 40, 40, 40])}
_KD = {n: k for n, k in zip(_JOINT_ORDER, [5, 5, 3, 3, 1.5, 1.5, 1.5])}


def main():
    parser = argparse.ArgumentParser(description="G1 left_arm XML+STL → USD")
    parser.add_argument("-o", "--out", default="g1d_left_arm.usd", help="输出 USD 路径")
    parser.add_argument("--dry-run", action="store_true", help="只解析打印，不生成 USD")
    args = parser.parse_args()
    xml_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "g1_left_arm.xml")
    torso = parse_xml(xml_path)

    if args.dry_run:
        def pr(link, depth=0):
            tag = ""
            if link.joint_name:
                tag = f"  joint={link.joint_name} range={link.joint_range} axis={link.joint_axis} effort={link.joint_effort}"
            print(f"{'  '*depth}{link.name}  mass={link.mass}{tag}  mesh={len(link.meshes)}")
            for c in link.children:
                pr(c, depth + 1)
        print("=== 解析出的 link/joint 树（dry-run）===")
        pr(torso)
        return
    build_usd(torso, args.out, _KP, _KD)


if __name__ == "__main__":
    main()