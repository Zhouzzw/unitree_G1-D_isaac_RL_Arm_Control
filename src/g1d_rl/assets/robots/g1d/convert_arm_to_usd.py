"""把参考 g1_left_arm.xml + 11 个 STL 装配成单臂 USD（Isaac Lab 资产）。

零资源阶段：本脚本的 **XML 解析层**可独立 dry-run 验证（不依赖 Isaac 的 pxr/omni）；
**USD 装配层**需在 Isaac Lab 环境运行（导入 pxr/omni.usd 后才可用），故分两层。

用法：
    python convert_arm_to_usd.py --dry-run            # 只解析打印关节/体树（无依赖，可验）
    python convert_arm_to_usd.py -o G1D_left_arm.usd  # 在 Isaac 环境生成 USD

产物 `G1D_left_arm.usd` 即 unitree_g1d.py 的 `G1D_ARM_USD_PATH` 目标。
构建语义对齐 mujoco：每 link = RigidBody + MassAPI(质量/质心/主惯量对角)；
关节 = RevoluteJoint + Limit(上下限) + 位置驱动(刚度/阻尼=max max = XML kp/kv)；
torso 经 FixedJoint 锚定世界（fix_base）；mesh = CollisionAPI+visual。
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
        # mesh：视觉 + 碰撞
        for g in el.findall("geom"):
            f = g.get("mesh")
            if not f:
                continue
            cls = g.get("class", "")
            link.meshes.append((f, "collision" in cls))
        for child in el.findall("body"):
            link.children.append(walk(child))
        return link

    return walk(torso_el)


# --------------------------------------------------------------------------
# USD 装配（需 Isaac 环境的 pxr / omni 包）
# --------------------------------------------------------------------------


def build_usd(torso: Link, out_path: str, kp_map: dict, kd_map: dict) -> None:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, PhysxSchema  # noqa: F401

    stage = Usd.Stage.CreateNew(out_path)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")

    world = UsdGeom.Xform.Define(stage, "/Root")
    UsdPhysics.ArticulationRootAPI.Apply(world.GetPrim())

    _stl_cache: dict = {}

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
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())

    def add_link(prim_path, link: Link, parent_mesh_path=None, is_root=False):
        xform = UsdGeom.Xform.Define(stage, prim_path)
        UsdGeom.XformCommonAPI(xform).SetTranslate(link.pos)
        UsdGeom.XformCommonAPI(xform).SetRotate((0, 0, 0))
        UsdPhysics.RigidBodyAPI.Apply(xform.GetPrim())
        mass = UsdPhysics.MassAPI.Apply(xform.GetPrim())
        mass.CreateMassAttr().Set(link.mass)
        mass.CreateCenterOfMassAttr().Set(Gf.Vec3f(*link.com))
        mass.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*link.diaginertia))
        for mesh_file, is_coll in link.meshes:
            add_mesh(xform, mesh_file, is_coll)
        return xform

    # torso 根（fix_base：ArticulationRoot + 接世界固定）
    torso_xf = add_link("/Root/torso_link", torso, is_root=True)
    UsdPhysics.ArticulationRootAPI.Apply(torso_xf.GetPrim())
    fixed = UsdPhysics.FixedJoint.Apply(UsdGeom.Xform.Define(stage, "/Root/torso_link/world").GetPrim())
    fixed.CreateBody0Rel().Set("/Root/torso_link")
    fixed.CreateBody1Rel().Set("/Root/world")

    def walk(parent_prim_path, link: Link):
        for child in link.children:
            child_path = f"{parent_prim_path}/{child.name}"
            child_xf = add_link(child_path, child)
            # 关节帧 = 子 body 本地原点（mujoco joint pos=0 → 与子 frame 一致）
            jnt = UsdPhysics.RevoluteJoint.Apply(child_xf.GetPrim())
            jnt.CreateBody0Rel().Set(parent_prim_path)
            jnt.CreateBody1Rel().Set(child_path)
            jnt.CreateAxisAttr().Set(Gf.Vec3f(*child.joint_axis))
            if child.joint_range:
                lim = UsdPhysics.JointLimitAPI.Apply(child_xf.GetPrim())
                lim.CreateLowLimitAttr().Set(child.joint_range[0])
                lim.CreateHighLimitAttr().Set(child.joint_range[1])
            # 位置驱动（kp/kv from XML actuators；effort from frcrange）
            drive = UsdPhysics.DriveAPI.Apply(child_xf.GetPrim(), "angular")
            drive.CreateTypeAttr().Set("rotational")
            jname = child.joint_name or child.name
            drive.CreateStiffnessAttr().Set(kp_map.get(jname, 0.0))
            drive.CreateDampingAttr().Set(kd_map.get(jname, 0.0))
            drive.CreateMaxForceAttr().Set(child.joint_effort)
            walk(child_path, child)

    walk("/Root/torso_link", torso)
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