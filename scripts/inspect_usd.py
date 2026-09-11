# SPDX-License-Identifier: Apache-2.0
"""在裸 python 里加载 pxr（独立于 Kit）检查 USD 内容，定位 joint/rigid body 结构问题。

用法：
    bash -c 'source <(python scripts/usd_env.sh) && python scripts/inspect_usd.py <usd>'
依赖：env_isaaclab conda 环境 + omni.usd.libs 的 pxr 插件路径（见 usd_env.sh）。
"""
import argparse
import os

from pxr import Usd, UsdGeom, UsdPhysics, Sdf, Tf

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("usd_path")
    args = ap.parse_args()
    stage = Usd.Stage.Open(args.usd_path)
    print(f"[INSPECT] {args.usd_path}  defaultPrim={stage.GetDefaultPrim().GetPath() if stage.GetDefaultPrim() else None}")

    # 遍历所有 prim，分类统计
    joint_prims, body_prims, api_prims = [], [], []
    for prim in stage.Traverse():
        t = prim.GetTypeName()
        path = str(prim.GetPath())
        if "Joint" in t:
            joint_prims.append((path, t))
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            body_prims.append(path)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            api_prims.append(path)

    print(f"[INSPECT] joint prims ({len(joint_prims)}):")
    for p, t in joint_prims:
        print(f"    {t:24} {p}")
    print(f"[INSPECT] RigidBody prims ({len(body_prims)}):")
    for p in body_prims:
        print(f"    {p}")
    print(f"[INSPECT] ArticulationRoot prims: {api_prims}")

    # 关节的 body0/body1 rel + axis + 双端帧（localPos/localRot——PhysX FK 数据源，
    # 缺失/恒 identity = link 塌缩进父级，8-22 关节帧 bug 即此）
    print("\n[INSPECT] joint 详情:")
    for p, t in joint_prims:
        prim = stage.GetPrimAtPath(p)
        j = UsdPhysics.Joint(prim)
        b0 = list(j.GetBody0Rel().GetTargets())
        b1 = list(j.GetBody1Rel().GetTargets())
        axis = ""
        if t == "PhysicsRevoluteJoint":
            rj = UsdPhysics.RevoluteJoint(prim)
            ax_attr = rj.GetAxisAttr()
            axis = str(ax_attr.Get() if ax_attr and ax_attr.IsValid() else "?")

        def _frame(suffix):
            pa = prim.GetAttribute(f"physics:localPos{suffix}")
            ra = prim.GetAttribute(f"physics:localRot{suffix}")
            pos = pa.Get() if pa and pa.IsValid() else None
            rot = ra.Get() if ra and ra.IsValid() else None
            return pos, rot

        p0, r0 = _frame(0)
        p1, r1 = _frame(1)
        # 驱动属性：正确命名是 drive:angular:physics:*（type 合法值 force/acceleration）。
        # 旧错误形态 physics:drive:angular:* + type=rotational → PhysX 不建 drive（8-24 坑）
        drv = []
        for suffix in ("type", "stiffness", "damping", "maxForce"):
            da = prim.GetAttribute(f"drive:angular:physics:{suffix}")
            if da and da.IsValid():
                drv.append(f"{suffix}={da.Get()}")
        mjv = prim.GetAttribute("physxJoint:maxJointVelocity")
        drv_s = " ".join(drv) if drv else "(无 drive 属性!)"
        if mjv and mjv.IsValid():
            drv_s += f" maxJointVelocity={mjv.Get():.3g}"
        print(f"    {t} {p}\n        body0={b0}\n        body1={b1}  axis={axis}")
        print(f"        frame0: pos={p0} rot={r0}")
        print(f"        frame1: pos={p1} rot={r1}")
        print(f"        drive: {drv_s}")

if __name__ == "__main__":
    main()