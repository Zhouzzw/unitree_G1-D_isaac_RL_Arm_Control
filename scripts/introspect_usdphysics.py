# SPDX-License-Identifier: Apache-2.0
"""内省 UsdPhysics Joint API，确认 FixedJoint 的正确创建方式（一次冷启动锁定）。"""
from isaaclab.app import AppLauncher
import argparse

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from pxr import Usd, UsdGeom, UsdPhysics, Sdf  # noqa: E402

print("[INTRO] usdPhysics Joint 相关名字:", [n for n in dir(UsdPhysics) if "Joint" in n])
for cls_name in ["Joint", "RevoluteJoint", "FixedJoint", "PrismaticJoint", "GenericJoint"]:
    cls = getattr(UsdPhysics, cls_name, None)
    if cls is None:
        print(f"[INTRO] {cls_name}: NOT FOUND")
        continue
    has_apply = hasattr(cls, "Apply")
    has_define = hasattr(cls, "Define")
    print(f"[INTRO] {cls_name}: Apply={has_apply} Define={has_define} mro={[c.__name__ for c in cls.__mro__]}")

# 实际在 stage 上测创建
stage = Usd.Stage.CreateInMemory()
xform = UsdGeom.Xform.Define(stage, "/Test")
try:
    f = UsdPhysics.FixedJoint.Apply(xform.GetPrim())
    print("[INTRO] FixedJoint.Apply OK ->", f.GetPath())
except Exception as e:
    print(f"[INTRO] FixedJoint.Apply FAIL: {type(e).__name__}: {e}")
    # 兜底：用 Joint + API 类型
    try:
        j = UsdPhysics.Joint.Define(stage, "/Test/Joint")
        print("[INTRO] Joint.Define OK ->", j.GetPath())
    except Exception as e2:
        print(f"[INTRO] Joint.Define FAIL: {type(e2).__name__}: {e2}")

simulation_app.close()
print("[INTRO] DONE")