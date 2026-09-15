# SPDX-License-Identifier: Apache-2.0
"""rsl_rl 策略导出 ONNX + 部署契约 json（训练机 env_isaaclab 内运行，无需启动 Kit）。

与老项目 src/deploy/export_onnx.py 同思路（SB3 包装确定性 actor），适配 rsl-rl>=5：
    - checkpoint = dict(actor_state_dict, critic_state_dict, optimizer_state_dict, iter)
    - actor 是 MLPModel（mlp + GaussianDistribution），确定性输出 = MLP 原始输出（mean）
    - 复用 rsl_rl 自带 as_onnx() 导出包装（obs_normalizer+mlp+identity），输入 "obs"
      (1,28) float32，输出 "actions" (1,7)——即确定性 mean，不含 std/采样

产物：
    <out>.onnx            策略网络（部署唯一需要的网络文件）
    <out>_deploy_cfg.json 部署契约快照（供 C++/文档核对，数值源 deploy_contract.py）

用法（训练机）:
    conda activate env_isaaclab
    python src/g1d_rl/deploy/policy_export.py \
        --checkpoint logs/rsl_rl/G1DArm-Reach/2026-08-24_15-09-13/model_49999.pt
    # 缺省自动取 logs/rsl_rl/G1DArm-Reach/ 最新 run 的 model_best.pt（无则退化取迭代号最大 ckpt）
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from deploy_contract import (
    ACT_DIM,
    CONTROL_DT,
    DQ_MAX,
    EE_FRAME,
    JOINT_NAMES,
    ORIENT_TOL_RAD,
    OBS_DIM,
    POS_OBS_SCALE,
    POS_TOL_M,
    Q_HIGH,
    Q_LOW,
    SIM_DT,
    DECIMATION,
    TORSO_FRAME,
    TARGET_SHELL_AZ,
    TARGET_SHELL_CENTER,
    TARGET_SHELL_ELEV,
    TARGET_SHELL_R,
    TOPIC_JOINT_STATES,
    TOPIC_TARGET_POSE,
    TOPIC_TRAJECTORY_LEFT,
)

# 网络结构（agents/rsl_rl_ppo_cfg.py BasePPORunnerCfg.actor；load_state_dict strict 校验，
# 结构不符会当场报错，不会静默错配）
HIDDEN_DIMS = [512, 256, 128]
ACTIVATION = "elu"


def build_actor() -> "torch.nn.Module":
    """按训练超参独立重建 actor MLPModel（不启动 Isaac/Kit）。

    MLPModel.__init__ 需要 obs TensorDict 解析维度——喂全零假观测即可，
    结构由后续 load_state_dict(strict=True) 对 checkpoint 强校验兜底。
    """
    from tensordict import TensorDict
    from rsl_rl.models import MLPModel
    from rsl_rl.modules.distribution import GaussianDistribution

    fake_obs = TensorDict({"policy": torch.zeros(2, OBS_DIM)}, batch_size=[2])
    actor = MLPModel(
        obs=fake_obs,
        obs_groups={"actor": ["policy"]},
        obs_set="actor",
        output_dim=ACT_DIM,
        hidden_dims=HIDDEN_DIMS,
        activation=ACTIVATION,
        obs_normalization=False,  # 与 BasePPORunnerCfg.empirical_normalization=False 一致
        distribution_cfg={"class_name": GaussianDistribution, "init_std": 1.0},
    )
    return actor


def find_latest_checkpoint(root: str) -> str:
    """取最优 ckpt 路径：优先最新 run 的 model_best.pt（ADR 0005，由 eval_select_best.py 挑），
    否则退化取迭代号最大的 model_<iter>.pt（数值排序；字典序会把 'model_9900' 排在 'model_49999' 之后）。
    """
    runs = sorted(glob.glob(os.path.join(root, "*", "")))
    for run in reversed(runs):
        best = os.path.join(run, "model_best.pt")
        if os.path.isfile(best):
            return best
    # 退化路径：排除 model_best.pt 等非数字后缀（int() 会报错），按迭代号数值排序取最大
    models = [
        p for p in glob.glob(os.path.join(root, "*", "model_*.pt"))
        if os.path.basename(p).split("_")[1][0].isdigit()
    ]
    if not models:
        raise FileNotFoundError(f"未找到 checkpoint: {root}/*/model_*.pt")
    models.sort(key=lambda p: int(os.path.basename(p).split("_")[1].split(".")[0]))
    print(f"      未找到 model_best.pt，退化取迭代号最大 ckpt（未经 eval 挑选）: {models[-1]}")
    return models[-1]


def export(checkpoint: str, out_path: str) -> None:
    print(f"[1/4] 加载 checkpoint: {checkpoint}")
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    actor = build_actor()
    actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
    actor.eval()
    print(f"      iter={ckpt.get('iter')} 结构={HIDDEN_DIMS} obs={OBS_DIM} act={ACT_DIM}")

    print("[2/4] 导出 ONNX (rsl_rl as_onnx 包装, opset 18)...")
    onnx_wrapper = actor.as_onnx(verbose=False)
    onnx_wrapper.to("cpu")
    onnx_wrapper.eval()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.onnx.export(
        onnx_wrapper,
        onnx_wrapper.get_dummy_inputs(),
        out_path,
        export_params=True,
        opset_version=18,
        input_names=onnx_wrapper.input_names,   # ["obs"]
        output_names=onnx_wrapper.output_names,  # ["actions"]
        dynamic_axes=None,  # 固定 batch=1（部署推理形态）
    )
    print(f"      已写出: {out_path}")

    print("[3/4] 一致性验证: ONNX vs PyTorch (100 组随机输入)...")
    import onnxruntime as ort

    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    max_err = 0.0
    rng = np.random.default_rng(0)
    with torch.inference_mode():
        for _ in range(100):
            obs = rng.uniform(-3, 3, (1, OBS_DIM)).astype(np.float32)
            out_onnx = sess.run(None, {in_name: obs})[0]
            out_torch = onnx_wrapper(torch.from_numpy(obs)).numpy()
            max_err = max(max_err, float(np.abs(out_onnx - out_torch).max()))
    print(f"      最大误差 = {max_err:.2e}")
    assert max_err < 1e-4, "ONNX/PyTorch 不一致！"
    print("      通过 (<1e-4)")

    print("[4/4] 写部署契约 json...")
    cfg = {
        "task": "G1DArm-Reach",
        "checkpoint": os.path.abspath(checkpoint),
        "iter": ckpt.get("iter"),
        "network": {"obs_dim": OBS_DIM, "action_dim": ACT_DIM,
                    "hidden_dims": HIDDEN_DIMS, "activation": ACTIVATION},
        "control": {"sim_dt_s": SIM_DT, "decimation": DECIMATION,
                    "control_dt_s": CONTROL_DT, "dq_max_rad": DQ_MAX},
        "observation": {"pos_obs_scale": POS_OBS_SCALE, "joint_order": JOINT_NAMES,
                        "q_low_rad": Q_LOW.tolist(), "q_high_rad": Q_HIGH.tolist()},
        "frames": {"torso": TORSO_FRAME, "ee": EE_FRAME,
                   "ee_is_link_origin_no_site_offset": True},
        "success": {"pos_tol_m": POS_TOL_M, "orient_tol_rad": ORIENT_TOL_RAD},
        "goal_region": {
            "shape": "sphere_shell_around_shoulder",
            "center_torso_m": list(TARGET_SHELL_CENTER),
            "r_m": list(TARGET_SHELL_R),
            "elevation_rad": list(TARGET_SHELL_ELEV),
            "azimuth_rad": list(TARGET_SHELL_AZ),
            "note": "训练目标采样球域（ADR 0003）；真机手动目标建议落在同域内",
        },
        "topics": {"joint_states": TOPIC_JOINT_STATES,
                   "target_pose": TOPIC_TARGET_POSE,
                   "trajectory": TOPIC_TRAJECTORY_LEFT},
    }
    cfg_path = out_path.replace(".onnx", "_deploy_cfg.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    print(f"      已写出: {cfg_path}")
    print("\n完成。产物: 策略 onnx + 契约 json（机器人侧还需 deploy_contract.py）")


def main():
    parser = argparse.ArgumentParser(description="G1DArm-Reach 策略导出 ONNX")
    parser.add_argument("--checkpoint", default=None, help="ckpt 路径；缺省取最新")
    parser.add_argument("--out", default="models/g1d_arm_reach_policy.onnx",
                        help="输出 onnx 路径（默认 models/ 下）")
    args = parser.parse_args()

    ws_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
    ckpt = args.checkpoint or find_latest_checkpoint(
        os.path.join(ws_root, "logs/rsl_rl/G1DArm-Reach"))
    out = args.out if os.path.isabs(args.out) else os.path.join(ws_root, args.out)
    export(ckpt, out)


if __name__ == "__main__":
    main()
