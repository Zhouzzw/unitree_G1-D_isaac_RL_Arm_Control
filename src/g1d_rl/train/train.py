"""G1D reaching 训练入口（自建，绕过 external train.py 的 Unitree-* 白名单）。

移植自 external/unitree_rl_lab/scripts/rsl_rl/train.py，仅差异：
- `--task` 不受 Unitree-* choices 限制（choices=None，接受 G1DArm-Reach 等任意已注册任务）。
- 任务注册 import g1d_rl.tasks。
- 部署导出用本域的 g1d_rl.utils.export_deploy_cfg（训练/部署归一化契约落盘，第二里程碑用）。
- 复用 external 的 cli_args（rsl_rl --clip/--ob_... 覆盖）与 AppLauncher 参数。

用法：
    conda activate env_isaaclab
    python src/g1d_rl/train/train.py --headless --task G1DArm-Reach --num_envs 1024
    # --max_iterations 覆盖；--resume 续训；--video 录训练视频
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

import gymnasium as gym
import inspect
import shutil
import statistics
from datetime import datetime
from importlib import metadata

# rsl-rl 的 pip 包名为 "rsl-rl-lib"（import 名 rsl_rl），用于 deprecated cfg 迁移的版本判断
installed_version = metadata.version("rsl-rl-lib")

from rsl_rl.runners import OnPolicyRunner

from isaaclab.app import AppLauncher

# 复用 external 的 cli_args（--clip_actions/--ob_ 式 rsl_rl 参数覆盖）
_UT_SCRIPTS = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "external", "unitree_rl_lab", "scripts", "rsl_rl")
)
if os.path.isdir(_UT_SCRIPTS):
    sys.path.insert(0, _UT_SCRIPTS)
    import cli_args  # noqa: E402
    sys.path.pop(0)
else:
    cli_args = None

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False

# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Train G1D reaching with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200)
parser.add_argument("--video_interval", type=int, default=2000)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--task", type=str, default="G1DArm-Reach", help="Name of the gym task.")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--distributed", action="store_true", default=False)
if cli_args is not None:
    cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

if args_cli.video:
    args_cli.enable_cameras = True

# 交给 hydra 的只有 hydra 相关参数
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# Isaac 规范：SimulationApp 实例化后才能 import isaaclab/omni 深层模块
# （否则 `isaaclab.utils.mesh` → `pxr` 未注入，报 "No module named 'pxr'"，冒烟已验证）
from isaaclab.envs import (  # noqa: E402
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlOnPolicyRunnerCfg,
    RslRlVecEnvWrapper,
)
# deprecated cfg 迁移函数：IsaacLab git main（本地 2.3.2+dev）新增；pip 版（云端 2.3.2.post1）
# 无此导出。本项目 agent_cfg 已用新格式（actor+critic+obs_groups），迁移本就无需执行 →
# 云端缺失时优雅降级为跳过（本地有则照用，对齐官方 train.py）。
try:
    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg  # noqa: E402
except ImportError:
    handle_deprecated_rsl_rl_cfg = None
from isaaclab_tasks.utils import get_checkpoint_path  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

# 任务注册触发（含 gym.register）：在 App 启动后 import（对齐 external，避免启动前触 USD）
import g1d_rl.tasks  # noqa: F401,F403,E402
from g1d_rl.utils.export_deploy_cfg import export_deploy_cfg  # noqa: E402


class BestModelOnPolicyRunner(OnPolicyRunner):
    """在 rsl_rl 定期快照基础上，额外按 episode 奖励均值挑选 best 模型保存。

    rsl_rl 5.x 原生 `OnPolicyRunner.learn()` 只有 `save_interval` 定期快照 + 末尾 final 模型，
    **没有 best model 机制**（site-packages 已核实）。本子类重写 `save()`：

    - 每次保存普通 checkpoint 时（含 save_interval 快照与末尾 final），
      用 `logger.rewbuffer`（最近 ≤100 个完成 episode 的累计奖励）均值做进度指标；
    - 若优于历史 best，额外写一份 `model_best.pt`（直接 torch.save，避免递归 save()）。
    - `model_best.pt` 与普通 checkpoint 同格式（含 `alg.save()` + `iter` + `infos`），
      可被 `runner.load(model_best.pt)` 直接续训，也可被 eval 加载评估。

    设计取舍：比较频率 = save_interval（默认 100 iter），不打断训练、不引入 eval 开销；
    rewbuffer maxlen=100 → best 代表「最近 ~100 episode 均值最优」，是训练进度的合理代理。
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._best_reward = float("-inf")

    def save(self, path: str, infos: dict | None = None) -> None:
        super().save(path, infos)
        # 仅在主进程日志开启时比较（writer is not None），对齐 learn() 的保存条件
        if self.logger.writer is None:
            return
        buf = self.logger.rewbuffer
        mean_rew = statistics.mean(buf) if buf else float("-inf")
        if mean_rew > self._best_reward:
            self._best_reward = mean_rew
            best_path = os.path.join(self.logger.log_dir, "model_best.pt")
            saved_dict = self.alg.save()
            saved_dict["iter"] = self.current_learning_iteration
            saved_dict["infos"] = {"best_reward": mean_rew}
            torch.save(saved_dict, best_path)
            print(
                f"[BEST] iter {self.current_learning_iteration} mean_reward={mean_rew:.4f} "
                f"→ saved {os.path.basename(best_path)}",
                flush=True,
            )


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Train with RSL-RL agent."""
    if cli_args is not None:
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    # deprecated cfg 迁移（policy→actor/critic、stochastic→distribution_cfg、清除遗留字段）：
    # 对齐官方 isaaclab_tasks train.py；云端 isaaclab_rl 无此 API 时跳过（本项目 cfg 已是新格式）
    if handle_deprecated_rsl_rl_cfg is not None:
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"
        seed = agent_cfg.seed + app_launcher.local_rank
        env_cfg.seed = seed
        agent_cfg.seed = seed

    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)
    print(f"[INFO] Logging experiment in directory: {log_dir}")

    # env
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # checkpoint resume
    resume_path = None
    if agent_cfg.resume:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner = BestModelOnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    runner.add_git_repo_to_log(__file__)
    if resume_path:
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        runner.load(resume_path)

    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    export_deploy_cfg(env.unwrapped, log_dir)  # 训练/部署归一化契约落盘
    shutil.copy(
        inspect.getfile(env_cfg.__class__),
        os.path.join(log_dir, "params", os.path.basename(inspect.getfile(env_cfg.__class__))),
    )

    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()