"""Shared setup for the PULSE rollout evaluations."""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
from pathlib import Path

import numpy as np


def resolve_checkpoint(path: str) -> Path:
    """Resolve an explicit checkpoint or the latest numeric checkpoint in a run."""
    checkpoint = Path(path).expanduser().resolve()
    if checkpoint.is_dir():
        candidates = [(int(match.group(1)), file) for file in checkpoint.glob("model_*.pt")
                      if file.is_file() and (match := re.fullmatch(r"model_(\d+)\.pt", file.name))]
        if not candidates:
            raise FileNotFoundError(f"No model_<iteration>.pt checkpoints in {checkpoint}")
        checkpoint = max(candidates)[1]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    return checkpoint


def prepare_motion_file(args, destination: Path) -> Path:
    """Select motions before loading the simulator; preserve YAML order and names."""
    import yaml

    # Use the same ScaleTrack-relative paths as the training command.
    root = next(p for p in Path(__file__).resolve().parents if p.name == "source").parent
    if args.motion_file is None:
        config_path = Path(args.checkpoint).parent / "params" / "env.yaml"
        # BaseLoader reads only strings/containers, without instantiating Isaac Lab's Python YAML tags.
        with config_path.open() as stream:
            config = yaml.load(stream, Loader=yaml.BaseLoader)
        args.motion_file = config["commands"]["motion"]["motion_file"]
    source = root / Path(args.motion_file).expanduser()
    with source.open() as stream:
        motions = yaml.safe_load(stream)
    if not isinstance(motions, dict) or not motions:
        raise ValueError(f"Expected a nonempty motion-name to NPZ-path mapping in {source}")
    selected = list(motions.items())
    if args.first_n_traj > 0:
        selected = selected[:args.first_n_traj]
    selected = {str(name): str((root / Path(path).expanduser()).resolve(strict=True)) for name, path in selected}
    with destination.open("w") as stream:
        yaml.safe_dump(selected, stream, sort_keys=False)
    args.motion_file = str(source)
    return destination


def latent_eval_failure(env, root_height_threshold: float):
    """Flag a fall or invalid robot state before the simulator resets."""
    import torch

    motion = env.command_manager.get_term("motion")
    robot = motion.robot.data
    finite = torch.isfinite(robot.root_state_w).all(dim=-1)
    finite &= torch.isfinite(robot.joint_pos).all(dim=-1) & torch.isfinite(robot.joint_vel).all(dim=-1)
    height_error = (robot.root_pos_w[:, 2] - motion.anchor_pos_w[:, 2]).abs()
    return ~finite | (height_error > root_height_threshold)


def add_rollout_args(parser, first_n_traj):
    parser.add_argument("--motion_file", help="Motion YAML. Defaults to the training file in params/env.yaml.")
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--first_n_traj", type=int, default=first_n_traj, help="First N motions in YAML order, <=0 for all.")
    parser.add_argument("--max_steps", type=int, default=0, help="Per-motion step cap, 0 for full motions.")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--root_height_threshold", type=float, default=0.3)
    parser.add_argument("--save_plots", action=argparse.BooleanOptionalAction, default=True)


def parse_args(parser, config_type, offline=False):
    if not offline:
        from isaaclab.app import AppLauncher

        AppLauncher.add_app_launcher_args(parser)
    # AppLauncher pre-parses arguments before the required checkpoint is registered.
    parser.add_argument("--checkpoint", required=True, help="Student checkpoint or run directory.")
    cli, hydra_args = parser.parse_known_args()
    if cli.num_envs < 1 or cli.max_steps < 0:
        parser.error("--num_envs must be positive and --max_steps must be nonnegative")
    if not np.isfinite(cli.temperature) or cli.temperature < 0:
        parser.error("--temperature must be finite and nonnegative")
    if not np.isfinite(cli.root_height_threshold) or cli.root_height_threshold <= 0:
        parser.error("--root_height_threshold must be finite and positive")
    if offline and hydra_args:
        parser.error(f"Unrecognized offline arguments: {' '.join(hydra_args)}")
    sys.argv = [sys.argv[0], *hydra_args]
    cli.checkpoint = str(resolve_checkpoint(cli.checkpoint))
    args = config_type(**{name: getattr(cli, name) for name in config_type.__dataclass_fields__})
    return args, cli


def run_evaluation(args, cli, failure_term, evaluate):
    """Run one evaluator with motion completion and its chosen failure term enabled."""
    import torch
    from isaaclab.app import AppLauncher
    from my_rsl_rl.modules import load_pulse_policy

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    policy = load_pulse_policy(checkpoint)
    print(f"Checkpoint: {args.checkpoint}\nOutput: {args.save_dir}")
    with tempfile.TemporaryDirectory(prefix="scaletrack_pulse_") as temp_dir:
        motion_file = prepare_motion_file(args, Path(temp_dir) / "motions.yaml")
        simulation_app = AppLauncher(cli).app
        try:
            import gymnasium as gym
            from isaaclab.envs import ManagerBasedRLEnvCfg
            from isaaclab.managers import TerminationTermCfg
            from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
            from isaaclab_tasks.utils.hydra import hydra_task_config

            import scaletrack.tasks  # noqa: F401
            from scaletrack.utils.distillation_wrapper import DistillationVecEnvWrapper

            @hydra_task_config(checkpoint["task_name"], "rsl_rl_cfg_entry_point")
            def run(env_cfg: ManagerBasedRLEnvCfg, agent_cfg):
                env_cfg.scene.num_envs = args.num_envs
                env_cfg.seed = args.seed
                torch.manual_seed(args.seed)
                np.random.seed(args.seed)
                if cli.device is not None:
                    env_cfg.sim.device = cli.device
                env_cfg.commands.motion.motion_file = str(motion_file)
                env_cfg.commands.motion.test_motion_file = ""
                env_cfg.commands.motion.enable_reset_disturbance = False
                env_cfg.commands.motion.debug_vis = False
                env_cfg.observations.policy.enable_corruption = False
                env_cfg.observations.policy_task.enable_corruption = False
                env_cfg.events = {}
                env_cfg.terminations.time_out = None
                env_cfg.terminations.body_pos = None
                env_cfg.terminations.latent_eval_failure = TerminationTermCfg(
                    func=failure_term, params={"root_height_threshold": args.root_height_threshold}
                )
                env = gym.make(checkpoint["task_name"], cfg=env_cfg)
                try:
                    env = DistillationVecEnvWrapper.from_checkpoint(RslRlVecEnvWrapper(env), checkpoint)
                    evaluate(env, policy.to(env.device), args, simulation_app)
                finally:
                    env.close()

            run()
        finally:
            simulation_app.close()
