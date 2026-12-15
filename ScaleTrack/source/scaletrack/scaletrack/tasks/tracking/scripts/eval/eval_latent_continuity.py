r"""Evaluate PULSE latent continuity and perturbation sensitivity in ScaleTrack.

Run from ScaleTrack using the Isaac Lab Python environment::

    python source/scaletrack/scaletrack/tasks/tracking/scripts/eval/eval_latent_continuity.py \
        --checkpoint logs/rsl_rl/g1_bfm_pulse/<run> \
        --motion_file source/scaletrack/data/example/example.yaml --headless

B1 records prior means, log variances, sampled latents and decoded actions.
B2 measures single-step action sensitivity and H-step COM divergence after a
one-step latent perturbation, scaled by the conditional prior standard deviation.
Paired rollouts use the same motion start and sampling noise. Fall/invalid-state
termination is distinguished from motion completion, and COM is captured before
Isaac Lab's automatic reset. COM error uses the last common finite step.

A run directory selects its highest-numbered model_<iteration>.pt. Results and
plots go directly to <checkpoint_dir>/eval/latent_continuity/. Every fresh rollout
requires a complete distillation checkpoint (posterior, prior and decoder).
Use --temperature 0 for deterministic prior actions. --from_debug_logs analyzes
B1 from saved trajectories without starting Isaac Lab. The default
--debug_logs_dir is the output folder.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List

import numpy as np

if __package__:
    from . import pulse_eval
else:
    import pulse_eval


@dataclass
class EvalArgs:
    checkpoint: str
    motion_file: str | None = None
    num_envs: int = 1
    first_n_traj: int = 3
    max_steps: int = 0  # B1 per-motion cap; 0 evaluates complete trajectories.
    temperature: float = 1.0
    seed: int = 42
    perturbation_scales: List[float] = field(default_factory=lambda: [0.05, 0.1, 0.2])
    n_perturbation_samples_B2a: int = 10
    n_perturbation_samples_B2b: int = 10
    rollout_horizon: int = 50
    root_height_threshold: float = 0.3
    from_debug_logs: bool = False
    debug_logs_dir: str | None = None
    save_plots: bool = True

    @property
    def exp_name(self) -> str:
        return Path(self.checkpoint).parent.name

    @property
    def save_dir(self) -> Path:
        return Path(self.checkpoint).parent / "eval" / "latent_continuity"


@dataclass
class TrajectoryLatentData:
    """Latent time-series data for a single trajectory."""
    traj_name: str

    prior_mu: np.ndarray
    prior_logvar: np.ndarray
    latent_z: np.ndarray
    action: np.ndarray
    proprio: np.ndarray | None = None  # Only used by the fixed-observation perturbation test.

    def __post_init__(self):
        self.delta_z = np.linalg.norm(np.diff(self.latent_z, axis=0), axis=1)
        self.delta_mu = np.linalg.norm(np.diff(self.prior_mu, axis=0), axis=1)
        self.delta_a = np.linalg.norm(np.diff(self.action, axis=0), axis=1)

    @classmethod
    def from_npz(cls, npz_path: Path) -> "TrajectoryLatentData":
        with np.load(npz_path, allow_pickle=False) as data:
            name = str(data["traj_name"].item())
            arrays = [data[key] for key in ("prior_mu", "prior_logvar", "latent_z", "action")]
        if any(a.ndim != 2 or not all(a.shape) or not np.isfinite(a).all() for a in arrays):
            raise ValueError(f"Expected finite, nonempty (time, features) arrays in {npz_path}")
        mu, logvar, latent, action = arrays
        if not (mu.shape == logvar.shape == latent.shape and len(action) == len(mu)):
            raise ValueError(f"Unaligned latent/action time series in {npz_path}")
        return cls(name, mu, logvar, latent, action)


@dataclass
class ContinuityMetrics:
    """Aggregated continuity metrics across trajectories."""
    n_trajectories: int = 0
    n_steps: int = 0

    # Δz statistics
    mean_delta_z: float = 0.0
    std_delta_z: float = 0.0
    p50_delta_z: float = 0.0
    p95_delta_z: float = 0.0
    max_delta_z: float = 0.0

    # Δμ statistics
    mean_delta_mu: float = 0.0
    std_delta_mu: float = 0.0
    p50_delta_mu: float = 0.0
    p95_delta_mu: float = 0.0
    max_delta_mu: float = 0.0

    # Δa statistics
    mean_delta_a: float = 0.0
    std_delta_a: float = 0.0
    p50_delta_a: float = 0.0
    p95_delta_a: float = 0.0
    max_delta_a: float = 0.0

    # Correlations
    corr_delta_z_delta_a: float = 0.0
    corr_delta_mu_delta_a: float = 0.0

    # Interpretation
    latent_is_smooth: bool = False  # Δz is small relative to latent std
    noise_dominates_jitter: bool = False  # corr(Δz,Δa) >> corr(Δμ,Δa)

    @staticmethod
    def from_trajectories(trajectories: List[TrajectoryLatentData]) -> "ContinuityMetrics":
        """Aggregate metrics from multiple trajectories."""
        metrics = ContinuityMetrics(n_trajectories=len(trajectories))

        z = np.concatenate([t.delta_z for t in trajectories])
        mu = np.concatenate([t.delta_mu for t in trajectories])
        action = np.concatenate([t.delta_a for t in trajectories])
        metrics.n_steps = len(z)
        # A one-frame evaluation has no consecutive pairs.
        if not metrics.n_steps:
            return metrics

        for key, values in (("z", z), ("mu", mu), ("a", action)):
            setattr(metrics, f"mean_delta_{key}", float(values.mean()))
            setattr(metrics, f"std_delta_{key}", float(values.std()))
            setattr(metrics, f"p50_delta_{key}", float(np.percentile(values, 50)))
            setattr(metrics, f"p95_delta_{key}", float(np.percentile(values, 95)))
            setattr(metrics, f"max_delta_{key}", float(values.max()))

        if metrics.n_steps > 2 and metrics.std_delta_a > 1e-8:
            if metrics.std_delta_z > 1e-8:
                metrics.corr_delta_z_delta_a = float(np.corrcoef(z, action)[0, 1])
            if metrics.std_delta_mu > 1e-8:
                metrics.corr_delta_mu_delta_a = float(np.corrcoef(mu, action)[0, 1])

        metrics.latent_is_smooth = metrics.mean_delta_z < 1.0
        metrics.noise_dominates_jitter = metrics.corr_delta_z_delta_a > metrics.corr_delta_mu_delta_a + 0.1
        return metrics


@dataclass
class PerturbationResult:
    """Results from a single perturbation test."""
    scale: float
    n_samples: int

    # Single-step action difference: ||a(z') - a(z)||
    mean_action_diff: float = 0.0
    std_action_diff: float = 0.0
    max_action_diff: float = 0.0

    # H-step rollout divergence
    mean_terminal_com_error: float = 0.0  # COM position error after H steps
    mean_survival_steps: float = 0.0      # Average steps before termination
    termination_rate: float = 0.0         # Fraction of rollouts that terminated early

    # B2a and B2b have independent sample counts.
    n_rollout_samples: int = 0
    n_com_samples: int = 0
    mean_comparison_steps: float = 0.0
    baseline_termination_rate: float = 0.0
    motion_completion_rate: float = 0.0


def load_continuity_from_debug_logs(debug_dir: str | Path, first_n_traj: int = 0) -> List[TrajectoryLatentData]:
    """Use the report manifest when present, excluding stale files from older runs."""
    directory = Path(debug_dir).expanduser().resolve()
    manifest = directory / "latent_continuity_results.json"
    if manifest.is_file():
        entries = json.loads(manifest.read_text())["trajectories"]
        files = [directory / entry["file"] for entry in entries]
    else:
        files = sorted(directory.glob("*.npz"))
    if first_n_traj > 0:
        files = files[:first_n_traj]
    if not files:
        raise FileNotFoundError(f"No trajectory NPZ files found in {directory}")
    trajectories = [TrajectoryLatentData.from_npz(path) for path in files]
    print(f"Loaded {len(trajectories)} trajectories from {directory}")
    return trajectories


def checked_decode(policy, latent, proprio):
    import torch

    actions = policy.decoder(latent, proprio)
    if not torch.isfinite(actions).all():
        raise RuntimeError("Non-finite actions; stopped before stepping the simulator.")
    return actions


def run_continuity_rollout(env, policy, args: EvalArgs, simulation_app) -> List[TrajectoryLatentData]:
    """Evaluate each selected motion once, excluding padding and auto-reset rows."""
    import torch

    motion = env.motion
    motion.is_evaluating = True
    n_motions = motion.num_motion
    generator = torch.Generator(device=env.device).manual_seed(args.seed)
    trajectories = []
    with torch.inference_mode():
        for start in range(0, n_motions, env.num_envs):
            ids = torch.arange(start, min(start + env.num_envs, n_motions))
            batch_size = len(ids)
            motion.motion_ids[:batch_size] = ids
            motion.motion_ids[batch_size:] = ids[0]
            lengths = motion.time_totals[ids].clone()
            if args.max_steps > 0:
                lengths.clamp_(max=args.max_steps)
            active = torch.arange(env.num_envs, device=env.device) < batch_size
            buffers = [[] for _ in ids]
            obs, _ = env.reset()
            for step in range(int(lengths.max())):
                if not simulation_app.is_running():
                    raise RuntimeError("Simulation closed before evaluation finished.")
                rows = active.nonzero(as_tuple=False).squeeze(-1)
                if not rows.numel():
                    break
                proprio = obs[policy.proprio_key][rows]
                mu = policy.prior(proprio)
                noise = torch.randn(mu.shape, device=mu.device, dtype=mu.dtype, generator=generator)
                latent = mu + args.temperature * policy.latent_std * noise
                decoded = checked_decode(policy, latent, proprio)
                values = [x.cpu().numpy() for x in (mu, latent, decoded, proprio)]
                for index, row in enumerate(rows.cpu().tolist()):
                    buffers[row].append(tuple(value[index].copy() for value in values))
                actions = torch.zeros(env.num_envs, env.num_actions, device=env.device)
                actions[rows] = decoded
                obs, _, dones, _ = env.step(actions)
                active &= ~dones.bool()
                active[:batch_size] &= (step + 1 < lengths).to(env.device)
            for row, motion_id in enumerate(ids.tolist()):
                mu, latent, actions, proprio = [np.stack(x) for x in zip(*buffers[row])]
                traj = TrajectoryLatentData(
                    str(motion.motion_names[motion_id]), mu, np.full_like(mu, policy.log_variance),
                    latent, actions, proprio,
                )
                trajectories.append(traj)
                print(f"  {traj.traj_name}: {len(mu)}/{int(lengths[row])} steps")
    return trajectories


def run_perturbation_test(policy, trajectories, args: EvalArgs) -> Dict[float, PerturbationResult]:
    """B2a: perturb fixed observations sampled uniformly from the B1 frames."""
    import torch

    rng = np.random.default_rng(args.seed + 1)
    observations = np.concatenate([t.proprio for t in trajectories])
    indices = rng.integers(len(observations), size=args.n_perturbation_samples_B2a)
    device = next(policy.parameters()).device
    proprio = torch.as_tensor(observations[indices], device=device)
    results = {}
    with torch.inference_mode():
        mu = policy.prior(proprio)
        noise = torch.as_tensor(rng.standard_normal(mu.shape), dtype=mu.dtype, device=device)
        delta = torch.as_tensor(rng.standard_normal(mu.shape), dtype=mu.dtype, device=device)
        latent = mu + args.temperature * policy.latent_std * noise
        baseline = checked_decode(policy, latent, proprio)
        for scale in args.perturbation_scales:
            perturbed = checked_decode(policy, latent + scale * policy.latent_std * delta, proprio)
            diffs = torch.linalg.vector_norm(perturbed - baseline, dim=-1).cpu().numpy()
            results[scale] = PerturbationResult(
                scale, len(diffs), float(diffs.mean()), float(diffs.std()), float(diffs.max())
            )
    return results


def capture_com_and_failure(env, root_height_threshold: float):
    """Termination hook: preserve terminal physics state before Isaac Lab resets."""
    robot = env.command_manager.get_term("motion").robot.data
    # Startup mass randomization is disabled in this evaluator.
    masses = robot.default_mass.to(robot.body_com_pos_w.device).unsqueeze(-1)
    env._latent_continuity_com = ((robot.body_com_pos_w * masses).sum(1) / masses.sum(1)).clone()
    env._latent_continuity_failed = pulse_eval.latent_eval_failure(env, root_height_threshold).clone()
    return env._latent_continuity_failed


def rollout_from_motion_starts(env, policy, args, simulation_app, ids, noise, delta, scale, reset_seed):
    """One B2b branch; return pre-reset COM paths and true failure flags."""
    import torch

    motion = env.motion
    motion.is_evaluating = True
    batch_size = len(ids)
    motion.motion_ids[:batch_size] = ids
    motion.motion_ids[batch_size:] = ids[0]
    lengths = motion.time_totals[ids].clamp(max=args.rollout_horizon)
    torch.manual_seed(reset_seed)
    obs, _ = env.reset()
    initial_proprio = obs[policy.proprio_key][:batch_size].clone()
    active = torch.arange(env.num_envs, device=env.device) < batch_size
    com = np.full((args.rollout_horizon, batch_size, 3), np.nan)
    steps = np.zeros(batch_size, dtype=int)
    failed = np.zeros(batch_size, dtype=bool)
    completed = np.zeros(batch_size, dtype=bool)
    for step in range(int(lengths.max())):
        if not simulation_app.is_running():
            raise RuntimeError("Simulation closed before perturbation evaluation finished.")
        rows = active.nonzero(as_tuple=False).squeeze(-1)
        if not rows.numel():
            break
        proprio = obs[policy.proprio_key][rows]
        mu = policy.prior(proprio)
        latent = mu + args.temperature * policy.latent_std * noise[step, rows]
        if step == 0:
            latent = latent + scale * policy.latent_std * delta[rows]
        actions = torch.zeros(env.num_envs, env.num_actions, device=env.device)
        actions[rows] = checked_decode(policy, latent, proprio)
        obs, _, dones, _ = env.step(actions)
        row_ids = rows.cpu().numpy()
        com[step, row_ids] = env.unwrapped._latent_continuity_com[rows].cpu().numpy()
        steps[row_ids] += 1
        failures = env.unwrapped._latent_continuity_failed[rows].cpu().numpy()
        failed[row_ids] |= failures
        completed[row_ids] |= dones[rows].bool().cpu().numpy() & ~failures
        active &= ~dones.bool()
        active[:batch_size] &= (step + 1 < lengths).to(env.device)
    return com, steps, failed, completed, initial_proprio


def run_rollout_divergence_test(env, policy, args, simulation_app, results):
    """B2b: matching resets/noise isolate the effect of a t=0 perturbation."""
    import torch

    motion = env.motion
    n_motions = motion.num_motion
    rng = np.random.default_rng(args.seed + 1000)
    # Cycle through selected motions so short runs cover distinct initial states.
    motion_ids = torch.arange(args.n_perturbation_samples_B2b) % n_motions
    records = {scale: {key: [] for key in ("errors", "comparison_steps", "steps", "failed", "baseline_failed", "completed")}
               for scale in args.perturbation_scales}
    latent_dim = policy.policy_config["latent_dim"]
    with torch.inference_mode():
        for start in range(0, len(motion_ids), env.num_envs):
            ids = motion_ids[start:start + env.num_envs]
            noise = torch.as_tensor(
                rng.standard_normal((args.rollout_horizon, len(ids), latent_dim)),
                dtype=torch.float32, device=env.device,
            )
            delta = torch.as_tensor(rng.standard_normal((len(ids), latent_dim)), dtype=torch.float32, device=env.device)
            reset_seed = args.seed + 1000 + start
            baseline = rollout_from_motion_starts(
                env, policy, args, simulation_app, ids, noise, delta, 0.0, reset_seed
            )
            for scale, record in records.items():
                branch = rollout_from_motion_starts(
                    env, policy, args, simulation_app, ids, noise, delta, scale, reset_seed
                )
                if not torch.allclose(baseline[4], branch[4], atol=1e-5, rtol=1e-5):
                    raise RuntimeError("Paired resets produced different initial policy observations.")
                for row in range(len(ids)):
                    common = np.isfinite(baseline[0][:, row]).all(-1) & np.isfinite(branch[0][:, row]).all(-1)
                    valid_steps = np.flatnonzero(common)
                    if len(valid_steps):
                        last = valid_steps[-1]
                        record["errors"].append(float(np.linalg.norm(baseline[0][last, row] - branch[0][last, row])))
                        record["comparison_steps"].append(int(last) + 1)
                for key, values in zip(("steps", "failed", "baseline_failed", "completed"),
                                       (branch[1], branch[2], baseline[2], branch[3])):
                    record[key].extend(values.tolist())
    for scale, record in records.items():
        if not record["errors"]:
            raise RuntimeError(f"No finite paired COM samples at perturbation scale {scale}.")
        result = results[scale]
        result.n_rollout_samples = len(record["steps"])
        result.n_com_samples = len(record["errors"])
        result.mean_terminal_com_error = float(np.mean(record["errors"]))
        result.mean_comparison_steps = float(np.mean(record["comparison_steps"]))
        result.mean_survival_steps = float(np.mean(record["steps"]))
        result.termination_rate = float(np.mean(record["failed"]))
        result.baseline_termination_rate = float(np.mean(record["baseline_failed"]))
        result.motion_completion_rate = float(np.mean(record["completed"]))
        print(f"  η={scale:g}: COM error={result.mean_terminal_com_error:.5f}, "
              f"survival={result.mean_survival_steps:.1f}, failures={result.termination_rate:.1%}")


def plot_continuity_analysis(
    trajectories: List[TrajectoryLatentData],
    metrics: ContinuityMetrics,
    save_dir: Path,
    exp_name: str,
):
    """Generate B1 visualization plots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = (
        ("z", "Latent", "tab:blue", "orange"),
        ("mu", "Prior Mean", "orange", "darkred"),
        ("a", "Action", "green", "darkgreen"),
    )
    labels = {"z": "||Δz||", "mu": "||Δμ||", "a": "||Δa||"}
    n = len(trajectories)
    fig, axes = plt.subplots(n, 3, figsize=(15, 4 * n), squeeze=False)
    fig.suptitle(f"Latent Continuity Time Series: {exp_name}", fontsize=14)
    for row, traj in zip(axes, trajectories):
        for ax, (key, name, color, _) in zip(row, series):
            values = getattr(traj, f"delta_{key}")
            if values.size:
                ax.plot(values, alpha=0.7, color=color)
                ax.axhline(values.mean(), color="r", linestyle="--", label=f"mean={values.mean():.3f}")
                ax.legend(fontsize=8)
            ax.set(ylabel=labels[key], title=f"{traj.traj_name} - {name} Jump")
            ax.grid(True, alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("Time step")
    fig.tight_layout()
    fig.savefig(save_dir / "continuity_time_series.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    deltas = {key: np.concatenate([getattr(t, f"delta_{key}") for t in trajectories]) for key in labels}
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"Jump Distributions: {exp_name}", fontsize=14)
    for ax, (key, name, color, highlight) in zip(axes, series):
        if metrics.n_steps:
            mean = getattr(metrics, f"mean_delta_{key}")
            p95 = getattr(metrics, f"p95_delta_{key}")
            ax.hist(deltas[key], bins=50, alpha=0.7, color=color, edgecolor="black")
            ax.axvline(mean, color="r", linestyle="--", label=f"mean={mean:.3f}")
            ax.axvline(p95, color=highlight, linestyle="--", label=f"p95={p95:.3f}")
            ax.legend()
        ax.set(xlabel=labels[key], ylabel="Count", title=f"{name} Jump Distribution")
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_dir / "continuity_histograms.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Latent-Action Correlation: {exp_name}", fontsize=14)
    for ax, (key, name, color, _) in zip(axes, series[:2]):
        ax.scatter(deltas[key], deltas["a"], alpha=0.3, s=5, color=color)
        corr = getattr(metrics, f"corr_delta_{key}_delta_a")
        ax.set(xlabel=f"{labels[key]} ({name} Jump)", ylabel="||Δa|| (Action Jump)", title=f"Correlation = {corr:.3f}")
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_dir / "continuity_correlation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_perturbation_results(
    perturbation_results: Dict[float, PerturbationResult],
    save_dir: Path,
    exp_name: str,
):
    """Generate B2 visualization plots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scales = sorted(perturbation_results.keys())

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"Local Perturbation Test (B2): {exp_name}", fontsize=14)

    # 1. Action difference vs perturbation scale
    ax = axes[0]
    mean_diffs = [perturbation_results[s].mean_action_diff for s in scales]
    std_diffs = [perturbation_results[s].std_action_diff for s in scales]
    ax.errorbar(scales, mean_diffs, yerr=std_diffs, marker='o', capsize=5)
    ax.set_xlabel('Perturbation Scale η')
    ax.set_ylabel('||a(z\') - a(z)||')
    ax.set_title('Single-Step Action Sensitivity')
    ax.grid(True, alpha=0.3)

    # 2. COM error vs perturbation scale
    ax = axes[1]
    com_errors = [perturbation_results[s].mean_terminal_com_error for s in scales]
    ax.plot(scales, com_errors, marker='s', color='orange')
    ax.set_xlabel('Perturbation Scale η')
    ax.set_ylabel('Terminal COM Error')
    ax.set_title(f'H-Step Rollout Divergence')
    ax.grid(True, alpha=0.3)

    # 3. Termination rate vs perturbation scale
    ax = axes[2]
    term_rates = [perturbation_results[s].termination_rate for s in scales]
    ax.bar(scales, term_rates, width=0.03, color='red', alpha=0.7)
    ax.set_xlabel('Perturbation Scale η')
    ax.set_ylabel('Termination Rate')
    ax.set_title('Early Termination Under Perturbation')
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_dir / "perturbation_test.png", dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  Perturbation plots saved to {save_dir}")


def save_results(args, trajectories, metrics, perturbation_results):
    """Keep the source metric schema and list the current run's trajectory files."""
    args.save_dir.mkdir(parents=True, exist_ok=True)
    config = asdict(args)
    config["exp_name"] = args.exp_name
    report = {
        "config": config,
        "continuity_metrics": asdict(metrics),
        "perturbation_results": {str(k): asdict(v) for k, v in perturbation_results.items()},
        "definitions": {
            "n_steps": "Number of within-trajectory consecutive-frame differences (B1).",
            "com": "Mass-weighted world-space center of mass of all robot bodies, in meters.",
            "mean_terminal_com_error": "COM distance at the last common finite post-step state, before auto-reset.",
            "termination_rate": "Fraction of perturbed rollouts with fall/invalid state; excludes motion completion.",
            "mean_survival_steps": "Executed steps through failure, motion completion, or rollout_horizon.",
            "n_samples": "Number of fixed-observation B2a tests; n_rollout_samples counts B2b pairs.",
            "perturbation": "At t=0 only: z += scale * prior_std * delta; paired branches share sampling noise.",
        },
        "trajectories": [],
    }
    for index, traj in enumerate(trajectories):
        safe_name = re.sub(r"[^\w.-]+", "_", traj.traj_name)[:160]
        filename = f"traj_{index:05d}_{safe_name}_latent_data.npz"
        report["trajectories"].append({"name": traj.traj_name, "n_steps": len(traj.latent_z), "file": filename})
        np.savez(
            args.save_dir / filename, traj_name=traj.traj_name,
            prior_mu=traj.prior_mu, prior_logvar=traj.prior_logvar,
            latent_z=traj.latent_z, action=traj.action,
            delta_z=traj.delta_z, delta_mu=traj.delta_mu, delta_a=traj.delta_a,
        )
    with (args.save_dir / "latent_continuity_results.json").open("w") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(f"Results saved to: {args.save_dir}")


def finish_evaluation(args, trajectories, perturbation_results):
    metrics = ContinuityMetrics.from_trajectories(trajectories)
    print(f"B1: {metrics.n_trajectories} trajectories, {metrics.n_steps} frame differences")
    print(f"  Mean Δz={metrics.mean_delta_z:.4f}, Δμ={metrics.mean_delta_mu:.4f}, Δa={metrics.mean_delta_a:.4f}")
    print(f"  corr(Δz, Δa)={metrics.corr_delta_z_delta_a:.4f}, corr(Δμ, Δa)={metrics.corr_delta_mu_delta_a:.4f}")
    if metrics.n_steps == 0:
        print("  No consecutive frames; continuity statistics are unavailable (stored as zeros).")
    save_results(args, trajectories, metrics, perturbation_results)
    if args.save_plots:
        plot_continuity_analysis(trajectories, metrics, args.save_dir, args.exp_name)
        if perturbation_results:
            plot_perturbation_results(perturbation_results, args.save_dir, args.exp_name)


def evaluate(env, policy, args, simulation_app):
    trajectories = run_continuity_rollout(env, policy, args, simulation_app)
    results = run_perturbation_test(policy, trajectories, args)
    run_rollout_divergence_test(env, policy, args, simulation_app, results)
    finish_evaluation(args, trajectories, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pulse_eval.add_rollout_args(parser, first_n_traj=3)
    parser.add_argument("--perturbation_scales", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    parser.add_argument("--n_perturbation_samples_B2a", type=int, default=10)
    parser.add_argument("--n_perturbation_samples_B2b", type=int, default=10)
    parser.add_argument("--rollout_horizon", type=int, default=50)
    parser.add_argument("--from_debug_logs", action="store_true", help="Analyze saved B1 trajectories without Isaac Lab.")
    parser.add_argument("--debug_logs_dir", help="Defaults to <checkpoint_dir>/eval/latent_continuity.")
    args, cli = pulse_eval.parse_args(parser, EvalArgs, offline="--from_debug_logs" in sys.argv)
    if args.from_debug_logs:
        trajectories = load_continuity_from_debug_logs(args.debug_logs_dir or args.save_dir, args.first_n_traj)
        finish_evaluation(args, trajectories, {})
        return
    if args.debug_logs_dir:
        parser.error("--debug_logs_dir requires --from_debug_logs")
    if any(not np.isfinite(s) or s < 0 for s in args.perturbation_scales):
        parser.error("--perturbation_scales must be finite and nonnegative")
    if min(args.n_perturbation_samples_B2a, args.n_perturbation_samples_B2b, args.rollout_horizon) < 1:
        parser.error("Perturbation sample counts and --rollout_horizon must be positive")
    pulse_eval.run_evaluation(args, cli, capture_com_and_failure, evaluate)


if __name__ == "__main__":
    main()
