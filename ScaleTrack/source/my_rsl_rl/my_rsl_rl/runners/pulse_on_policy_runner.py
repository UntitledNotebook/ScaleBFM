from __future__ import annotations

import os
import time
from collections import deque
from contextlib import contextmanager

import torch
from rich.progress import track
from tensordict import TensorDict

from my_rsl_rl.algorithms import Pulse
from my_rsl_rl.env import VecEnv
from my_rsl_rl.modules import ActorCriticHumanoidTransformer, PulsePolicy
from my_rsl_rl.modules.pulse_policy import PulseLatents
from my_rsl_rl.storage import PulseStorage
from my_rsl_rl.utils import store_code_state


class PulseOnPolicyRunner:
    """Collect student rollouts and distill a frozen tracking teacher."""

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device: str = "cpu") -> None:
        self.cfg = train_cfg
        self.alg_cfg = self.cfg["algorithm"]
        self.policy_cfg = self.cfg["policy"]
        self.device = device
        self.env = env

        self.gpu_world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.gpu_global_rank = int(os.getenv("RANK", "0"))
        self.is_distributed = self.gpu_world_size > 1
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]

        obs = self.env.get_observations().to(self.device)
        self.teacher = self._construct_teacher(obs).requires_grad_(False).eval()
        self.alg = self._construct_algorithm(obs)

        self.disable_logs = self.gpu_global_rank != 0
        self.log_dir = log_dir
        self.writer = None
        self.logger_type = self.cfg["logger"]
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        self.git_status_repos = [__file__]

        self.eval_interval = self.cfg["eval_interval"]
        self.eval_metric_keys = self.cfg["eval_metric_keys"]
        self.success_metric_dict = self.cfg["success_metric_dict"]
        self.adaptive_sampling = self.cfg["adaptive_sampling"]
        if self.adaptive_sampling not in ("uniform", "tracking_failure", "kl"):
            raise ValueError("adaptive_sampling must be uniform, tracking_failure or kl.")
        if self.adaptive_sampling == "tracking_failure" and not self.success_metric_dict:
            raise ValueError("tracking_failure sampling requires success_metric_dict thresholds.")

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        self._prepare_logging_writer()
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        obs = self.env.get_observations().to(self.device)
        self.alg.policy.train()
        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, device=self.device)

        if self.log_dir is not None and not self.disable_logs:
            for path in store_code_state(self.log_dir, self.git_status_repos):
                if self.logger_type in ("wandb", "neptune"):
                    self.writer.save_file(path)

        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations
        for it in range(start_iter, tot_iter):
            eval_dict = {}
            eval_test_dict = {}
            log_latents = self.log_dir is not None and (it == 0 or (it + 1) % self.cfg["latent_log_interval"] == 0)
            rollout_latents = []
            start = time.time()
            # Rollout: labels and student actions use the same pre-step state.
            with torch.inference_mode():
                for step in range(self.num_steps_per_env):
                    teacher_actions = self.teacher.act_inference(obs)
                    self.alg.storage.record(step, obs, teacher_actions)
                    actions, latents = self.alg.policy(obs)
                    if log_latents:
                        rollout_latents.append(latents)
                    obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
                    obs, rewards, dones = (obs.to(self.device), rewards.to(self.device), dones.to(self.device))
                    self.alg.storage.dones[step].copy_(dones.reshape(-1))

                    if self.log_dir is not None:
                        cur_reward_sum += rewards
                        cur_episode_length += 1
                        finished = dones.bool()
                        num_finished = int(finished.sum())
                        if num_finished:
                            ep_infos.append((extras["log"], num_finished))
                        rewbuffer.extend(cur_reward_sum[finished].tolist())
                        lenbuffer.extend(cur_episode_length[finished].tolist())
                        cur_reward_sum[finished] = 0
                        cur_episode_length[finished] = 0

                latent_metrics = self._latent_metrics(rollout_latents) if log_latents else {}
            collection_time = time.time() - start
            start = time.time()
            loss_dict = self.alg.update()
            learn_time = time.time() - start
            self.current_learning_iteration = it + 1

            if self.cfg["eval_during_training"] and (it + 1) % self.eval_interval == 0:
                eval_dict = self.evaluate_policy()
                eval_test_dict = self.evaluate_policy(test_set=True)
                obs = self._reset_training_motions()
                cur_reward_sum.zero_()
                cur_episode_length.zero_()

            if self.log_dir is not None:
                self.log(locals())  # All ranks contribute episode metrics.
                if not self.disable_logs and ((it + 1) % self.save_interval == 0 or it + 1 == tot_iter):
                    self.save(os.path.join(self.log_dir, f"model_{it + 1}.pt"))
            ep_infos.clear()

        if self.log_dir is not None and not self.disable_logs:
            self.writer.flush()

    def _latent_metrics(self, rollout: list[PulseLatents]) -> dict[str, float]:
        """Measure latent use on states collected under one set of policy weights."""
        latents = PulseLatents(torch.cat([step.mu_p for step in rollout]), torch.cat([step.delta for step in rollout]))
        values = torch.stack((latents.mu_p, latents.mu_q, latents.delta))
        means = values.mean(dim=1)
        squares = values.square().mean(dim=1)
        norms = values.norm(dim=-1).mean(dim=1)
        kl = self.alg.policy.kl_per_dim(latents).mean(dim=0)
        if self.is_distributed:
            for tensor in (means, squares, norms, kl):
                torch.distributed.all_reduce(tensor)
                tensor /= self.gpu_world_size
        variances = (squares - means.square()).clamp_min(0)
        metrics = {f"Latent/kl_{i:02d}": value for i, value in enumerate(kl.tolist())}
        for name, norm, variance in zip(("prior", "posterior", "residual"), norms.tolist(), variances.tolist()):
            metrics[f"Latent/{name}_norm"] = norm
            for i, value in enumerate(variance):
                metrics[f"Latent/{name}_var_{i:02d}"] = value
        return metrics

    def log(self, locs: dict, width: int = 80, pad: int = 35) -> None:
        collection_size = self.num_steps_per_env * self.env.num_envs * self.gpu_world_size
        self.tot_timesteps += collection_size
        iteration_time = locs["collection_time"] + locs["learn_time"]
        self.tot_time += iteration_time

        # Gather sums and counts so different episode counts do not bias rank averages.
        episode_metrics = {}
        for info, num_finished in locs["ep_infos"]:
            for key, value in info.items():
                tag = key if "/" in key else f"Episode/{key}"
                values = torch.as_tensor(value).float()
                total, count = episode_metrics.get(tag, (0.0, 0))
                episode_metrics[tag] = (total + values.mean().item() * num_finished, count + num_finished)
        for tag, buffer in (("Train/mean_reward", locs["rewbuffer"]), ("Train/mean_episode_length", locs["lenbuffer"])):
            episode_metrics[tag] = (sum(buffer), len(buffer))
        gathered_metrics = [episode_metrics]
        if self.is_distributed:
            gathered_metrics = [None] * self.gpu_world_size
            torch.distributed.all_gather_object(gathered_metrics, episode_metrics)
        if self.disable_logs:
            return

        metrics = {f"Loss/{key}": value for key, value in locs["loss_dict"].items()}
        metrics.update(locs["latent_metrics"])
        metrics.update({f"Eval/{key}": value for key, value in locs["eval_dict"].items()})
        metrics.update({f"Eval_Test/{key}": value for key, value in locs["eval_test_dict"].items()})
        for key in {key for rank_metrics in gathered_metrics for key in rank_metrics}:
            total = sum(rank_metrics.get(key, (0.0, 0))[0] for rank_metrics in gathered_metrics)
            count = sum(rank_metrics.get(key, (0.0, 0))[1] for rank_metrics in gathered_metrics)
            if count:
                metrics[key] = total / count
        fps = int(collection_size / iteration_time)
        metrics.update({
            "Perf/total_fps": fps,
            "Perf/collection_time": locs["collection_time"],
            "Perf/learning_time": locs["learn_time"],
        })
        for key, value in metrics.items():
            self.writer.add_scalar(key, value, self.current_learning_iteration)

        title = f" Learning iteration {self.current_learning_iteration}/{locs['tot_iter']} "
        log_string = f"{'#' * width}\n{title.center(width)}\n\n"
        log_string += f"{'Computation:':>{pad}} {fps} steps/s\n"
        for key, value in locs["loss_dict"].items():
            log_string += f"{key + ':':>{pad}} {value:.6f}\n"
        for key in ("Train/mean_reward", "Train/mean_episode_length"):
            if key in metrics:
                log_string += f"{key + ':':>{pad}} {metrics[key]:.2f}\n"
        log_string += f"{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"
        print(log_string)

    def save(self, path: str) -> None:
        """Save the PULSE student and training state after the scheduler step."""
        saved_dict = {
            "iteration": self.current_learning_iteration,
            "tot_timesteps": self.tot_timesteps,
            "tot_time": self.tot_time,
            "model_state_dict": self.alg.policy.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "scheduler_state_dict": self.alg.scheduler.state_dict(),
            "policy_config": self.alg.policy.policy_config,
            "observation_config": self.env.observation_config,
            "action_config": self.env.action_config,
            "task_name": self.cfg["task_name"],
            "adaptive_sampling": self.adaptive_sampling,
        }
        if self.adaptive_sampling != "uniform":
            motion = self.env.motion
            saved_dict["motion_names"] = motion.motion_names_train
            saved_dict["motion_sampling_prob"] = motion.motion_sampling_prob
        torch.save(saved_dict, path)

    def load(self, path: str) -> None:
        """Restore training state for the next rollout."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["policy_config"] != self.alg.policy.policy_config:
            raise ValueError("Resume with the same PULSE architecture, observation groups and latent_std.")
        if checkpoint["observation_config"] != self.env.observation_config:
            raise ValueError("Resume with the same student observation scales.")
        self.env.validate_action_config(checkpoint["action_config"])
        self.alg.policy.load_state_dict(checkpoint["model_state_dict"])
        self.alg.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.alg.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.current_learning_iteration = checkpoint["iteration"]
        self.tot_timesteps = checkpoint["tot_timesteps"]
        self.tot_time = checkpoint["tot_time"]
        if self.adaptive_sampling != "uniform" and self.adaptive_sampling == checkpoint["adaptive_sampling"]:
            motion = self.env.motion
            if checkpoint["motion_names"] != motion.motion_names_train:
                raise ValueError("Resume adaptive sampling with the same training motion names and order.")
            motion.motion_sampling_prob.copy_(checkpoint["motion_sampling_prob"])
            self._reset_training_motions()

    @torch.inference_mode()
    def _reset_training_motions(self) -> TensorDict:
        motion = self.env.motion
        motion.resample_motions()
        motion.randomize_next_resampling = True
        obs, _ = self.env.reset()
        return obs.to(self.device)

    def add_git_repo_to_log(self, repo_file_path: str) -> None:
        self.git_status_repos.append(repo_file_path)

    def _construct_teacher(self, obs: TensorDict) -> ActorCriticHumanoidTransformer:
        teacher_cfg = self.cfg["teacher"]
        teacher = ActorCriticHumanoidTransformer(
            obs, {"policy": ["policy"], "critic": ["critic"]}, self.env.num_actions, **teacher_cfg["policy"]
        )
        checkpoint = torch.load(teacher_cfg["checkpoint"], map_location="cpu", weights_only=True)
        teacher.load_state_dict(checkpoint["model_state_dict"], strict=True)
        return teacher.to(self.device)

    def _construct_algorithm(self, obs: TensorDict) -> Pulse:
        groups = self.cfg["obs_groups"]
        (proprio_key,) = groups["policy"]
        (task_key,) = groups["target"]
        policy = PulsePolicy(
            proprio_dim=obs[proprio_key].shape[-1],
            task_shape=obs[task_key].shape[1:],
            num_actions=self.env.num_actions,
            obs_groups=groups,
            **self.policy_cfg,
        ).to(self.device)
        storage = PulseStorage(
            self.num_steps_per_env, obs, (proprio_key, task_key), self.env.num_actions, self.device
        )
        return Pulse(
            policy,
            storage,
            schedule_iterations=self.cfg["max_iterations"],
            world_size=self.gpu_world_size,
            **self.alg_cfg,
        )

    def _prepare_logging_writer(self) -> None:
        if self.log_dir is None or self.disable_logs or self.writer is not None:
            return
        if self.logger_type == "tensorboard":
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        elif self.logger_type == "wandb":
            from my_rsl_rl.utils.wandb_utils import WandbSummaryWriter

            self.writer = WandbSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
        elif self.logger_type == "neptune":
            from my_rsl_rl.utils.neptune_utils import NeptuneSummaryWriter

            self.writer = NeptuneSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
        else:
            raise ValueError(f"Unknown logger: {self.logger_type}")
        if self.logger_type in ("wandb", "neptune"):
            self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)

    @torch.inference_mode()
    def evaluate_policy(self, test_set: bool = False) -> dict[str, float]:
        """Evaluate deterministic tracking, then a reference-free prior rollout from the same starts."""
        motion = self.env.motion
        if test_set and not motion.has_test_set:
            return {}
        with self._evaluation_mode(test_set):
            num_motions = motion.num_motion
            motion_range = torch.argsort(motion.time_totals)
            # As in tracking, shard train clips by length and repeat the full test set on each rank.
            if self.is_distributed and not test_set:
                motion_range = motion_range[self.gpu_global_rank::self.gpu_world_size]

            metric_keys = ["kl_total", *self.eval_metric_keys]
            metric_sums = torch.zeros(len(metric_keys), num_motions, device=self.device)
            metric_max = torch.zeros_like(metric_sums)
            metric_counts = torch.zeros_like(metric_sums)
            prior_totals = torch.zeros(4, device=self.device)
            for start in track(
                range(0, len(motion_range), self.env.num_envs),
                description="Evaluating motions...",
            ):
                motion_ids = motion_range[start:start + self.env.num_envs]
                device_motion_ids = motion_ids.to(self.device)
                batch_size = len(motion_ids)
                motion.motion_ids[:batch_size] = motion_ids
                motion.motion_ids[batch_size:] = motion_ids[0]
                lengths = motion.time_totals[motion_ids].to(self.device)
                if self.cfg["eval_max_steps"]:
                    lengths = lengths.clamp(max=self.cfg["eval_max_steps"])
                active = torch.arange(self.env.num_envs, device=self.device) < batch_size
                obs, _ = self.env.reset()

                for step in range(int(lengths.max())):
                    rows = active.nonzero(as_tuple=False).flatten()
                    if rows.numel() == 0:
                        break
                    actions, kl = self._evaluation_actions(obs.to(self.device)[rows])
                    ids = device_motion_ids[rows]
                    metric_sums[0, ids] += kl
                    metric_max[0, ids] = torch.maximum(metric_max[0, ids], kl)
                    metric_counts[0, ids] += 1
                    all_actions = torch.zeros(self.env.num_envs, self.env.num_actions, device=self.env.device)
                    all_actions[rows.to(self.env.device)] = actions.to(self.env.device)
                    obs, _, dones, _ = self.env.step(all_actions)

                    # Done rows already contain the reset episode's observations/metrics.
                    active &= ~dones.to(self.device).bool()
                    rows = active.nonzero(as_tuple=False).flatten()
                    ids = device_motion_ids[rows]
                    for index, key in enumerate(self.eval_metric_keys, start=1):
                        values = motion.metrics[key].to(self.device)[rows]
                        metric_sums[index, ids] += values
                        metric_max[index, ids] = torch.maximum(metric_max[index, ids], values)
                        metric_counts[index, ids] += 1
                    active[:batch_size] &= step + 1 < lengths

                prior_totals += self._evaluate_prior(lengths)

            if self.is_distributed:
                torch.distributed.all_reduce(prior_totals)
                if not test_set:
                    # All ranks need the same training results, including ranks with no clips.
                    torch.distributed.all_reduce(metric_sums)
                    torch.distributed.all_reduce(metric_counts)
                    torch.distributed.all_reduce(metric_max, op=torch.distributed.ReduceOp.MAX)
            metric_means = metric_sums / metric_counts.clamp_min(1)
            if self.is_distributed and test_set:
                # Score each rank's test trial separately before averaging success rates.
                local = torch.stack((metric_means.T, metric_max.T), dim=1)
                num_motions *= self.gpu_world_size
                trials = local.new_empty((num_motions, 2, len(metric_keys)))
                torch.distributed.all_gather_into_tensor(trials, local)
                metric_means, metric_max = trials[:, 0].T, trials[:, 1].T
            metric_dict = {key: metric_means[index].mean().item() for index, key in enumerate(metric_keys)}
            metric_dict["kl_total_max"] = metric_max[0].max().item()
            failures = torch.zeros(num_motions, dtype=torch.bool, device=self.device)
            if self.success_metric_dict:
                for key, threshold in self.success_metric_dict.items():
                    failures |= metric_max[metric_keys.index(key)] > threshold
                success = ~failures
                metric_dict["success_rate"] = success.float().mean().item()
                success_means = metric_means[1:, success].sum(dim=1) / success.sum().clamp_min(1)
                for key, value in zip(self.eval_metric_keys, success_means.tolist()):
                    metric_dict[f"{key}_success"] = value

            steps, low_heights, action_change, pairs = prior_totals.tolist()
            metric_dict["prior_survival_s"] = steps * self.env.action_config["control_dt"] / num_motions
            metric_dict["prior_low_height_rate"] = low_heights / num_motions
            metric_dict["prior_action_step_rms"] = (action_change / max(1, pairs)) ** 0.5
            if not test_set:
                self._update_motion_sampling(motion, failures, metric_means[0])
            return metric_dict

    def _update_motion_sampling(self, motion, failures: torch.Tensor, mean_kl: torch.Tensor) -> None:
        weights = motion.motion_sampling_prob
        if self.adaptive_sampling == "uniform":
            weights.fill_(1.0)
            return
        new_weights = weights.to(self.device)
        if self.gpu_global_rank == 0:
            if self.adaptive_sampling == "tracking_failure":
                # The tracking runner discounts once per 64-step rollout. PULSE uses four steps by default.
                tracking_iterations = self.eval_interval * self.num_steps_per_env / 64
                success_discount = self.cfg["success_discount_coef"] ** tracking_iterations
                new_weights[failures] /= success_discount
                new_weights[~failures] *= success_discount
                new_weights.clamp_(min=0.03, max=1.0)
            else:
                new_weights = 0.03 + 0.97 * mean_kl / mean_kl.max().clamp_min(torch.finfo(mean_kl.dtype).tiny)
        if self.is_distributed:
            torch.distributed.broadcast(new_weights, src=0)
        weights.copy_(new_weights)

    def _evaluation_actions(self, obs: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
        actions, latents = self.alg.policy(obs, deterministic=True)
        return actions, self.alg.policy.kl_per_dim(latents).sum(dim=-1)

    def _evaluate_prior(self, lengths: torch.Tensor) -> torch.Tensor:
        """Measure mean-prior stability without using tracking error as a fall criterion."""
        policy = self.alg.policy
        obs, _ = self.env.reset()
        motion = self.env.motion
        active = torch.arange(self.env.num_envs, device=self.device) < lengths.numel()
        actions = torch.zeros(self.env.num_envs, self.env.num_actions, device=self.device)
        totals = torch.zeros(4, device=self.device)
        for step in range(int(lengths.max())):
            rows = active.nonzero(as_tuple=False).flatten()
            if not rows.numel():
                break
            current = policy.act_prior(obs[policy.proprio_key].to(self.device)[rows])
            if step:
                totals[2] += (current - actions[rows]).square().mean(dim=-1).sum()
                totals[3] += rows.numel()
            actions.zero_()
            actions[rows] = current
            obs, _, dones, _ = self.env.step(actions.to(self.env.device))
            totals[0] += rows.numel()
            # Motion-end resets already expose the next episode's pose.
            active &= ~dones.to(self.device).bool()
            low = motion.robot_anchor_pos_w[:, 2].to(self.device) < self.cfg["prior_height_threshold"]
            totals[1] += (active & low).sum()
            active &= ~low
            active[:lengths.numel()] &= step + 1 < lengths
        return totals

    @contextmanager
    def _evaluation_mode(self, test_set: bool):
        env = self.env.unwrapped
        motion = self.env.motion
        training_ids = motion.motion_ids.clone()
        reset_disturbance = motion.cfg.enable_reset_disturbance
        event_terms = [
            name
            for mode, names in env.event_manager.active_terms.items()
            if mode in ("interval", "reset")
            for name in names
        ]
        flags = []
        for manager, names in (
            (env.termination_manager, env.termination_manager.active_terms),
            (env.event_manager, event_terms),
        ):
            for name in names:
                params = manager.get_term_cfg(name).params
                if "disable_flag" in params:
                    flags.append((params, params["disable_flag"]))
                    params["disable_flag"] = True

        noise = []
        for terms in env.observation_manager._group_obs_term_cfgs.values():
            for term in terms:
                if term.noise is not None:
                    noise.append((term, term.noise))
                    term.noise = None

        self.alg.policy.eval()
        motion.is_evaluating = True
        motion.cfg.enable_reset_disturbance = False
        try:
            if test_set:
                motion.switch_motion_set(True)
            yield
        finally:
            if test_set:
                motion.switch_motion_set(False)
            motion.is_evaluating = False
            motion.motion_ids.copy_(training_ids)
            motion.cfg.enable_reset_disturbance = reset_disturbance
            for params, disabled in flags:
                params["disable_flag"] = disabled
            for term, original in noise:
                term.noise = original
            self.alg.policy.train()
