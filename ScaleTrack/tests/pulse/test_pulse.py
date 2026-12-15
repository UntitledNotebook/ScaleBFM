"""CPU regression tests for residual PULSE. No Isaac Sim startup or motion dataset required."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict
from torch.distributions import Normal, kl_divergence

from my_rsl_rl.algorithms import Pulse
from my_rsl_rl.algorithms.pulse import temporal_loss
from my_rsl_rl.modules import PulsePolicy, load_pulse_policy
from my_rsl_rl.runners import PulseOnPolicyRunner
from my_rsl_rl.storage import PulseStorage


GROUPS = {"policy": ["student_proprio"], "target": ["policy_task"]}
ALGORITHM = dict(
    num_learning_epochs=2,
    num_mini_batches=2,
    learning_rate=5e-4,
    min_learning_rate=1e-6,
    weight_decay=0.01,
    max_grad_norm=1.0,
    kl_weight=0.01,
    temporal_weight=0.005,
)
RUNNER = dict(
    task_name="G1-BFM-Distillation-Tracking", num_steps_per_env=4, max_iterations=4, save_interval=1,
    obs_groups=GROUPS, policy={}, algorithm=ALGORITHM, logger="tensorboard", eval_during_training=False,
    eval_interval=2500, eval_max_steps=1000, eval_metric_keys=["error"], success_metric_dict={"error": 0.5},
    prior_height_threshold=0.35, success_discount_coef=0.999, adaptive_sampling="uniform",
)


@pytest.fixture
def policy():
    torch.manual_seed(42)
    return PulsePolicy(93, [6, 253], 29, GROUPS)


def observations(n=4):
    task = torch.randn(n, 6, 253)
    task[..., -1] = torch.tensor([0, 1, 2, 3, 4, 32])
    return TensorDict({"policy_task": task, "student_proprio": torch.randn(n, 93)}, batch_size=[n])


def test_frame_order_and_shared_encoder_leave_tracker_input_unchanged(policy):
    obs = observations()
    original = obs["policy_task"].clone()
    latents = policy.encode(obs)
    torch.testing.assert_close(obs["policy_task"], original)
    original[..., -1] /= 32
    encoded = torch.cat([policy.frame_encoder(frame) for frame in original.unbind(dim=1)], dim=-1)
    assert encoded.shape == (4, 768)
    assert policy.posterior[0].in_features == 861
    torch.testing.assert_close(latents.delta, policy.posterior(torch.cat((obs["student_proprio"], encoded), dim=-1)))
    obs["policy_task"].zero_()
    changed = policy.encode(obs)
    torch.testing.assert_close(changed.mu_p, latents.mu_p)
    assert not torch.allclose(changed.delta, latents.delta)


def test_residual_sampling_and_conditional_kl(policy):
    obs = observations()
    proprio = obs["student_proprio"]
    torch.manual_seed(123)
    action, latents = policy(obs)
    torch.manual_seed(123)
    prior_sample = policy.prior(proprio) + 0.3 * torch.randn(4, 32)
    torch.testing.assert_close(action, policy.decoder(prior_sample + latents.delta, proprio))
    assert action.shape == (4, 29)
    mu_q, mu_p = latents.mu_q, latents.mu_p
    torch.testing.assert_close(mu_q, mu_p + latents.delta)
    exact = kl_divergence(Normal(mu_q, 0.3), Normal(mu_p, 0.3))
    torch.testing.assert_close(policy.kl_per_dim(latents), exact)
    torch.testing.assert_close(policy.act_inference(obs), policy.decoder(mu_q, proprio))
    torch.testing.assert_close(policy.act_prior(proprio), policy.decoder(mu_p, proprio))


def test_action_trains_prior_but_kl_only_penalizes_residual(policy):
    actions, latents = policy(observations())
    policy.kl_per_dim(latents).mean().backward(retain_graph=True)
    assert all(p.grad is None for module in (policy.prior, policy.decoder) for p in module.parameters())
    assert policy.posterior[0].weight.grad.norm() > 0
    policy.zero_grad(set_to_none=True)
    actions.square().mean().backward()
    for module in (policy.prior, policy.frame_encoder, policy.posterior, policy.decoder):
        assert all(p.grad.norm() > 0 for p in module.parameters())


def test_temporal_squared_distance_both_gradients_and_reset_mask():
    means = torch.tensor([[[0.0, 1.0]], [[2.0, 5.0]], [[20.0, -30.0]]], requires_grad=True)
    valid = torch.tensor([[True], [False]])
    loss = temporal_loss(means, valid)
    assert loss.item() == 10.0
    loss.backward()
    torch.testing.assert_close(means.grad, torch.tensor([[[-2.0, -4.0]], [[2.0, 4.0]], [[0.0, 0.0]]]))
    assert temporal_loss(means, torch.zeros_like(valid)).item() == 0.0


def test_storage_preserves_environment_sequences_and_teacher_labels():
    obs = observations(5)
    storage = PulseStorage(4, obs, ("student_proprio", "policy_task"), 29, "cpu")
    for t in range(4):
        ids = t * 10 + torch.arange(5)
        obs["student_proprio"][:, 0] = ids
        storage.record(t, obs, ids[:, None].expand(-1, 29))
        storage.dones[t] = torch.arange(5) == t
    obs.zero_()
    seen = []
    for batch, labels, valid in storage.batches(4):
        seq = batch["student_proprio"][..., 0]
        torch.testing.assert_close(seq, labels[..., 0])
        assert (seq.diff(dim=0) == 10).all()
        torch.testing.assert_close(valid, seq[0] != torch.arange(3)[:, None])
        seen.extend(seq[0].tolist())
    assert sorted(seen) == list(range(5))


def test_temporal_loss_requires_pairs(policy):
    storage = PulseStorage(1, observations(), ("student_proprio", "policy_task"), 29, "cpu")
    with pytest.raises(ValueError, match="at least two"):
        Pulse(policy, storage, schedule_iterations=1, **ALGORITHM)


def test_runner_collects_student_actions_and_roundtrips_checkpoint(monkeypatch, tmp_path):
    class Env:
        num_envs = 4
        num_actions = 29
        device = "cpu"
        action_config = {}
        observation_config = {}

        def __init__(self):
            self.obs = observations()
            self.executed = []

        def get_observations(self):
            return self.obs

        def validate_action_config(self, config):
            assert config == self.action_config

        def step(self, action):
            self.executed.append(action.clone())
            self.obs["student_proprio"][:, :29] = action
            return self.obs, torch.zeros(4), torch.tensor([True, False, False, False]), {}

    class Teacher(torch.nn.Module):
        def act_inference(self, obs):
            return 1.0 + obs["student_proprio"][:, :29]

    env = Env()
    teacher = Teacher()
    monkeypatch.setattr(PulseOnPolicyRunner, "_construct_teacher", lambda self, obs: teacher)
    runner = PulseOnPolicyRunner(env, RUNNER)
    initial = env.obs["student_proprio"][:, :29].clone()
    prior_before = runner.alg.policy.prior[0].weight.detach().clone()
    runner.learn(1)
    storage = runner.alg.storage
    assert len(env.executed) == 4 and not teacher.training
    expected = torch.stack([initial, *env.executed[:-1]])
    torch.testing.assert_close(storage.teacher_actions, expected + 1.0)
    torch.testing.assert_close(storage.observations["student_proprio"][..., :29], expected)
    assert not torch.equal(prior_before, runner.alg.policy.prior[0].weight)
    path = tmp_path / "model_1.pt"
    runner.save(str(path))
    checkpoint = torch.load(path, weights_only=True)
    assert checkpoint["adaptive_sampling"] == "uniform"
    restored = load_pulse_policy(checkpoint)
    actions, kl = runner._evaluation_actions(env.obs)
    torch.testing.assert_close(actions, restored.act_inference(env.obs))
    torch.testing.assert_close(kl, restored.kl_per_dim(restored.encode(env.obs)).sum(-1))

    # Use the same observations and randomness to compare the next update to uninterrupted training.
    resumed = PulseOnPolicyRunner(Env(), dict(RUNNER, max_iterations=1))
    resumed.load(str(path))
    assert resumed.current_learning_iteration == 1
    assert resumed.alg.scheduler.state_dict() == runner.alg.scheduler.state_dict()
    torch.testing.assert_close(resumed.alg.optimizer.state_dict(), runner.alg.optimizer.state_dict())
    resumed.env.obs = env.obs.clone()
    for run in (runner, resumed):
        torch.manual_seed(7)
        run.learn(1)
        assert run.current_learning_iteration == 2
    torch.testing.assert_close(resumed.alg.policy.state_dict(), runner.alg.policy.state_dict(), rtol=0, atol=0)
    assert resumed.alg.scheduler.get_last_lr() == runner.alg.scheduler.get_last_lr()

    metrics = runner.alg.update()
    assert metrics["valid_pairs"] == 9
    assert min(metrics[k] for k in ("action_loss", "kl_loss", "temporal_loss")) > 0
    expected_loss = metrics["action_loss"] + 0.01 * metrics["kl_loss"] + 0.005 * metrics["temporal_loss"]
    assert metrics["total_loss"] == pytest.approx(expected_loss)
    resumed.learn(2)
    assert resumed.current_learning_iteration == resumed.alg.scheduler.T_max == 4
    end_path = tmp_path / "model_4.pt"
    resumed.save(str(end_path))
    extended = PulseOnPolicyRunner(Env(), dict(RUNNER, max_iterations=2))
    extended.load(str(end_path))
    extended.learn(2)
    assert extended.current_learning_iteration == 6
    assert extended.alg.optimizer.param_groups[0]["lr"] == ALGORITHM["min_learning_rate"]


class MotionEnv:
    """Small CPU motion command and environment with unequal clip lengths and a separate test set."""

    num_envs = 2
    num_actions = 29
    device = "cpu"
    action_config = {"control_dt": 0.02}
    observation_config = {}
    has_test_set = True
    test_error = 0.9

    def __init__(self):
        self.unwrapped = self
        self.motion = self
        self.terms = {"time_out": {"disable_flag": False}, "motion_time_out": {}, "push_robot": {"disable_flag": True}}
        self.termination_manager = SimpleNamespace(
            active_terms=["time_out", "motion_time_out"], get_term_cfg=self.get_term_cfg,
        )
        self.event_manager = SimpleNamespace(active_terms={"interval": ["push_robot"]}, get_term_cfg=self.get_term_cfg)
        self.noisy_term = SimpleNamespace(noise="noise")
        self.observation_manager = SimpleNamespace(_group_obs_term_cfgs={"policy": [self.noisy_term]})
        self.cfg = SimpleNamespace(enable_reset_disturbance=True)
        self.motion_names = self.motion_names_train = ["a", "b", "c"]
        self.motion_ids = torch.tensor([2, 1])
        self.motion_sampling_prob = torch.tensor([0.5, 0.5, 0.03])
        self.robot_anchor_pos_w = torch.ones(2, 3)
        self.switch_motion_set(False)

    def get_term_cfg(self, name):
        return SimpleNamespace(params=self.terms[name])

    def switch_motion_set(self, train_to_test):
        self.time_totals = torch.tensor([2]) if train_to_test else torch.tensor([3, 1, 2])
        self.errors = torch.tensor([self.test_error]) if train_to_test else torch.tensor([0.2, 0.7, 0.4])
        self.num_motion = len(self.time_totals)

    def resample_motions(self):
        self.resampled_weights = self.motion_sampling_prob.clone()

    def validate_action_config(self, config):
        assert config == self.action_config

    def get_observations(self):
        obs = observations(self.num_envs)
        obs["student_proprio"][:, 0] = self.motion_ids
        return obs

    def reset(self):
        return self.get_observations(), {}

    def step(self, action):
        self.metrics = {"error": self.errors[self.motion_ids]}
        return self.get_observations(), None, torch.zeros(2, dtype=torch.bool), {}


class EvalRunner(PulseOnPolicyRunner):
    def __init__(self, mode):
        super().__init__(MotionEnv(), dict(RUNNER, adaptive_sampling=mode))

    def _construct_teacher(self, obs):
        return torch.nn.Identity()

    def _evaluation_actions(self, obs):
        ids = obs["student_proprio"][:, 0]
        return torch.zeros(len(ids), 29), ids + 1


@pytest.mark.parametrize("mode", ["uniform", "tracking_failure", "kl"])
def test_training_weights_and_independent_test_set(mode, tmp_path):
    runner = EvalRunner(mode)
    env = runner.env
    train = runner.evaluate_policy()
    assert train["success_rate"] == pytest.approx(2 / 3)
    assert train["kl_total"] == pytest.approx(2)
    discount = 0.999 ** (2500 * 4 / 64)
    expected = {
        "uniform": torch.ones(3),
        "tracking_failure": torch.tensor([0.5 * discount, 0.5 / discount, 0.03]),
        "kl": 0.03 + 0.97 * torch.tensor([1, 2, 3]) / 3,
    }[mode]
    torch.testing.assert_close(env.motion_sampling_prob, expected)
    test = runner.evaluate_policy(test_set=True)
    assert test["success_rate"] == 0 and test["kl_total"] == 1
    assert env.num_motion == 3 and env.motion_ids.tolist() == [2, 1]
    assert not env.is_evaluating and env.cfg.enable_reset_disturbance
    torch.testing.assert_close(env.motion_sampling_prob, expected)
    env.has_test_set = False
    assert runner.evaluate_policy(test_set=True) == {}

    if mode != "uniform":
        path = tmp_path / "adaptive.pt"
        runner.save(str(path))
        restored = EvalRunner(mode)
        restored.load(str(path))
        torch.testing.assert_close(restored.env.resampled_weights, expected)
        restored.env.motion_names_train.reverse()
        with pytest.raises(ValueError, match="motion names and order"):
            restored.load(str(path))


def test_restore_training_set_after_test_error(monkeypatch):
    runner = EvalRunner("kl")

    def fail(obs):
        assert runner.env.terms["time_out"]["disable_flag"]
        assert runner.env.noisy_term.noise is None
        raise RuntimeError("interrupted")

    monkeypatch.setattr(runner, "_evaluation_actions", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        runner.evaluate_policy(test_set=True)
    assert runner.env.num_motion == 3 and runner.env.motion_ids.tolist() == [2, 1]
    assert not runner.env.is_evaluating and runner.alg.policy.training
    assert not runner.env.terms["time_out"]["disable_flag"]
    assert runner.env.terms["push_robot"]["disable_flag"]
    assert runner.env.noisy_term.noise == "noise"


def test_pulse_evaluators_use_shared_variance_and_aligned_frames(policy, monkeypatch, tmp_path):
    scripts = Path(__file__).resolve().parents[2] / "source/scaletrack/scaletrack/tasks/tracking/scripts"
    monkeypatch.syspath_prepend(str(scripts))
    from eval import eval_latent_continuity as continuity, eval_posterior_prior_match as matching

    env = MotionEnv()
    app = SimpleNamespace(is_running=lambda: True)
    checkpoint = str(tmp_path / "model_1.pt")
    args = matching.EvalArgs(checkpoint, save_plots=False)
    clips = matching.collect_latent_data(env, policy, args, app)
    metrics = matching.compute_distribution_metrics(clips, args.active_unit_thresholds)
    mu_q = torch.cat([torch.from_numpy(t.posterior_mu) for t in clips])
    mu_p = torch.cat([torch.from_numpy(t.prior_mu) for t in clips])
    prior = Normal(mu_p, policy.latent_std)
    nll = -prior.log_prob(mu_q).sum(-1)
    d2 = ((mu_q - mu_p) / policy.latent_std).square().sum(-1)
    assert metrics.prior_nll_mean == pytest.approx(nll.mean().item(), abs=1e-5)
    assert metrics.mahal_dist_p95 == pytest.approx(d2.quantile(0.95).item())

    args = continuity.EvalArgs(checkpoint, save_plots=False)
    traces = continuity.run_continuity_rollout(env, policy, args, app)
    metrics = continuity.ContinuityMetrics.from_trajectories(traces)
    assert metrics.n_steps == 3  # Clips with 3, 1 and 2 frames.
    continuity.save_results(args, traces, metrics, {})
    saved = continuity.load_continuity_from_debug_logs(args.save_dir)
    assert continuity.ContinuityMetrics.from_trajectories(saved) == metrics
