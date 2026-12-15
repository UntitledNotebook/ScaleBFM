from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg


@configclass
class DistillationObservationCfg:
    gyro_scale: float = 0.05
    joint_velocity_scale: float = 0.05


@configclass
class DistillationTeacherCfg:
    checkpoint: str = ""
    policy: dict = {
        "embedding_dim": 384,
        "num_heads": 6,
        "ff_dim": 384,
        "num_layers": 6,
        "use_transformer_critic": True,
        "task_embedder_hidden_dims": [],
        "activation": "elu",
        "init_noise_std": 0.8,
        "state_dependent_std": False,
    }


@configclass
class G1PulseRunnerCfg(RslRlBaseRunnerCfg):
    class_name: str = "PulseOnPolicyRunner"
    task_name: str = "G1-BFM-Distillation-Tracking"
    # Preserve the previous 400k control steps per environment and 10k-step save interval.
    num_steps_per_env: int = 4
    max_iterations: int = 100000
    save_interval: int = 2500
    eval_during_training: bool = True
    latent_log_interval: int = 100
    adaptive_sampling: str = "uniform"
    success_discount_coef: float = 0.999  # Per 64 control steps, matching the tracking runner.
    eval_interval: int = 2500
    prior_height_threshold: float = 0.35
    eval_max_steps: int = 1000
    eval_metric_keys: list[str] = [
        "error_anchor_height", "error_anchor_rot", "error_anchor_pos",
        "error_anchor_lin_vel", "error_anchor_ang_vel", "error_body_pos_g",
        "error_body_pos", "error_body_pos_relative", "error_body_rot", "error_body_rot_relative",
        "error_joint_pos", "error_joint_vel",
    ]
    success_metric_dict: dict = {"error_body_pos_g": 0.5}
    experiment_name: str = "g1_bfm_pulse"
    run_name: str = "debug"
    wandb_project: str = "ScaleBFM"
    neptune_project: str = "ScaleBFM"
    empirical_normalization: bool = False
    obs_groups: dict = {
        "policy": ["student_proprio"],
        "target": ["policy_task"],
    }
    observation: DistillationObservationCfg = DistillationObservationCfg()
    teacher: DistillationTeacherCfg = DistillationTeacherCfg()
    policy: dict = {
        "hidden_dim": 256,
        "latent_dim": 32,
        "frame_dim": 128,
        "latent_std": 0.3,
    }
    algorithm: dict = {
        "num_learning_epochs": 5,
        "num_mini_batches": 4,
        "learning_rate": 5.0e-4,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "kl_weight": 0.01,
        "temporal_weight": 0.005,
        "min_learning_rate": 1.0e-6,
    }
