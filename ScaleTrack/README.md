# ScaleTrack

ScaleTrack provides the pretraining pipeline of Behavior Foundation Models for Humanoid Robots.

This guide covers environment setup, motion preparation, training, evaluation, and policy export. Run all commands from the ScaleTrack root unless stated otherwise.

> [!IMPORTANT]
> ScaleTrack provides a foundational implementation for BFM pretraining; however, training efficiency remains an area for further optimization. As the codebase continues to be consolidated and refined, it may still contain errors, unhandled edge cases, or incomplete documentation. If you encounter an issue or unexpected behavior, please feel free to [open an issue](https://github.com/zengweishuai/ScaleBFM/issues).

## 🧭 Table of contents

- [🛠️ 1. Prepare the environment](#️-1-prepare-the-environment)
- [🦾 2. Prepare asset description files](#-2-prepare-asset-description-files)
- [🎯 3. Prepare retargeted motions](#-3-prepare-retargeted-motions)
- [📦 4. Package motions](#-4-package-motions)
- [🚀 5. Train a policy](#-5-train-a-policy)
- [🎮 6. Play a policy](#-6-play-a-policy)
- [📤 7. Export and check a policy](#-7-export-and-check-a-policy)
- [🙏 8. Acknowledgements](#-8-acknowledgements)

## 🛠️ 1. Prepare the environment

### Python

ScaleTrack requires a **Python 3.11** environment.

```bash
git clone https://github.com/zengweishuai/ScaleBFM.git
cd ScaleBFM/ScaleTrack
# Activate your environment with Python 3.11
```

### Isaac Sim

Install Isaac Sim and verify that it launches:

```bash
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com

isaacsim # Add `--headless` on a machine without a display. If the process runs as root, also pass `--allow-root`.
```

### IsaacLab

Install IsaacLab from source. We recommend checking out commit `18c7c58d7a6758b6119401945b881e21c8ec0392` to ensure version alignment with ScaleTrack:

```bash
git clone https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
git checkout 18c7c58d7a6758b6119401945b881e21c8ec0392
./isaaclab.sh -i
```

### Packages

Return to the ScaleTrack root and install the task package and bundled RSL-RL implementation:

```bash
pip install -e source/scaletrack
pip install -e source/my_rsl_rl
```

## 🦾 2. Prepare asset description files

ScaleTrack uses USD robot assets in IsaacLab. The repository provides utilities for converting both MJCF and URDF descriptions to USD.

> [!NOTE]
> The Unitree G1 (29 DoF) assets have already been converted and are ready to use. The bundled MJCF and USD descriptions are located at `source/scaletrack/scaletrack/assets/robots/g1_29dof/g1_29dof.xml` and `source/scaletrack/scaletrack/assets/robots/g1_29dof/g1_29dof.usda`, respectively. You can use them directly without running either conversion utility.

### Convert MJCF to USD

```bash
python scripts/pretrain/description_file/convert_mjcf_to_usd.py \
  /path/to/robot.xml \
  /path/to/output/robot.usda \
  --make-instanceable
```

Optional flags include `--headless`, `--fix-base`, and `--import-sites`.

### Convert URDF to USD

```bash
python scripts/pretrain/description_file/convert_urdf_to_usd.py \
  /path/to/robot.urdf \
  /path/to/output/robot.usda \
  --make-instanceable
```

Optional flags include `--headless`, `--fix-base`, `--merge-joints`, `--self-collision`, and `--replace-cylinders-with-capsules`.

For another robot, place the generated USD file and its dependent meshes in the project assets directory, then update the corresponding robot configuration to reference the new asset.

> [!IMPORTANT]
> After conversion, open the generated USD file in Isaac Sim, right-click the worldBody in the sidebar, deactivate, and ctrl+S to save the modification. This step is required to ensure that the asset loads successfully when referenced in IsaacLab.

## 🎯 3. Prepare retargeted motions

ScaleTrack expects robot trajectories that have already been retargeted to the selected embodiment.

The processing code for retargeted motions is naturally compatible with samples obtained by [ScaleRetarget](https://github.com/zengweishuai/ScaleBFM/tree/main/ScaleRetarget). If you adopt other retargeting methods, please ensure that each sample follows the format below:

Each motion must be stored as one `.pkl` file loadable with `joblib.load`:

```python
import joblib

motion = joblib.load("path/to/motion.pkl")
```

The loaded dictionary must contain:

| Key | Shape/type | Description |
| --- | --- | --- |
| `root_pos` | `(N, 3)` | Root translation |
| `root_rot` | `(N, 4)` | Root quaternion in `(x, y, z, w)` order |
| `dof_pos` | `(N, num_joints)` | Joint positions in radians |
| `fps` | `int` or `float` | Source frame rate |

## 📦 4. Package motions

Motion preparation has two steps:

1. Package retargeted trajectories into processed `.npz` motion files.
2. Create a YAML file that tells the scripts which motions to load.

### Package retargeted motions

The packaging utility searches the input directory recursively, resamples every trajectory to a common frame rate, computes velocities, replays the robot in IsaacLab, and saves one processed `.npz` file per motion.

```bash
python scripts/pretrain/data_process/package_motions.py \
  --data_dir /path/to/retargeted_motions \
  --robot_type g1_29dof \
  --output_dir /path/to/processed_motions \
  --output_fps 50 \
  --num_envs 4096 \
  --headless
```

The most useful options are:

| Option | Default | Purpose |
| --- | --- | --- |
| `--data_dir` | required | Directory containing retargeted motion files |
| `--data_format` | `pkl` | Input filename extension |
| `--output_dir` | `source/scaletrack/data/motions` | Directory for processed `.npz` files |
| `--output_fps` | `50` | Output frame rate |
| `--num_envs` | `4096` | Number of motions processed in parallel |
| `--robot_type` | `g1_29dof` | Robot configuration used for replay |
| `--headless` | disabled | Run without opening the simulator GUI |

Reduce `--num_envs` if GPU memory is limited.

### Create a motion YAML file

The `create_yaml.py` recursively finds processed `.npz` files under the supplied directory and writes one YAML file for loading motions:

```bash
python scripts/pretrain/data_process/create_yaml.py \
  --data_dir /path/to/processed_motions \
  --output_path /path/to/motions.yaml
```

## 🚀 5. Train a policy

> [!NOTE]
> If training runs out of GPU memory (OOM), consider reducing the number of simulator environments, for example by adding `--num_envs 4096`.

### Single GPU

```bash
python scripts/pretrain/rsl_rl/train.py \
  --task G1-BFM-Transformer-Tracking \
  --motion_file source/scaletrack/data/yaml_files/train_motions.yaml \
  --run_name my_run \
  --logger wandb \
  --log_project_name ScaleBFM \
  --headless
```

### Multiple GPUs on one node

Set `GPUS_PER_NODE` to the number of GPUs to use:

```bash
python -m torch.distributed.run \
  --nnodes 1 \
  --nproc_per_node "${GPUS_PER_NODE}" \
  scripts/pretrain/rsl_rl/train.py \
  --task G1-BFM-Transformer-Tracking \
  --motion_file source/scaletrack/data/yaml_files/train_motions.yaml \
  --run_name my_distributed_run \
  --log_project_name ScaleBFM \
  --distributed \
  --headless
```

### Multiple GPUs across multiple nodes

Launch the command below on every node. Set `NUM_NODES` to the total number of nodes, `GPUS_PER_NODE` to the number of processes and GPUs used on each node, and `RANK` to that node's unique zero-based index. All nodes must use the same `MASTER_ADDR` and `MASTER_PORT`.

```bash
python -m torch.distributed.run \
  --nnodes "${NUM_NODES}" \
  --nproc_per_node "${GPUS_PER_NODE}" \
  --node_rank "${RANK}" \
  --master_addr "${MASTER_ADDR}" \
  --master_port "${MASTER_PORT}" \
  scripts/pretrain/rsl_rl/train.py \
  --task G1-BFM-Transformer-Tracking \
  --motion_file source/scaletrack/data/yaml_files/train_motions.yaml \
  --run_name my_distributed_run \
  --log_project_name ScaleBFM \
  --distributed \
  --headless
```

> [!IMPORTANT]
> **Motion loading across ranks**
>
> 1. `torchrun` sets `LOCAL_RANK`, `RANK`, and `WORLD_SIZE` for every process. A process with `LOCAL_RANK=i` runs its simulator and policy on `cuda:i`, while `RANK` uniquely identifies it across all nodes.
> 2. Every rank opens the same YAML file supplied to `--motion_file`, preserving the same motion names, paths, and ordering.
> 3. On each node, only `LOCAL_RANK=0` reads the referenced `.npz` files from disk. It loads them in parallel, concatenates their motion arrays, and writes the complete motion library and its metadata to shared CPU memory.
> 4. All ranks wait at a distributed barrier, then attach to the shared memory on their node. Each node maintains one complete shared-memory copy of the motion library, which is reused by all local ranks.
>
> ```text
>                          ┌─────────────────────┐
>                          │  same motions.yaml  │
>                          └──────────┬──────────┘
>                     ┌───────────────┴───────────────┐
>                     ▼                               ▼
>        ┌─────────────────────────────┐   ┌─────────────────────────────┐
>        │           Node 0            │   │           Node 1            │
>        │                             │   │                             │
>        │        LOCAL_RANK=0         │   │        LOCAL_RANK=0         │
>        │     loads motions once      │   │     loads motions once      │
>        │              │              │   │              │              │
>        │              ▼              │   │              ▼              │
>        │   Shared CPU motion copy    │   │   Shared CPU motion copy    │
>        │              │              │   │              │              │
>        │       ┌──────┴──────┐       │   │       ┌──────┴──────┐       │
>        │       ▼             ▼       │   │       ▼             ▼       │
>        │  local rank 0  ... rank N-1 │   │  local rank 0  ... rank N-1 │
>        │     cuda:0       cuda:N-1   │   │     cuda:0       cuda:N-1   │
>        └─────────────────────────────┘   └─────────────────────────────┘
> ```

> [!NOTE]
> **Optional test motions**
>
> To evaluate on a separate motion set during training, create its YAML file with the same utility and pass the optional `--test_motion_file` argument:
>
> ```bash
> --test_motion_file source/scaletrack/data/yaml_files/test_motions.yaml
> ```

> [!WARNING]
> **Distributed online evaluation treats training and test motions differently**
>
> The training set can be too large to evaluate repeatedly on every rank. To improve efficiency, training motions are sorted by length and divided with `motion_range[RANK::WORLD_SIZE]`. Each training motion is therefore evaluated exactly once across all ranks, while the strided assignment spreads short and long clips more evenly to reduce load imbalance and barrier waits. The training YAML must contain at least `WORLD_SIZE` motions; otherwise, at least one rank receives no motion and evaluation stops with an assertion error.
>
> The test set is handled differently. Every rank evaluates the complete test set, then rank zero combines the per-rank results and averages them. These repeated evaluations provide a more accurate and stable estimate of test performance without requiring an extensive repeated evaluation of the much larger training set.

### Distill a frozen tracker into a residual PULSE policy

Run from `ScaleTrack/` using the Python environment from section 1. The default teacher architecture matches the XL checkpoint described in section 6. For a short end-to-end check, use the example motions and enable one evaluation during training.

```bash
python source/scaletrack/scaletrack/tasks/tracking/scripts/train_pulse.py \
  --teacher_checkpoint logs/rsl_rl/g1_bfm_tracking_exp/humanoid_transformer_xl/model_22200.pt \
  --motion_file source/scaletrack/data/example/example.yaml \
  --run_name pulse_example --num_envs 16 --max_iterations 3 --headless \
  agent.eval_interval=2 agent.eval_max_steps=12 agent.save_interval=2
```

For a full run, select your training YAML and remove the short-run overrides. The [PULSE config](source/scaletrack/scaletrack/tasks/tracking/config/g1_29dof/agents/pulse_cfg.py) defaults to 100,000 iterations of four steps per environment, five epochs and four minibatches of whole environment sequences. For multiple GPUs, launch the same script with `torchrun` and `--distributed`.

The frozen tracker labels each state before the student steps the simulator. The student shares the six `policy_task` frames with the tracker. It scales only the timestamp by 1/32 and applies a shared 253-to-128 ELU layer to each frame. The posterior MLP reads the ordered, flattened frames and 93 proprioceptive features. The prior and decoder need no reference. The decoder emits 29 raw actions in tracker joint order, and Isaac Lab applies the joint scales and default pose once.

The posterior mean is `mu_p + delta`. Both Gaussians use `agent.policy.latent_std=0.3`. Each update minimizes action MSE, mean per-coordinate KL (`0.5 * (delta / latent_std)^2`, weight 0.01), and mean squared changes in the full posterior mean (weight 0.005). The temporal term backpropagates through both frames and excludes resets and timeouts. Keep `agent.num_steps_per_env` at least two while this term is enabled.

TensorBoard reports all three losses, valid frame pairs and per-coordinate latent statistics. Evaluation measures posterior tracking and runs the deterministic prior from the same motion starts. Prior survival is capped by the clip and evaluation horizon. Pelvis height below 0.35 m ends the prior measurement, so deep crouches can shorten it.

Add `--test_motion_file path/to/test.yaml` to evaluate a separate motion set at each `agent.eval_interval`. TensorBoard records training motions under `Eval/` and test motions under `Eval_Test/`. Distributed runs split training motions across ranks and evaluate the full test set on every rank. Only training metrics update the sampling weights. The runner then switches back to training motions and resamples.

Choose a training motion sampler with `--adaptive_sampling`. All ranks share the same weights.

| Mode | Weight after training-set evaluation |
| --- | --- |
| `uniform` (default) | All motions have equal weight. |
| `tracking_failure` | Divide failed motion weights by `d`, multiply successful ones by `d`, then clamp to [0.03, 1]. A motion fails if any configured error exceeds its threshold during the clip. |
| `kl` | Use `0.03 + 0.97 * mean_KL / max_mean_KL`, averaging over frames within each motion. All-zero KL gives equal weights. |

The tracking discount is defined per 64 control steps. PULSE uses `d = success_discount_coef ** (eval_interval * num_steps_per_env / 64)`, about 0.855 at the defaults.

To resume the example after iteration 2, keep the same teacher and add one more training iteration.

```bash
python source/scaletrack/scaletrack/tasks/tracking/scripts/train_pulse.py \
  --teacher_checkpoint logs/rsl_rl/g1_bfm_tracking_exp/humanoid_transformer_xl/model_22200.pt \
  --motion_file source/scaletrack/data/example/example.yaml \
  --resume --load_run pulse_example --checkpoint model_2.pt \
  --run_name pulse_continued --num_envs 16 --max_iterations 1 --headless \
  agent.eval_interval=2 agent.eval_max_steps=12 agent.save_interval=2
```

`--load_run` selects a run under `logs/rsl_rl/<experiment_name>/`. Omit `--checkpoint` to select the latest matching model. `--max_iterations` adds iterations to the saved count. The runner restores the student, AdamW, the cosine scheduler and training counters. The learning rate stays at its minimum after the original schedule ends. The simulator starts new episodes. To restore adaptive weights, pass the same sampling mode and training motions in the same order.

Replay the residual PULSE checkpoint or inspect its latent distributions with the following commands. Both evaluators read the training motion file from `params/env.yaml` unless you supply `--motion_file`. Relative YAML and NPZ paths resolve from `ScaleTrack/`. Use `--no-save_plots` to skip plotting or `--from_debug_logs` on the continuity script to recompute B1 metrics from saved trajectories without starting Isaac Lab.

```bash
run=logs/rsl_rl/g1_bfm_pulse/pulse_example
scripts=source/scaletrack/scaletrack/tasks/tracking/scripts
python "$scripts/play_distillation.py" --checkpoint "$run/model_3.pt" \
  --motion_file source/scaletrack/data/example/example.yaml
python "$scripts/eval/eval_posterior_prior_match.py" --checkpoint "$run" --headless
python "$scripts/eval/eval_latent_continuity.py" --checkpoint "$run" --headless
```

Run the CPU tests with `python -m pytest -q tests/pulse`.

## 🎮 6. Play a policy

Load a saved checkpoint and replay a motion set in simulation:

### General command

```bash
python scripts/pretrain/rsl_rl/play.py \
  --task G1-BFM-Transformer-Tracking \
  --load_run my_run \
  --checkpoint model_1000.pt \
  --motion_file source/scaletrack/data/yaml_files/play_motions.yaml \
  --num_envs 1
```

To record a video, add `--video --video_length 500`; recordings are saved under the loaded run directory.

To select a control mode, add `--mode_index INDEX`. The selected mode is visualized with its corresponding activated links. If not specified, playback defaults to Whole-Body Mode. See the following table for details.


| Mode index | Control mode | # Links | Activated links |
| ---: | --- | ---: | --- |
| `0` | Root Mode | 1 | Pelvis |
| `1` | Bimanual Mode | 2 | Left Hand, Right Hand |
| `2` | Root-and-Hand Mode | 3 | Pelvis, Left Hand, Right Hand |
| `3` | End-Effector Mode | 4 | Left Hand, Right Hand, Left Foot, Right Foot |
| `4` | Root-and-End-Effector Mode | 5 | Pelvis, Left Hand, Right Hand, Left Foot, Right Foot |
| `5` | Upper-Body Mode | 6 | Left Shoulder, Right Shoulder, Left Elbow, Right Elbow, Left Hand, Right Hand |
| `6` | Root-and-Upper-Body Mode | 7 | Pelvis, Left Shoulder, Right Shoulder, Left Elbow, Right Elbow, Left Hand, Right Hand |
| `7` | Whole-Body Mode | 14 | Pelvis, Left Shoulder, Right Shoulder, Left Elbow, Right Elbow, Left Hand, Right Hand, Torso, Left Hip, Right Hip, Left Knee, Right Knee, Left Foot, Right Foot |

To use local rather than global tracking, add `--local_tracking` together with `--mode_index INDEX`. The selected mode must include the configured root/anchor link; otherwise, playback stops with an error. At every step, playback calculates observations using the current reference-motion root position in place of the simulated robot root position. The reference markers are translated to the simulated robot root so the visualized target follows the robot while preserving the reference pose.

> [!NOTE]
> **Pretrained checkpoints**
>
> Download the pretrained checkpoints from [Huggingface](https://huggingface.co/WeishuaiZeng/ScaleBFM/tree/main/checkpoint), then place them under `logs/rsl_rl/g1_bfm_tracking_exp` with the following structure:
>
> ```text
> logs/rsl_rl/g1_bfm_tracking_exp/
> ├── humanoid_transformer_m/
> │   └── model_22200.pt
> └── humanoid_transformer_xl/
>     └── model_22200.pt
> ```
>
> The run directory is passed to `--load_run`, and the checkpoint filename is passed to `--checkpoint`.

### Relatively Small model

```bash
python scripts/pretrain/rsl_rl/play.py \
  --task G1-BFM-Transformer-Tracking \
  --load_run humanoid_transformer_m \
  --checkpoint model_22200.pt \
  --motion_file source/scaletrack/data/example/example.yaml \
  --num_envs 1
```

### Relatively Large model

The XL checkpoint requires policy dimensions that match the architecture used during training:

```bash
python scripts/pretrain/rsl_rl/play.py \
  --task G1-BFM-Transformer-Tracking \
  --load_run humanoid_transformer_xl \
  --checkpoint model_22200.pt \
  --motion_file source/scaletrack/data/example/example.yaml \
  --num_envs 1 \
  agent.policy.embedding_dim=384 \
  agent.policy.num_heads=6 \
  agent.policy.ff_dim=384 \
  agent.policy.num_layers=6
```


## 📤 7. Export and check a policy

> [!NOTE]
> ScaleTrack currently supports exporting only the Humanoid Transformer policy. To export another model architecture, you may follow the same workflow and adapt the policy wrapper and onboard reconstruction to your model.

ScaleTrack provides two export scripts:

- `play_export_check_humanoid_transformer.py` launches Isaac Sim, obtains the robot and policy configuration from the task, exports the TensorRT model and deployment metadata, and checks the exported policy in simulation.
- `play_export_check_humanoid_transformer_onboard.py` recompiles the policy directly on the deployment computer without launching Isaac Sim. This is for the aarch64 robot computer because the TensorRT model compiled on a Linux x86_64 workstation cannot be transferred and executed there directly. The script reconstructs the policy and robot kinematics from a checkpoint, saved mode table, export metadata, and MJCF file.

### Export and check in Isaac Sim


#### General command

```bash
python scripts/pretrain/rsl_rl/play_export_check_humanoid_transformer.py \
  --task G1-BFM-Transformer-Tracking \
  --load_run my_run \
  --checkpoint model_1000.pt \
  --motion_file source/scaletrack/data/example/example.yaml \
  --num_envs 1
```

Add `--headless` to export and run the simulator comparison without opening the Isaac Sim GUI.

The script writes `mode_table.pt`, `<checkpoint>_tensorrt.pt`, and `<checkpoint>_tensorrt_metadata.json` beside the loaded checkpoint under `logs/rsl_rl/<experiment>/<load_run>/`.


#### Export the provided humanoid_transformer_m

```bash
python scripts/pretrain/rsl_rl/play_export_check_humanoid_transformer.py \
  --task G1-BFM-Transformer-Tracking \
  --load_run humanoid_transformer_m \
  --checkpoint model_22200.pt \
  --motion_file source/scaletrack/data/example/example.yaml \
  --num_envs 1
```

#### Export the provided humanoid_transformer_xl

```bash
python scripts/pretrain/rsl_rl/play_export_check_humanoid_transformer.py \
  --task G1-BFM-Transformer-Tracking \
  --load_run humanoid_transformer_xl \
  --checkpoint model_22200.pt \
  --motion_file source/scaletrack/data/example/example.yaml \
  --num_envs 1 \
  agent.policy.embedding_dim=384 \
  agent.policy.num_heads=6 \
  agent.policy.ff_dim=384 \
  agent.policy.num_layers=6
```

> [!NOTE]
> If deployment runs on the same Linux system and CUDA device used for compilation, the exported model can be used directly without recompilation.

### Recompile onboard for aarch64

TensorRT artifacts are platform-specific. Do not copy the `<checkpoint>_tensorrt.pt` file compiled on the Linux x86_64 workstation to the aarch64 robot computer. Instead:

1. Generate `mode_table.pt` with `play_export_check_humanoid_transformer.py` on the workstation.
2. Transfer the original PyTorch checkpoint, `mode_table.pt`, `<checkpoint>_tensorrt_metadata.json`, and the robot MJCF file to the aarch64 computer.
3. Run `play_export_check_humanoid_transformer_onboard.py` on the aarch64 computer to compile a new TensorRT model against its local CUDA, TensorRT, PyTorch, and Torch-TensorRT installation.

```bash
python scripts/pretrain/rsl_rl/play_export_check_humanoid_transformer_onboard.py \
  --checkpoint path/to/checkpoint.pt \
  --mode_table path/to/mode_table.pt \
  --metadata path/to/checkpoint_tensorrt_metadata.json \
  --xml_path path/to/robot.xml
```

The onboard script writes the compiled model next to the supplied checkpoint. The metadata supplies the policy dimensions, transformer architecture, observation layout, joint defaults, action scales, future offsets, selected bodies, and joint ordering, allowing both provided model sizes to be reconstructed without hard-coded model or G1 configuration values. The resulting artifact is compiled for the onboard platform.

## 🙏 8. Acknowledgements

ScaleTrack is built on [Isaac Sim](https://developer.nvidia.com/isaac/sim), [IsaacLab](https://github.com/isaac-sim/IsaacLab), [RSL-RL](https://github.com/leggedrobotics/rsl_rl), and [whole_body_tracking](https://github.com/HybridRobotics/whole_body_tracking). We thank their authors and contributors for their open-source work.
