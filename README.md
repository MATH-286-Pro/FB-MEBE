<div align="center">

# FB-MEBE: Maximum Entropy Behavior Exploration

[Website](https://math-286-pro.github.io/FB-MEBE-Web/)&emsp;&emsp;[Paper](https://arxiv.org/abs/2603.25464)

Code for “Maximum Entropy Behavior Exploration for Sim2Real Zero-Shot Reinforcement Learning”.

<img src="docs/FB-Teaser.png" alt="FB-MEBE teaser" width="900" />

</div>

FB-MEBE is an external Isaac Lab project with two independently installable packages:

| Package | Responsibility | Simulator dependency |
| --- | --- | --- |
| `source/fb_agent` | FB/CRL agents, networks, replay buffer, normalizing flow, checkpoint inference | None; CPU PyTorch use is supported |
| `source/fb_mebe` | Unitree Go1/Go2 environments, observations, rewards, randomization, Gym registration | External Isaac Lab / Isaac Sim |

The training scripts connect the agent to the environment. This repository does not contain an Isaac Lab fork or install task symlinks into Isaac Lab.

## Layout

```text
source/
  fb_agent/fb_agent/           # simulator-independent algorithm package
  fb_mebe/fb_mebe/tasks/
    fb_quadruped/
      config/base_env_cfg.py  # shared FB observation/reward contract
      config/go1/             # Go1 asset and trunk-specific settings
      config/go2/             # existing Go2 settings
      mdp/                    # commands, observations and rewards
scripts/
  reinforcement_learning/fb_mod/   # training, playback, Hydra configs, env wrappers
  reinforcement_learning/toolbox/  # task metrics and evaluation helpers
  isaaclab_plugin_runner.py        # execute selected upstream RSL-RL/list scripts
bash/                              # external Isaac Lab launchers
tests/                            # CPU tests and optional simulation smoke check
```

## Environment and installation

Prepare Isaac Lab and its compatible Isaac Sim/PyTorch environment separately. By default the launchers use the sibling `../IsaacLab`, which on this machine is:

```text
/home/rog-b860i-ubuntu/Documents/Project_robotics/IsaacLab
```

The launchers call that checkout's `isaaclab.sh -p` and put its four `isaaclab*` source packages on `PYTHONPATH`. They respect the active Conda/venv. Without an active environment they use `~/miniconda3/envs/env_isaaclab` if present; otherwise Isaac Lab selects its own Python. Explicit overrides are supported:

```bash
export ISAACLAB_ROOT=/home/rog-b860i-ubuntu/Documents/Project_robotics/IsaacLab
# Optional, if no environment is activated:
export ISAACLAB_PYTHON=/home/rog-b860i-ubuntu/miniconda3/envs/env_isaaclab/bin/python

bash bash/install_plugin.sh
```

Installation registers both packages in editable mode with `--no-deps --no-build-isolation`. It leaves the environment's Torch/CUDA/Isaac Sim versions unchanged. The shell launchers also support running directly from the source tree without this install step.

If training dependencies are missing, install the agent's declared dependencies and the orchestration requirements in the prepared environment:

```bash
bash bash/run_python.sh -m pip install -e ./source/fb_agent -r requirements-training.txt
# Optional logging/video:
bash bash/run_python.sh -m pip install wandb moviepy
```

To use only the algorithm in another Python environment:

```bash
python -m pip install -e ./source/fb_agent
```

## Training

Use the main FB training launcher to record training/evaluation videos and log to W&B by default:

```bash
bash bash/train.sh
ROBOT=go2 bash bash/train.sh wandb.entity=YOUR_ENTITY wandb.project=YOUR_PROJECT
VIDEO_EVAL=false NUM_ENVS=64 bash bash/train.sh agent.compile=false
```

This entry point defaults to Go1 and reuses the runtime and overrides below. W&B uses the entity/project in the Hydra config unless overridden; log in to W&B in the training environment before running. Videos are saved in the experiment's `videos_pretrain/` and `videos_eval/` directories. Set `VIDEO_TRAIN=false`, `VIDEO_EVAL=false`, or `USE_WANDB=false` to disable individual features.

To clip the combined gradient of `fb_offdiag + fb_diag` before adding orthogonality and Q gradients, use the optional [FB main gradient clipping](docs/fb-main-gradient-clipping.md) settings. F and B have independent thresholds, disabled by default.

```bash
bash bash/list_env.sh
bash bash/fb_pretrain.sh                         # FB agent + Go1 (default)
ROBOT=go2 bash bash/fb_pretrain.sh               # FB agent + Go2
ALGORITHM=rsl_rl bash bash/fb_pretrain.sh        # upstream PPO + Go1
ROBOT=go2 ALGORITHM=rsl_rl bash bash/fb_pretrain.sh
```

Default task IDs are `Isaac-FB-Flat-Unitree-Go1-v0` and `Isaac-FB-Flat-Unitree-Go2-v0`. Each has `-Play`, `-RSL` and `-RSL-Play` variants. Go1 uses the upstream Go1 asset and actuator model, including `trunk` body selectors for randomization and contact termination.

`NUM_ENVS`, `NUM_TRAIN_STEPS`, `SEED`, `TASK`, `CONFIG_NAME`, `VIDEO_TRAIN`, `VIDEO_EVAL` and `USE_WANDB` override FB defaults. RSL-RL uses `MAX_ITERATIONS`. W&B and video are disabled by default in the shell entry point.

```bash
NUM_ENVS=64 NUM_TRAIN_STEPS=5000 bash bash/fb_pretrain.sh agent.compile=false
USE_WANDB=true bash bash/fb_pretrain.sh wandb.entity=YOUR_ENTITY wandb.project=YOUR_PROJECT
```

Hydra configuration is in `scripts/reinforcement_learning/fb_mod/configs/`. Go1 inherits the FB hyperparameters from the Go2 configuration; robot physics belongs to the environment plugin. Training artifacts remain under `exp_local/`; RSL-RL logs remain under `logs/`.

Other retained scripts can use the same runtime:

```bash
bash bash/run_python.sh scripts/reinforcement_learning/fb_mod/play.py
bash bash/fb_play_xbox.sh
```

Playback and offline experiments require their own checkpoint/data paths in the relevant configs. Historical Direct Go2 task IDs have been removed with the old fork; the manager-based tasks are the maintained entry points.

## Updating Isaac Lab and validating compatibility

Update/install Isaac Lab in the external checkout following that checkout's instructions. There is no FB patch to reapply. The RSL-RL runner reads upstream scripts at launch and inserts task registration in memory after `AppLauncher`; it reports an explicit error if their import layout changes.

This separation does not guarantee compatibility with every future breaking Isaac Lab API change. After an update, run:

```bash
bash bash/run_python.sh -m unittest discover -s tests -v
bash bash/run_python.sh tests/smoke_isaaclab.py --headless --device cpu --config-only
bash bash/run_python.sh tests/smoke_isaaclab.py --headless --device cuda:0
NUM_ENVS=4 NUM_TRAIN_STEPS=4 bash bash/fb_pretrain.sh \
  agent.compile=false train.eval=false train.save_model=false train.replay_buffer_N=8
```

The unit tests exercise CPU learning and checkpoint reload, registration and the script runner. The smoke check additionally needs a working NVIDIA driver, Isaac Sim and accessible robot assets. See [the migration notes](docs/plugin-migration.md) for the scope and validation record.

## Q&A

> The trained FB model exhibits yaw drift during forward locomotion. Can mirrored data mitigate it?
>
> In our experiments, training with mirrored data did not successfully eliminate the drift.

Original copyright headers, [licenses](docs/licenses/) and [contributors](CONTRIBUTORS.md) are retained. Component-specific license notices apply to the retained code.
