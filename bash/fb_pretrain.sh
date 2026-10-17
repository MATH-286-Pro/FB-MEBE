#!/usr/bin/env bash

set -euo pipefail

FB_ROOT="${FB_ROOT:-/home/rog-b860i-ubuntu/Documents/robotics/FB-MEBE}"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/home/rog-b860i-ubuntu/Documents/robotics/IsaacLab}"
ISAACLAB_PYTHON="${ISAACLAB_PYTHON:-/home/rog-b860i-ubuntu/miniconda3/envs/env_isaaclab/bin/python}"

ALGORITHM="${ALGORITHM:-fb_mod}"
NUM_ENVS="${NUM_ENVS:-1024}"
MAX_ITERATIONS="${MAX_ITERATIONS:-300}"
NUM_TRAIN_STEPS="${NUM_TRAIN_STEPS:-150000}"
SEED="${SEED:-42}"
CONFIG_NAME="${CONFIG_NAME:-Isaaclab_pretrain_config_go2}"
VIDEO_TRAIN="${VIDEO_TRAIN:-false}"
VIDEO_EVAL="${VIDEO_EVAL:-false}"
USE_WANDB="${USE_WANDB:-false}"

if [[ ! -x "${ISAACLAB_PYTHON}" ]]; then
    echo "Error: Isaac Lab Python is not executable: ${ISAACLAB_PYTHON}" >&2
    exit 1
fi

FB_PYTHONPATH="${FB_ROOT}/source/fb_mebe"
if [[ -n "${PYTHONPATH:-}" ]]; then
    FB_PYTHONPATH="${FB_PYTHONPATH}:${PYTHONPATH}"
fi

cd "${FB_ROOT}"
case "${ALGORITHM}" in
    fb_mod)
        TASK="${TASK:-Isaac-FB-Flat-Unitree-Go2-v0}"
        exec env -u ROS_DISTRO PYTHONUNBUFFERED=1 PYTHONPATH="${FB_PYTHONPATH}" "${ISAACLAB_PYTHON}" \
            "${FB_ROOT}/scripts/reinforcement_learning/fb_mod/pretrain.py" \
            --config-name="${CONFIG_NAME}" \
            "env.task=${TASK}" \
            "env.num_envs=${NUM_ENVS}" \
            "env.seed=${SEED}" \
            "env.video_train=${VIDEO_TRAIN}" \
            "env.video_eval=${VIDEO_EVAL}" \
            "wandb.use_wandb=${USE_WANDB}" \
            "train.num_train_steps=${NUM_TRAIN_STEPS}" \
            "$@"
        ;;
    rsl_rl)
        TASK="${TASK:-Isaac-FB-Flat-Unitree-Go2-RSL-v0}"
        ISAACLAB_SCRIPT="${ISAACLAB_ROOT}/scripts/reinforcement_learning/rsl_rl/train.py"
        if [[ ! -f "${ISAACLAB_SCRIPT}" ]]; then
            echo "Error: Isaac Lab RSL-RL script not found: ${ISAACLAB_SCRIPT}" >&2
            exit 1
        fi
        exec env -u ROS_DISTRO PYTHONUNBUFFERED=1 PYTHONPATH="${FB_PYTHONPATH}" "${ISAACLAB_PYTHON}" \
            "${FB_ROOT}/scripts/isaaclab_plugin_runner.py" \
            "${ISAACLAB_SCRIPT}" \
            --task "${TASK}" \
            --num_envs "${NUM_ENVS}" \
            --max_iterations "${MAX_ITERATIONS}" \
            --seed "${SEED}" \
            --headless \
            "$@"
        ;;
    *)
        echo "Error: ALGORITHM must be 'fb_mod' or 'rsl_rl' (received '${ALGORITHM}')." >&2
        exit 2
        ;;
esac
