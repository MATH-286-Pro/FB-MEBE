#!/usr/bin/env bash

set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

ALGORITHM="${ALGORITHM:-fb_mod}"
NUM_ENVS="${NUM_ENVS:-1024}"
MAX_ITERATIONS="${MAX_ITERATIONS:-300}"
NUM_TRAIN_STEPS="${NUM_TRAIN_STEPS:-150000}"
SEED="${SEED:-42}"
ROBOT="${ROBOT:-go1}"
case "${ROBOT}" in
    go1) ROBOT_NAME="Go1" ;;
    go2) ROBOT_NAME="Go2" ;;
    *) echo "Error: ROBOT must be 'go1' or 'go2'." >&2; exit 2 ;;
esac
CONFIG_NAME="${CONFIG_NAME:-Isaaclab_pretrain_config_${ROBOT}}"
VIDEO_TRAIN="${VIDEO_TRAIN:-false}"
VIDEO_EVAL="${VIDEO_EVAL:-false}"
USE_WANDB="${USE_WANDB:-false}"

case "${ALGORITHM}" in
    fb_mod)
        TASK="${TASK:-Isaac-FB-Flat-Unitree-${ROBOT_NAME}-v0}"
        exec_isaaclab_python \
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
        TASK="${TASK:-Isaac-FB-Flat-Unitree-${ROBOT_NAME}-RSL-v0}"
        ISAACLAB_SCRIPT="${ISAACLAB_ROOT}/scripts/reinforcement_learning/rsl_rl/train.py"
        if [[ ! -f "${ISAACLAB_SCRIPT}" ]]; then
            echo "Error: Isaac Lab RSL-RL script not found: ${ISAACLAB_SCRIPT}" >&2
            exit 1
        fi
        exec_isaaclab_python \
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
