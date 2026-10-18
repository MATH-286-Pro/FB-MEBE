#!/usr/bin/env bash
# Train the FB agent with video recording and W&B enabled by default.
# Usage: bash bash/train.sh [Hydra overrides...]
# Example: ROBOT=go2 bash bash/train.sh wandb.entity=my-team wandb.project=FB-MEBE

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# These switches are consumed by the FB launcher, not the upstream PPO runner.
if [[ "${ALGORITHM:-fb_mod}" != "fb_mod" ]]; then
    echo "Error: train.sh trains fb_mod. For PPO, use bash/fb_pretrain.sh with ALGORITHM=rsl_rl." >&2
    exit 2
fi

export ALGORITHM=fb_mod
export VIDEO_TRAIN="${VIDEO_TRAIN:-true}"
export VIDEO_EVAL="${VIDEO_EVAL:-true}"
export USE_WANDB="${USE_WANDB:-true}"

# Forward overrides last so explicit command-line settings take precedence.
exec bash "${SCRIPT_DIR}/fb_pretrain.sh" "$@"
