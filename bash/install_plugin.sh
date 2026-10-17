#!/usr/bin/env bash

set -euo pipefail

FB_ROOT="${FB_ROOT:-/home/rog-b860i-ubuntu/Documents/robotics/FB-MEBE}"
ISAACLAB_PYTHON="${ISAACLAB_PYTHON:-/home/rog-b860i-ubuntu/miniconda3/envs/env_isaaclab/bin/python}"

if [[ ! -x "${ISAACLAB_PYTHON}" ]]; then
    echo "Error: Isaac Lab Python is not executable: ${ISAACLAB_PYTHON}" >&2
    exit 1
fi

exec env -u ROS_DISTRO "${ISAACLAB_PYTHON}" -m pip install \
    --no-deps \
    --no-build-isolation \
    --editable "${FB_ROOT}/source/fb_mebe" \
    "$@"
