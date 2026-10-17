#!/usr/bin/env bash

set -euo pipefail

FB_ROOT="${FB_ROOT:-/home/rog-b860i-ubuntu/Documents/robotics/FB-MEBE}"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/home/rog-b860i-ubuntu/Documents/robotics/IsaacLab}"
ISAACLAB_PYTHON="${ISAACLAB_PYTHON:-/home/rog-b860i-ubuntu/miniconda3/envs/env_isaaclab/bin/python}"

KEYWORD="${1:-Isaac-FB}"

if [[ ! -x "${ISAACLAB_PYTHON}" ]]; then
    echo "Error: Isaac Lab Python is not executable: ${ISAACLAB_PYTHON}" >&2
    exit 1
fi
ISAACLAB_SCRIPT="${ISAACLAB_ROOT}/scripts/environments/list_envs.py"
if [[ ! -f "${ISAACLAB_SCRIPT}" ]]; then
    echo "Error: Isaac Lab environment-list script not found: ${ISAACLAB_SCRIPT}" >&2
    exit 1
fi

FB_PYTHONPATH="${FB_ROOT}/source/fb_mebe"
if [[ -n "${PYTHONPATH:-}" ]]; then
    FB_PYTHONPATH="${FB_PYTHONPATH}:${PYTHONPATH}"
fi

cd "${FB_ROOT}"
exec env -u ROS_DISTRO PYTHONUNBUFFERED=1 PYTHONPATH="${FB_PYTHONPATH}" "${ISAACLAB_PYTHON}" \
    "${FB_ROOT}/scripts/isaaclab_plugin_runner.py" \
    "${ISAACLAB_SCRIPT}" \
    --keyword "${KEYWORD}"
