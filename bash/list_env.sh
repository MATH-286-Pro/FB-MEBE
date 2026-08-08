#!/usr/bin/env bash

# set -euo pipefail

FB_ROOT="${FB_ROOT:-/home/rog-b860i-ubuntu/Documents/robotics/FB-MEBE}"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/home/rog-b860i-ubuntu/Documents/robotics/IsaacLab}"
ISAACLAB_PYTHON="${ISAACLAB_PYTHON:-/home/rog-b860i-ubuntu/miniconda3/envs/env_isaaclab/bin/python}"

TASK_SOURCE="${FB_ROOT}/source/isaaclab_tasks/isaaclab_tasks/tasks"
TASK_LINK="${ISAACLAB_ROOT}/source/isaaclab_tasks/isaaclab_tasks/tasks"
KEYWORD="${1:-Isaac-FB}"

if [[ -L "${TASK_LINK}" ]]; then
    if [[ "$(readlink -f "${TASK_LINK}")" != "$(readlink -f "${TASK_SOURCE}")" ]]; then
        echo "Error: ${TASK_LINK} points to another task directory." >&2
        exit 1
    fi
elif [[ -e "${TASK_LINK}" ]]; then
    echo "Error: ${TASK_LINK} already exists and is not the expected symbolic link." >&2
    exit 1
else
    ln -s "${TASK_SOURCE}" "${TASK_LINK}"
fi

cd "${ISAACLAB_ROOT}"
exec env -u ROS_DISTRO "${ISAACLAB_PYTHON}" \
    scripts/environments/list_envs.py \
    --keyword "${KEYWORD}"
