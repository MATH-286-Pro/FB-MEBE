#!/usr/bin/env bash

source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

exec_isaaclab_python \
    "${FB_ROOT}/scripts/isaaclab_plugin_runner.py" \
    "${ISAACLAB_ROOT}/scripts/environments/list_envs.py" \
    --keyword "${1:-Isaac-FB}"
