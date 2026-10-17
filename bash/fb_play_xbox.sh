#!/usr/bin/env bash

source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
exec_isaaclab_python "${FB_ROOT}/scripts/reinforcement_learning/fb_mod/play_xbox.py" "$@"
