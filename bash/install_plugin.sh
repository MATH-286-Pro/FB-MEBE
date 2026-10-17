#!/usr/bin/env bash

source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

# Isaac Lab owns Torch/Sim dependencies. Register only our two editable packages.
exec_isaaclab_python -m pip install --no-deps --no-build-isolation \
    --editable "${FB_ROOT}/source/fb_agent" \
    --editable "${FB_ROOT}/source/fb_mebe" \
    "$@"
