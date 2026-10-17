#!/usr/bin/env bash
# Shared source-checkout launcher. No files are installed into Isaac Lab.

set -euo pipefail

FB_ROOT="${FB_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-$(dirname -- "${FB_ROOT}")/IsaacLab}"

if [[ ! -f "${ISAACLAB_ROOT}/isaaclab.sh" ]]; then
    echo "Error: Isaac Lab launcher not found: ${ISAACLAB_ROOT}/isaaclab.sh. Set ISAACLAB_ROOT." >&2
    exit 1
fi
ISAACLAB_ROOT="$(cd -- "${ISAACLAB_ROOT}" && pwd)"

# Respect the active environment. Keep the existing machine's environment as a
# fallback when these scripts are invoked from a desktop/non-activated shell.
if [[ -n "${ISAACLAB_PYTHON:-}" ]]; then
    if [[ ! -x "${ISAACLAB_PYTHON}" || "${ISAACLAB_PYTHON}" != */bin/python ]]; then
        echo "Error: ISAACLAB_PYTHON must point to an executable environment/bin/python." >&2
        exit 1
    fi
    export CONDA_PREFIX="$(cd -- "$(dirname -- "${ISAACLAB_PYTHON}")/.." && pwd)"
elif [[ -z "${CONDA_PREFIX:-}" && -z "${VIRTUAL_ENV:-}" && -x "${HOME}/miniconda3/envs/env_isaaclab/bin/python" ]]; then
    export CONDA_PREFIX="${HOME}/miniconda3/envs/env_isaaclab"
fi

# Select the requested source checkout even if old editable installs still
# point to a previous Isaac Lab path. Never put this repository's source/ root
# on PYTHONPATH as an upstream isaaclab_* package.
FB_PYTHONPATH="${FB_ROOT}/source/fb_agent:${FB_ROOT}/source/fb_mebe"
for extension in isaaclab isaaclab_assets isaaclab_rl isaaclab_tasks; do
    if [[ ! -d "${ISAACLAB_ROOT}/source/${extension}/${extension}" ]]; then
        echo "Error: Missing ${extension} in ${ISAACLAB_ROOT}/source." >&2
        exit 1
    fi
    FB_PYTHONPATH="${FB_PYTHONPATH}:${ISAACLAB_ROOT}/source/${extension}"
done
export PYTHONPATH="${FB_PYTHONPATH}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
unset ROS_DISTRO
cd -- "${FB_ROOT}"

exec_isaaclab_python() {
    # The upstream shell launcher calls `tabs`, which rejects TERM=dumb in
    # desktop jobs and CI even when Python itself does not need a terminal.
    if [[ -z "${TERM:-}" || "${TERM}" == "dumb" ]]; then
        export TERM=xterm
    fi
    exec bash "${ISAACLAB_ROOT}/isaaclab.sh" -p "$@"
}
