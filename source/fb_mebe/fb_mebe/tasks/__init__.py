"""Register the FB-MEBE Isaac Lab tasks."""

from __future__ import annotations

from pathlib import Path


# Editable/source-tree use: expose the existing task directory under the
# independent ``fb_mebe.tasks`` namespace.  A built wheel receives the same
# packages through ``package_dir`` in setup.py.
_SOURCE_TASKS_DIR = (
    Path(__file__).resolve().parents[3]
    / "isaaclab_tasks"
    / "isaaclab_tasks"
    / "tasks"
)
if _SOURCE_TASKS_DIR.is_dir():
    __path__.append(str(_SOURCE_TASKS_DIR))

from . import fb_quadruped  # noqa: E402, F401
