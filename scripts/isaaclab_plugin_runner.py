#!/usr/bin/env python3
"""Run an upstream Isaac Lab script with FB-MEBE task registration injected.

Isaac Lab's external-project template copies its training scripts and replaces a
marker with a project-task import.  This runner performs the same replacement
in memory, so FB-MEBE always executes the script from the selected Isaac Lab
checkout instead of keeping a version-bound copy.
"""

from __future__ import annotations

from pathlib import Path
import sys


_TEMPLATE_MARKER = "# PLACEHOLDER: Extension template (do not remove this comment)"
_UPSTREAM_IMPORT = "import isaaclab_tasks  # noqa: F401"
_PLUGIN_IMPORT = "import fb_mebe.tasks  # noqa: F401"


def _inject_plugin_import(source: str, script_path: Path) -> str:
    if _TEMPLATE_MARKER in source:
        return source.replace(_TEMPLATE_MARKER, _PLUGIN_IMPORT, 1)
    if _UPSTREAM_IMPORT in source:
        return source.replace(_UPSTREAM_IMPORT, f"{_UPSTREAM_IMPORT}\n{_PLUGIN_IMPORT}", 1)
    raise RuntimeError(
        f"Cannot find an Isaac Lab extension import point in {script_path}. "
        "The selected Isaac Lab script layout is not supported."
    )


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(f"Usage: {Path(sys.argv[0]).name} ISAACLAB_SCRIPT [SCRIPT_ARGS ...]")

    script_path = Path(sys.argv[1]).expanduser().resolve()
    if not script_path.is_file():
        raise FileNotFoundError(f"Isaac Lab script not found: {script_path}")

    source = _inject_plugin_import(source=script_path.read_text(encoding="utf-8"), script_path=script_path)

    # Preserve the behavior of invoking the upstream script directly: local
    # helpers such as rsl_rl/cli_args.py remain importable and argparse sees the
    # upstream script as argv[0].
    sys.argv = [str(script_path), *sys.argv[2:]]
    sys.path.insert(0, str(script_path.parent))
    namespace = {
        "__name__": "__main__",
        "__file__": str(script_path),
        "__package__": None,
        "__cached__": None,
    }
    exec(compile(source, str(script_path), "exec"), namespace)


if __name__ == "__main__":
    main()
