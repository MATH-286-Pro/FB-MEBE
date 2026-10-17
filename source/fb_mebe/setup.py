"""Install FB-MEBE as an external Isaac Lab extension."""

from __future__ import annotations

import os

import toml
from setuptools import setup


EXTENSION_PATH = os.path.dirname(os.path.realpath(__file__))
EXTENSION_METADATA = toml.load(os.path.join(EXTENSION_PATH, "config", "extension.toml"))

# The task implementation stays at its existing repository path.  Mapping it
# into the ``fb_mebe`` namespace gives us one source of truth while avoiding a
# second, conflicting installation of the upstream ``isaaclab_tasks`` package.
FB_QUADRUPED_PACKAGE = "../isaaclab_tasks/isaaclab_tasks/tasks/fb_quadruped"

setup(
    name="fb-mebe",
    version=EXTENSION_METADATA["package"]["version"],
    description=EXTENSION_METADATA["package"]["description"],
    author=EXTENSION_METADATA["package"]["author"],
    maintainer=EXTENSION_METADATA["package"]["maintainer"],
    url=EXTENSION_METADATA["package"]["repository"],
    keywords=EXTENSION_METADATA["package"]["keywords"],
    packages=[
        "fb_mebe",
        "fb_mebe.tasks",
        "fb_mebe.tasks.fb_quadruped",
        "fb_mebe.tasks.fb_quadruped.config",
        "fb_mebe.tasks.fb_quadruped.config.go2",
        "fb_mebe.tasks.fb_quadruped.config.go2.agents",
        "fb_mebe.tasks.fb_quadruped.mdp",
        "fb_mebe.tasks.fb_quadruped.mujoco",
    ],
    package_dir={
        "fb_mebe": "fb_mebe",
        "fb_mebe.tasks": "fb_mebe/tasks",
        "fb_mebe.tasks.fb_quadruped": FB_QUADRUPED_PACKAGE,
    },
    include_package_data=True,
    python_requires=">=3.10",
    zip_safe=False,
)
