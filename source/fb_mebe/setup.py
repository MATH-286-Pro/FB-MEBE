"""Install FB-MEBE as an external Isaac Lab extension."""

from __future__ import annotations

import os

import toml
from setuptools import find_packages, setup


EXTENSION_PATH = os.path.dirname(os.path.realpath(__file__))
EXTENSION_METADATA = toml.load(os.path.join(EXTENSION_PATH, "config", "extension.toml"))

setup(
    name="fb-mebe",
    version=EXTENSION_METADATA["package"]["version"],
    description=EXTENSION_METADATA["package"]["description"],
    author=EXTENSION_METADATA["package"]["author"],
    maintainer=EXTENSION_METADATA["package"]["maintainer"],
    url=EXTENSION_METADATA["package"]["repository"],
    keywords=EXTENSION_METADATA["package"]["keywords"],
    packages=find_packages(include=["fb_mebe", "fb_mebe.*"]),
    include_package_data=True,
    install_requires=["gymnasium"],
    python_requires=">=3.10",
    zip_safe=False,
)
