"""Verify forwarding to the selected external checkout, including paths with spaces."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="fb external ")
        self.addCleanup(self.directory.cleanup)
        self.upstream = Path(self.directory.name)
        for name in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
            (self.upstream / "source" / name / name).mkdir(parents=True)
        for name in ("scripts/environments/list_envs.py", "scripts/reinforcement_learning/rsl_rl/train.py"):
            path = self.upstream / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        (self.upstream / "isaaclab.sh").write_text(data=(
            '#!/usr/bin/env bash\n'
            'exec "$TEST_PYTHON" -c \'import json, os, sys; '
            'print(json.dumps({"args": sys.argv[1:], "path": os.environ["PYTHONPATH"], '
            '"cwd": os.getcwd()}))\' "$@"\n'
        ), encoding="utf-8")

    def launch(self, script, overrides=None, args=()):
        env = dict(os.environ)
        for key in ("FB_ROOT", "ROBOT", "TASK", "CONFIG_NAME", "ALGORITHM", "ISAACLAB_PYTHON"):
            env.pop(key, None)
        env.update({"ISAACLAB_ROOT": str(self.upstream), "TEST_PYTHON": sys.executable})
        env.update(overrides or {})
        result = subprocess.run(args=["bash", str(ROOT / "bash" / script), *args], cwd="/tmp", env=env, capture_output=True, text=True, check=True)
        return json.loads(s=result.stdout)

    def test_default_fb_and_hydra_overrides(self):
        result = self.launch(script="fb_pretrain.sh", args=("env.num_envs=4",))
        self.assertEqual(first=result["args"][0], second="-p")
        self.assertIn(member="env.task=Isaac-FB-Flat-Unitree-Go1-v0", container=result["args"])
        self.assertIn(member="--config-name=Isaaclab_pretrain_config_go1", container=result["args"])
        self.assertEqual(first=result["args"][-1], second="env.num_envs=4")
        self.assertEqual(first=result["cwd"], second=str(ROOT))
        self.assertIn(member=str(self.upstream / "source/isaaclab"), container=result["path"].split(":"))

    def test_go2_rsl_and_plugin_install(self):
        result = self.launch(script="fb_pretrain.sh", overrides={"ROBOT": "go2", "ALGORITHM": "rsl_rl"})
        self.assertEqual(first=result["args"][1], second=str(ROOT / "scripts/isaaclab_plugin_runner.py"))
        self.assertEqual(first=result["args"][2], second=str(self.upstream / "scripts/reinforcement_learning/rsl_rl/train.py"))
        self.assertIn(member="Isaac-FB-Flat-Unitree-Go2-RSL-v0", container=result["args"])
        result = self.launch(script="install_plugin.sh")
        self.assertIn(member=str(ROOT / "source/fb_agent"), container=result["args"])
        self.assertIn(member=str(ROOT / "source/fb_mebe"), container=result["args"])
        self.assertIn(member="--no-deps", container=result["args"])

    def test_listing_forwards_keyword(self):
        result = self.launch(script="list_env.sh", args=("Go1",))
        self.assertEqual(first=result["args"][-2:], second=["--keyword", "Go1"])


if __name__ == "__main__":
    unittest.main()
