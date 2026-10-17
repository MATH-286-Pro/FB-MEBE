"""Check task registration and upstream-script integration without Isaac Sim."""

import ast
import importlib
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import gymnasium as gym

import fb_mebe.tasks

ROOT = Path(__file__).resolve().parents[1]
RUNNER = runpy.run_path(path_name=str(ROOT / "scripts/isaaclab_plugin_runner.py"))


class PluginTests(unittest.TestCase):
    def test_independent_registration_and_idempotence(self):
        for robot in ("Go1", "Go2"):
            for suffix in ("", "-Play", "-RSL", "-RSL-Play"):
                task_id = f"Isaac-FB-Flat-Unitree-{robot}{suffix}-v0"
                spec = gym.spec(env_id=task_id)
                self.assertTrue(expr=spec.entry_point.startswith("fb_mebe."))
                for key, entry in spec.kwargs.items():
                    module_name, symbol = entry.split(":")
                    self.assertTrue(expr=module_name.startswith("fb_mebe."))
                    path = ROOT / "source/fb_mebe" / (module_name.replace(".", "/") + ".py")
                    tree = ast.parse(source=path.read_text(encoding="utf-8"))
                    self.assertIn(member=symbol, container=[node.name for node in ast.walk(node=tree) if isinstance(node, ast.ClassDef)])
                self.assertEqual(first="rsl_rl_cfg_entry_point" in spec.kwargs, second="-RSL" in suffix)
        before = set(gym.registry)
        for robot in ("go1", "go2"):
            module = importlib.import_module(name=f"fb_mebe.tasks.fb_quadruped.config.{robot}")
            importlib.reload(module=module)
        self.assertEqual(first=before, second=set(gym.registry))

    def test_runner_preserves_script_context_and_import_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "train.py"
            output = root / "result.txt"
            (root / "local_helper.py").write_text(data="VALUE = 42\n", encoding="utf-8")
            source = (
                "import sys\nfrom pathlib import Path\n"
                "from local_helper import VALUE\n"
                "# PLACEHOLDER: Extension template (do not remove this comment)\n"
                "assert 'fb_mebe.tasks' in sys.modules\n"
                "assert __name__ == '__main__'\n"
                "Path(sys.argv[1]).write_text(str(VALUE) + '\\n' + __file__)\n"
            )
            script.write_text(data=source, encoding="utf-8")
            with patch.object(target=sys, attribute="argv", new=["runner", str(script), str(output)]), patch.object(target=sys, attribute="path", new=list(sys.path)):
                RUNNER["main"]()
            self.assertEqual(first=output.read_text(encoding="utf-8"), second=f"42\n{script}")
            self.assertEqual(first=script.read_text(encoding="utf-8"), second=source)

    def test_upstream_import_fallback_and_unsupported_layout(self):
        inject = RUNNER["_inject_plugin_import"]
        source = "simulation_app = object()\nimport isaaclab_tasks  # noqa: F401\n"
        patched = inject(source=source, script_path=Path("list_envs.py"))
        self.assertGreater(a=patched.index("import fb_mebe.tasks"), b=patched.index("simulation_app ="))
        with self.assertRaises(expected_exception=RuntimeError):
            inject(source="print('upstream layout changed')", script_path=Path("train.py"))


if __name__ == "__main__":
    unittest.main()
