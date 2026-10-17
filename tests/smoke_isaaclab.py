"""Validate real Isaac Lab configs and optionally reset/step the Go1 environment.

Run through bash/run_python.sh. This file is excluded from CPU unittest discovery.
"""

import argparse
from importlib import metadata
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Isaac-FB-Flat-Unitree-Go1-v0")
parser.add_argument("--config-only", action="store_true", help="Load all robot and PPO configs without creating a scene.")
AppLauncher.add_app_launcher_args(parser=parser)
args_cli = parser.parse_args()
app = AppLauncher(launcher_args=args_cli).app

import gymnasium as gym
import torch

from isaaclab_tasks.utils import load_cfg_from_registry

import fb_mebe.tasks  # noqa: F401


def main():
    for robot, body in (("Go1", "trunk"), ("Go2", "base")):
        for suffix in ("", "-Play", "-RSL", "-RSL-Play"):
            task = f"Isaac-FB-Flat-Unitree-{robot}{suffix}-v0"
            cfg = load_cfg_from_registry(task_name=task, entry_point_key="env_cfg_entry_point")
            assert f"/{robot}/" in cfg.scene.robot.spawn.usd_path
            assert body in cfg.terminations.illegal_contact.params["sensor_cfg"].body_names
            if "-Play" not in suffix:
                assert cfg.events.add_base_mass.params["asset_cfg"].body_names == body
                assert cfg.events.randomize_base_com.params["asset_cfg"].body_names == body
            if "-RSL" in suffix:
                assert cfg.observations.goal is None
                agent_cfg = load_cfg_from_registry(task_name=task, entry_point_key="rsl_rl_cfg_entry_point")
                # Match the upstream trainer: deprecated fields intentionally
                # remain MISSING until its version adapter processes them.
                import isaaclab_rl.rsl_rl as rsl_rl
                if hasattr(rsl_rl, "handle_deprecated_rsl_rl_cfg"):
                    agent_cfg = rsl_rl.handle_deprecated_rsl_rl_cfg(
                        agent_cfg=agent_cfg, installed_version=metadata.version(distribution_name="rsl-rl-lib")
                    )
                assert agent_cfg.algorithm.learning_rate > 0
            cfg.validate()
            print(f"PASS config: {task}")
    if args_cli.config_only:
        return
    cfg = load_cfg_from_registry(task_name=args_cli.task, entry_point_key="env_cfg_entry_point")
    cfg.scene.num_envs = 2
    cfg.sim.device = args_cli.device
    env = gym.make(id=args_cli.task, cfg=cfg)
    try:
        observations, _ = env.reset()
        for name, dim in (("policy", 45), ("obs", 34), ("goal", 10), ("critic", 54)):
            assert observations[name].shape == (2, dim)
        for _ in range(4):
            observations, reward, terminated, truncated, extras = env.step(
                action=torch.zeros(size=(2, 12), device=env.unwrapped.device)
            )
            assert torch.isfinite(input=reward).all()
            assert "rew_dict" in extras
            assert env.unwrapped.get_reg_reward().shape == (2,)
        print(f"PASS reset/step: {args_cli.task}")
    finally:
        env.close()


try:
    main()
except Exception:
    # Kit shutdown may terminate the interpreter; report errors before closing.
    traceback.print_exc()
    raise
finally:
    app.close()
