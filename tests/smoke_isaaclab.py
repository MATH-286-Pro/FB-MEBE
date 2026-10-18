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
            for old_name in ("policy_space", "observation_space", "goal_space", "critic_space", "action_space"):
                assert not hasattr(cfg, old_name)
            assert cfg.observations.actor_obs is not None
            assert cfg.observations.critic_reg_obs is not None
            for old_name in ("policy", "obs", "goal", "critic", "raw"):
                assert not hasattr(cfg.observations, old_name)
            assert f"/{robot}/" in cfg.scene.robot.spawn.usd_path
            assert body in cfg.terminations.illegal_contact.params["sensor_cfg"].body_names
            if "-Play" not in suffix:
                assert cfg.events.add_base_mass.params["asset_cfg"].body_names == body
                assert cfg.events.randomize_base_com.params["asset_cfg"].body_names == body
            if "-RSL" in suffix:
                assert cfg.observations.critic_F_obs is None
                assert cfg.observations.critic_B_obs is None
                assert cfg.observations.raw_obs is None
                agent_cfg = load_cfg_from_registry(task_name=task, entry_point_key="rsl_rl_cfg_entry_point")
                assert agent_cfg.obs_groups == {"actor": ["actor_obs"], "critic": ["critic_reg_obs"]}
                # Match the upstream trainer: deprecated fields intentionally
                # remain MISSING until its version adapter processes them.
                import isaaclab_rl.rsl_rl as rsl_rl
                if hasattr(rsl_rl, "handle_deprecated_rsl_rl_cfg"):
                    agent_cfg = rsl_rl.handle_deprecated_rsl_rl_cfg(
                        agent_cfg=agent_cfg, installed_version=metadata.version(distribution_name="rsl-rl-lib")
                    )
                assert agent_cfg.algorithm.learning_rate > 0
            else:
                assert cfg.observations.critic_F_obs is not None
                assert cfg.observations.critic_B_obs is not None
                assert cfg.observations.raw_obs.concatenate_terms is False
            fb_cfg = load_cfg_from_registry(task_name=task, entry_point_key="fb_td3_cfg_entry_point")
            assert (fb_cfg.actor_obs_group, fb_cfg.critic_forward_obs_group, fb_cfg.critic_backward_obs_group, fb_cfg.critic_reg_obs_group) == (
                "actor_obs", "critic_F_obs", "critic_B_obs", "critic_reg_obs"
            )
            assert fb_cfg.actor_obs_dim == cfg.actor_obs_space == 45
            assert fb_cfg.critic_forward_obs_dim == cfg.critic_forward_space == 34
            assert fb_cfg.critic_backward_obs_dim == cfg.critic_backward_space == 10
            assert fb_cfg.critic_reg_obs_dim == cfg.critic_reg_space == 54
            assert fb_cfg.action_dim == cfg.action_dim == 12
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
        assert set(observations) == {"actor_obs", "critic_F_obs", "critic_B_obs", "critic_reg_obs", "raw_obs"}
        for name, dim in (("actor_obs", 45), ("critic_F_obs", 34), ("critic_B_obs", 10), ("critic_reg_obs", 54)):
            assert observations[name].shape == (2, dim)
        env.unwrapped.set_debug_vis(debug_vis=True)
        for _ in range(4):
            observations, reward, terminated, truncated, extras = env.step(
                action=torch.zeros(size=(2, 12), device=env.unwrapped.device)
            )
            assert torch.isfinite(input=reward).all()
            assert "rew_dict" in extras
            assert env.unwrapped.get_reg_reward().shape == (2,)
        env.unwrapped.set_debug_vis(debug_vis=False)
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
