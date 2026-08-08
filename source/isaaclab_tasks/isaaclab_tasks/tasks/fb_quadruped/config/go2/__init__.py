"""Gym registration for the Unitree Go2 FB environments."""

import gymnasium as gym

from . import agents


def _register(task_id: str, env_cfg_entry_point: str):
    if task_id in gym.registry:
        return
    gym.register(
        id=task_id,
        entry_point="isaaclab_tasks.tasks.fb_quadruped.env:FbManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": env_cfg_entry_point,
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:FbGo2FlatPPORunnerCfg",
            "fb_td3_cfg_entry_point": f"{agents.__name__}.fb_td3_cfg:FbTd3AgentCfg",
        },
    )


_register(
    "Isaac-FB-Flat-Unitree-Go2-v0",
    f"{__name__}.base_env_cfg:FbGo2FlatEnvCfg",
)
_register(
    "Isaac-FB-Flat-Unitree-Go2-Play-v0",
    f"{__name__}.base_env_cfg:FbGo2FlatEnvCfg_PLAY",
)

# Preserve the id used by the initial skeleton.
_register(
    "Isaac-fb-flat-Go2-v0",
    f"{__name__}.base_env_cfg:FbGo2FlatEnvCfg",
)
