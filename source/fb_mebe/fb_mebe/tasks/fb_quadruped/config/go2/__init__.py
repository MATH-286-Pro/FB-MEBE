"""Gym registration for the Unitree Go2 FB environments."""

import gymnasium as gym

from . import agents


_TASK_PACKAGE = __name__.rsplit(".config.go2", maxsplit=1)[0]


def _register(task_id: str, env_cfg_entry_point: str, *, rsl_rl: bool = False):
    if task_id in gym.registry:
        return
    kwargs = {
        "env_cfg_entry_point": env_cfg_entry_point,
        "fb_td3_cfg_entry_point": f"{agents.__name__}.fb_td3_cfg:FbTd3AgentCfg",
    }
    if rsl_rl:
        kwargs["rsl_rl_cfg_entry_point"] = f"{agents.__name__}.rsl_rl_ppo_cfg:FbGo2FlatPPORunnerCfg"
    gym.register(
        id=task_id,
        entry_point=f"{_TASK_PACKAGE}.env:FbManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs=kwargs,
    )


_register(
    "Isaac-FB-Flat-Unitree-Go2-v0",
    f"{__name__}.base_env_cfg:FbGo2FlatEnvCfg",
)
_register(
    "Isaac-FB-Flat-Unitree-Go2-Play-v0",
    f"{__name__}.base_env_cfg:FbGo2FlatEnvCfg_PLAY",
)
_register(
    "Isaac-FB-Flat-Unitree-Go2-RSL-v0",
    f"{__name__}.base_env_cfg:FbGo2FlatRslEnvCfg",
    rsl_rl=True,
)
_register(
    "Isaac-FB-Flat-Unitree-Go2-RSL-Play-v0",
    f"{__name__}.base_env_cfg:FbGo2FlatRslEnvCfg_PLAY",
    rsl_rl=True,
)

# Preserve the id used by the initial skeleton.
_register(
    "Isaac-fb-flat-Go2-v0",
    f"{__name__}.base_env_cfg:FbGo2FlatEnvCfg",
)
