"""Gym registrations for Unitree Go1 FB tasks."""

import gymnasium as gym

_TASK_PACKAGE = __name__.rsplit(".config.go1", maxsplit=1)[0]

for suffix, config_name, rsl_rl in (
    ("", "FbGo1FlatEnvCfg", False),
    ("-Play", "FbGo1FlatEnvCfg_PLAY", False),
    ("-RSL", "FbGo1FlatRslEnvCfg", True),
    ("-RSL-Play", "FbGo1FlatRslEnvCfg_PLAY", True),
):
    task_id = f"Isaac-FB-Flat-Unitree-Go1{suffix}-v0"
    if task_id in gym.registry:
        continue
    kwargs = {
        "env_cfg_entry_point": f"{__name__}.base_env_cfg:{config_name}",
        "fb_td3_cfg_entry_point": f"{_TASK_PACKAGE}.config.go2.agents.fb_td3_cfg:FbTd3AgentCfg",
    }
    if rsl_rl:
        kwargs["rsl_rl_cfg_entry_point"] = f"{__name__}.agents.rsl_rl_ppo_cfg:FbGo1FlatPPORunnerCfg"
    gym.register(
        id=task_id,
        entry_point=f"{_TASK_PACKAGE}.env:FbManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs=kwargs,
    )
