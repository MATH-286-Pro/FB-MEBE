import gymnasium as gym

from . import agents, base_env_cfg

##
# Register Gym environments.
##

gym.register(
    id="Isaac-fb-flat-Go2-v0",
    entry_point="pbl_lab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": base_env_cfg.RobodogGo1RoughEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:RobodogGo1RoughPPORunnerCfg",
        "rsl_rl_distillation_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_distillation_cfg:RobodogGo1RoughDistillationRunnerCfg"
        ),
    },
)
