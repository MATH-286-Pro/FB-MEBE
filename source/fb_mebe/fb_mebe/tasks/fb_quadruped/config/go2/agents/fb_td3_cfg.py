"""Task-side configuration contract for an FB/TD3 trainer."""

from isaaclab.utils import configclass


@configclass
class FbTd3AgentCfg:
    """Names and dimensions of observation groups exposed by the task.

    Optimizer and network hyperparameters remain owned by the algorithm package;
    this registry entry only describes the environment/algorithm interface.
    """

    actor_obs_group: str = "actor_obs"
    critic_forward_obs_group: str = "critic_F_obs"
    critic_backward_obs_group: str = "critic_B_obs"
    critic_reg_obs_group: str = "critic_reg_obs"

    actor_obs_dim: int = 45
    critic_forward_obs_dim: int = 34
    critic_backward_obs_dim: int = 10
    critic_reg_obs_dim: int = 54
    action_dim: int = 12
