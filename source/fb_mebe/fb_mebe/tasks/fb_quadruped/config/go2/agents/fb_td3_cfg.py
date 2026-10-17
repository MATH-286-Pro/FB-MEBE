"""Task-side configuration contract for an FB/TD3 trainer."""

from isaaclab.utils import configclass


@configclass
class FbTd3AgentCfg:
    """Names and dimensions of observation groups exposed by the task.

    Optimizer and network hyperparameters remain owned by the algorithm package;
    this registry entry only describes the environment/algorithm interface.
    """

    policy_group: str = "policy"
    forward_group: str = "obs"
    goal_group: str = "goal"
    critic_group: str = "critic"

    policy_dim: int = 45
    observation_dim: int = 34
    goal_dim: int = 10
    critic_dim: int = 54
    action_dim: int = 12
