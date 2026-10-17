"""RSL-RL configuration for the FB Go2 environment."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

try:
    from isaaclab_rl.rsl_rl import RslRlMLPModelCfg
except ImportError:  # Isaac Lab releases using the pre-RSL-RL-4 configuration API.
    RslRlMLPModelCfg = None
    from isaaclab_rl.rsl_rl import RslRlPpoActorCriticCfg


_PPO_ALGORITHM = RslRlPpoAlgorithmCfg(
    value_loss_coef=1.0,
    use_clipped_value_loss=True,
    clip_param=0.2,
    entropy_coef=0.01,
    num_learning_epochs=5,
    num_mini_batches=4,
    learning_rate=1.0e-3,
    schedule="adaptive",
    gamma=0.99,
    lam=0.95,
    desired_kl=0.01,
    max_grad_norm=1.0,
)


if RslRlMLPModelCfg is not None:

    @configclass
    class FbGo2FlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
        """RSL-RL 4/5 configuration used by current Isaac Lab releases."""

        num_steps_per_env = 24
        max_iterations = 300
        save_interval = 50
        experiment_name = "fb_go2_flat"
        obs_groups = {"actor": ["actor_obs"], "critic": ["critic_reg_obs"]}
        actor = RslRlMLPModelCfg(
            hidden_dims=[256, 256, 128],
            activation="elu",
            obs_normalization=False,
            distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
        )
        critic = RslRlMLPModelCfg(
            hidden_dims=[256, 256, 128],
            activation="elu",
            obs_normalization=False,
        )
        algorithm = _PPO_ALGORITHM

else:

    @configclass
    class FbGo2FlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
        """Fallback configuration for older Isaac Lab/RSL-RL releases."""

        num_steps_per_env = 24
        max_iterations = 300
        save_interval = 50
        experiment_name = "fb_go2_flat"
        obs_groups = {"actor": ["actor_obs"], "critic": ["critic_reg_obs"]}
        policy = RslRlPpoActorCriticCfg(
            init_noise_std=1.0,
            actor_obs_normalization=False,
            critic_obs_normalization=False,
            actor_hidden_dims=[256, 256, 128],
            critic_hidden_dims=[256, 256, 128],
            activation="elu",
        )
        algorithm = _PPO_ALGORITHM
