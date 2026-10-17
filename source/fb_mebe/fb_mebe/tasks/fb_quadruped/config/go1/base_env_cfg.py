"""Unitree Go1 environments with the same FB observation contract as Go2."""

from isaaclab.utils import configclass
from isaaclab_assets.robots.unitree import UNITREE_GO1_CFG

from ..base_env_cfg import FbBasicEnvCfg


@configclass
class FbGo1FlatEnvCfg(FbBasicEnvCfg):
    """Go1 asset, actuator model and trunk-based randomization/contact checks."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = UNITREE_GO1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.spawn.articulation_props.enabled_self_collisions = True
        self.events.add_base_mass.params["asset_cfg"].body_names = "trunk"
        self.events.randomize_base_com.params["asset_cfg"].body_names = "trunk"
        self.terminations.illegal_contact.params["sensor_cfg"].body_names = [
            "trunk", ".*_hip", ".*_thigh", ".*_calf"
        ]


@configclass
class FbGo1FlatEnvCfg_PLAY(FbGo1FlatEnvCfg):
    """Small deterministic configuration for playback and smoke tests."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.actor_obs.enable_corruption = False
        self.events.physics_material = None
        self.events.add_base_mass = None
        self.events.randomize_base_com = None


@configclass
class FbGo1FlatRslEnvCfg(FbGo1FlatEnvCfg):
    """Actor/critic tensor observations for the upstream RSL-RL trainer."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.critic_F_obs = None
        self.observations.critic_B_obs = None
        self.observations.raw_obs = None


@configclass
class FbGo1FlatRslEnvCfg_PLAY(FbGo1FlatEnvCfg_PLAY):
    """RSL-RL playback configuration."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.critic_F_obs = None
        self.observations.critic_B_obs = None
        self.observations.raw_obs = None
