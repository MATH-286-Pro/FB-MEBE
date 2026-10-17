"""Unitree Go2 specializations of the shared FB quadruped environment."""

from isaaclab.utils import configclass
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG

from ..base_env_cfg import FbBasicEnvCfg, FbQuadrupedSceneCfg


@configclass
class FbGo2FlatEnvCfg(FbBasicEnvCfg):
    """FB environment specialized for the Unitree Go2 asset."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.spawn.articulation_props.enabled_self_collisions = True


@configclass
class FbGo2FlatEnvCfg_PLAY(FbGo2FlatEnvCfg):
    """Small deterministic configuration for visualization and smoke tests."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.actor_obs.enable_corruption = False
        self.events.physics_material = None
        self.events.add_base_mass = None
        self.events.randomize_base_com = None


@configclass
class FbGo2FlatRslEnvCfg(FbGo2FlatEnvCfg):
    """RSL-RL view containing only tensor-valued actor and critic groups."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.critic_F_obs = None
        self.observations.critic_B_obs = None
        self.observations.raw_obs = None


@configclass
class FbGo2FlatRslEnvCfg_PLAY(FbGo2FlatEnvCfg_PLAY):
    """Small deterministic RSL-RL configuration for checkpoint playback."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.critic_F_obs = None
        self.observations.critic_B_obs = None
        self.observations.raw_obs = None


# Backward-compatible name for the initial skeleton.
MySceneCfg = FbQuadrupedSceneCfg
