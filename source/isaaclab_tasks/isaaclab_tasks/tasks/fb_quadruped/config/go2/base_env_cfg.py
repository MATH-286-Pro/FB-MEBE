"""Manager-based FB quadruped environment configurations.

The configuration deliberately uses only public Isaac Lab APIs.  In particular, the
FB-specific observation groups are declared through :class:`ObservationGroupCfg`
instead of adding custom observation-space handling to ``ManagerBasedRLEnv``.
"""

from __future__ import annotations

import math
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as UniformNoise

from ... import mdp

##
# Pre-defined assets.
##

from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG  # isort: skip


@configclass
class FbQuadrupedSceneCfg(InteractiveSceneCfg):
    """Flat-terrain scene containing a quadruped and contact sensing."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    robot: ArticulationCfg = MISSING

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        update_period=0.005,
        track_air_time=True,
    )

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class CommandsCfg:
    """Velocity commands used for reward evaluation, not as policy input."""

    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.0,
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=False,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0),
            lin_vel_y=(-0.5, 0.5),
            ang_vel_z=(-1.0, 1.0),
        ),
    )


@configclass
class ActionsCfg:
    """Joint-position actions for all twelve Go2 leg joints."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=0.5,
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    """FB observation groups with dimensions compatible with the direct Go2 task.

    The expected Go2 dimensions are ``policy=45``, ``obs=34``,
    ``goal=10`` and ``critic=54``.
    """

    @configclass
    class PolicyCfg(ObsGroup):
        # 3 + 3 + 3 + 12 + 12 + 12 = 45
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=UniformNoise(n_min=-0.1, n_max=0.1))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=UniformNoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=UniformNoise(n_min=-0.05, n_max=0.05))
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=UniformNoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=UniformNoise(n_min=-0.15, n_max=0.15))
        last_action = ObsTerm(func=mdp.previous_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticForwardCfg(ObsGroup):
        # 3 + 3 + 3 + 1 + 12 + 12 = 34
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        base_height = ObsTerm(func=mdp.base_pos_z)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticBackwardCfg(ObsGroup):
        # 3 + 3 + 3 + 1 = 10
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        base_height = ObsTerm(func=mdp.base_pos_z)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticRegCfg(ObsGroup):
        # 3 + 3 + 3 + 1 + 12 + 12 + 12 + 4 + 4 = 54
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        base_height = ObsTerm(func=mdp.base_pos_z)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        last_action = ObsTerm(func=mdp.previous_action)
        feet_contact = ObsTerm(
            func=mdp.feet_contact_state,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")},
        )
        feet_height = ObsTerm(
            func=mdp.body_height,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=".*_foot")},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class RawCfg(ObsGroup):
        """Named tensors used by the reward-inference utilities."""

        vx = ObsTerm(func=mdp.base_lin_vel_component, params={"index": 0})
        vy = ObsTerm(func=mdp.base_lin_vel_component, params={"index": 1})
        vz = ObsTerm(func=mdp.base_lin_vel_component, params={"index": 2})
        wx = ObsTerm(func=mdp.base_ang_vel_component, params={"index": 0})
        wy = ObsTerm(func=mdp.base_ang_vel_component, params={"index": 1})
        wz = ObsTerm(func=mdp.base_ang_vel_component, params={"index": 2})
        gx = ObsTerm(func=mdp.projected_gravity_component, params={"index": 0})
        gy = ObsTerm(func=mdp.projected_gravity_component, params={"index": 1})
        gz = ObsTerm(func=mdp.projected_gravity_component, params={"index": 2})
        base_height = ObsTerm(func=mdp.base_pos_z)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        joint_acc = ObsTerm(func=mdp.joint_acc)
        joint_torque = ObsTerm(func=mdp.joint_torque)
        actions = ObsTerm(func=mdp.current_action)
        last_actions = ObsTerm(func=mdp.previous_action)

        # 为了 downstream 使用 gait reward 推理使用
        # 但实际上完全没有用
        # feet_contact_state = ObsTerm(
        #     func=mdp.feet_contact_state,
        #     params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")},
        # )
        # feet_height = ObsTerm(
        #     func=mdp.body_height,
        #     params={"asset_cfg": SceneEntityCfg("robot", body_names=".*_foot")},
        # )
        # feet_xy_vel_norm = ObsTerm(
        #     func=mdp.body_planar_speed,
        #     params={"asset_cfg": SceneEntityCfg("robot", body_names=".*_foot")},
        # )
        # feet_last_air_time = ObsTerm(
        #     func=mdp.feet_last_air_time,
        #     params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")},
        # )
        # feet_last_contact_time = ObsTerm(
        #     func=mdp.feet_last_contact_time,
        #     params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")},
        # )
        # feet_first_contact = ObsTerm(
        #     func=mdp.feet_first_contact,
        #     params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")},
        # )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()
    obs: CriticForwardCfg = CriticForwardCfg()
    goal: CriticBackwardCfg = CriticBackwardCfg()
    critic: CriticRegCfg = CriticRegCfg()
    raw: RawCfg = RawCfg()


@configclass
class EventsCfg:
    """Reset and domain-randomization events."""

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.5, 1.5),
            "dynamic_friction_range": (0.5, 1.5),
            "restitution_range": (0.0, 0.15),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "mass_distribution_params": (-2.0, 2.0),
            "operation": "add",
        },
    )

    randomize_base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "com_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "yaw": (-math.pi, math.pi),
            },
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.5, 0.5),
                "roll": (-0.5, 0.5),
                "pitch": (-0.5, 0.5),
                "yaw": (-0.5, 0.5),
            },
        },
    )

    reset_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (-0.3, 0.3), "velocity_range": (0.0, 0.0)},
    )


@configclass
class RewardsCfg:
    """FB task reward and separately accessible regularization terms."""

    locomotion = RewTerm(
        func=mdp.locomotion_task_reward,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "lin_vel_std": 0.3,
            "ang_vel_std": 0.2,
            "gravity_std": 0.1,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "feet_asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
        },
    )
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.1)
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
        },
    )


@configclass
class TerminationsCfg:
    """Episode termination conditions."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    illegal_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["base", "Head_.*", ".*_hip", ".*_thigh", ".*_calf"],
            ),
            "threshold": 1.0,
        },
    )


@configclass
class FbBasicEnvCfg(ManagerBasedRLEnvCfg):
    """Base FB quadruped configuration using the Isaac Lab manager workflow."""

    # Compatibility metadata read by the existing fb_mod launcher.
    action_scale = 0.5
    action_space = 12
    policy_space = 45
    critic_forward_space = 34
    critic_backward_space = 10   # backward obs is like goal space, if you don't have certain state in goal space, you can't control robot's certain state
    critic_reg_space = 54

    # Names consumed by the existing fb_mod configuration adapter.
    observation_space = critic_forward_space
    goal_space = critic_backward_space
    critic_space = critic_reg_space

    # Scene
    scene: FbQuadrupedSceneCfg = FbQuadrupedSceneCfg(num_envs=4096, env_spacing=2.0)

    # MDP
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    events: EventsCfg = EventsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum = None

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        self.scene.contact_forces.update_period = self.sim.dt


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
        self.observations.policy.enable_corruption = False
        self.events.physics_material = None
        self.events.add_base_mass = None
        self.events.randomize_base_com = None


@configclass
class FbGo2FlatRslEnvCfg(FbGo2FlatEnvCfg):
    """RSL-RL view containing only tensor-valued actor and critic groups."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.obs = None
        self.observations.goal = None
        self.observations.raw = None


@configclass
class FbGo2FlatRslEnvCfg_PLAY(FbGo2FlatEnvCfg_PLAY):
    """Small deterministic RSL-RL configuration for checkpoint playback."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.obs = None
        self.observations.goal = None
        self.observations.raw = None


# Backward-compatible name for the initial skeleton.
MySceneCfg = FbQuadrupedSceneCfg
