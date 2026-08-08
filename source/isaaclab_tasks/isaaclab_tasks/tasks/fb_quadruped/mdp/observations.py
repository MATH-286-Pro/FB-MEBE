"""FB-specific quadruped observation terms."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def feet_contact_state(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Return a float contact flag for each configured foot body."""

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    return (torch.linalg.vector_norm(forces, dim=-1) > threshold).to(dtype=torch.float32)


def body_height(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return configured body heights in the world frame.

    The FB task currently uses flat terrain, so world-frame height is equivalent
    to height above the ground plane.
    """

    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.body_pos_w[:, asset_cfg.body_ids, 2]


def base_lin_vel_component(
    env: ManagerBasedEnv,
    index: int,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Return one body-frame base linear-velocity component."""

    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.root_lin_vel_b[:, index : index + 1]


def base_ang_vel_component(
    env: ManagerBasedEnv,
    index: int,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Return one body-frame base angular-velocity component."""

    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.root_ang_vel_b[:, index : index + 1]


def projected_gravity_component(
    env: ManagerBasedEnv,
    index: int,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Return one projected-gravity component."""

    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.projected_gravity_b[:, index : index + 1]


def joint_acc(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Return joint accelerations for the configured articulation."""

    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.joint_acc[:, asset_cfg.joint_ids]


def joint_torque(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Return applied joint torques for the configured articulation."""

    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.applied_torque[:, asset_cfg.joint_ids]


def current_action(env: ManagerBasedEnv) -> torch.Tensor:
    """Return the action processed for the current environment step."""

    return env.action_manager.action


def previous_action(env: ManagerBasedEnv) -> torch.Tensor:
    """Return the action from the preceding environment step."""

    return env.action_manager.prev_action


def body_planar_speed(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return planar speed for the configured rigid bodies."""

    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2].norm(dim=-1)


def feet_last_air_time(env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return the most recent air time for the configured feet."""

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    return contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]


def feet_last_contact_time(env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return the most recent contact time for the configured feet."""

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    return contact_sensor.data.last_contact_time[:, sensor_cfg.body_ids]


def feet_first_contact(env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return first-contact flags for the current control step."""

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    return contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
