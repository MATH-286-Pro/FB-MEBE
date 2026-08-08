"""Reward terms for FB quadruped evaluation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def track_lin_vel_xy_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Track commanded planar velocity with an exponential kernel."""

    asset: RigidObject = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    error = torch.sum(torch.square(command[:, :2] - asset.data.root_lin_vel_b[:, :2]), dim=1)
    return torch.exp(-error / std**2)


def track_ang_vel_z_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Track commanded yaw rate with an exponential kernel."""

    asset: RigidObject = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    error = torch.square(command[:, 2] - asset.data.root_ang_vel_b[:, 2])
    return torch.exp(-error / std**2)


def locomotion_task_reward(
    env: ManagerBasedRLEnv,
    command_name: str,
    lin_vel_std: float,
    ang_vel_std: float,
    gravity_std: float,
    sensor_cfg: SceneEntityCfg,
    feet_asset_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Return the multiplicative locomotion reward used by the FB trainer.

    Component tensors are cached on the environment so the compatibility
    adapter can expose the same per-environment metrics as the direct task.
    """

    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)

    lin_error = torch.sum(torch.square(command[:, :2] - asset.data.root_lin_vel_b[:, :2]), dim=1)
    ang_error = torch.square(command[:, 2] - asset.data.root_ang_vel_b[:, 2])
    target_gravity = torch.zeros_like(asset.data.projected_gravity_b)
    target_gravity[:, 2] = -1.0
    gravity_error = torch.sum(torch.square(asset.data.projected_gravity_b - target_gravity), dim=1)

    lin_reward = torch.exp(-lin_error / lin_vel_std**2)
    ang_reward = torch.exp(-ang_error / ang_vel_std**2)
    gravity_reward = torch.exp(-gravity_error / gravity_std**2)
    reward = lin_reward * ang_reward * gravity_reward

    env._fb_reward_metrics = {
        "lin_vel_xy_rew": lin_reward.clone(),
        "ang_vel_z_rew": ang_reward.clone(),
        "ang_xy_rew": gravity_reward.clone(),
        "reward_task": reward.clone(),
    }

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    feet_clearance_metric = feet_clearance(env, asset_cfg=feet_asset_cfg)
    feet_slide_metric = feet_slide(env, sensor_cfg=sensor_cfg, asset_cfg=feet_asset_cfg)
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    air_time = torch.sum(
        (contact_sensor.data.last_air_time[:, sensor_cfg.body_ids] - 0.5) * first_contact,
        dim=1,
    )
    env._fb_env_metrics = {
        "action_rate": (env.action_manager.action - env.action_manager.prev_action).norm(dim=1),
        "foot_clearance": feet_clearance_metric,
        "joint_torques": asset.data.applied_torque.norm(dim=1),
        "base_height": asset.data.root_pos_w[:, 2].clone(),
        "air_time": air_time,
        "feet_slip_penalty": feet_slide_metric,
    }
    return reward


def feet_slide(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 1.0,
) -> torch.Tensor:
    """Penalize planar foot velocity while a foot is in contact."""

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact = (
        contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
        .norm(dim=-1)
        .amax(dim=1)
        > threshold
    )
    asset: Articulation = env.scene[asset_cfg.name]
    planar_speed = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2].norm(dim=-1)
    return torch.sum(planar_speed * contact, dim=1)


def feet_clearance(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_height: float = 0.1,
    std: float = 0.005,
    tanh_multiplier: float = 2.0,
) -> torch.Tensor:
    """Measure swing-foot clearance using the legacy FB task definition."""

    asset: Articulation = env.scene[asset_cfg.name]
    height_error = torch.square(asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - target_height)
    planar_speed = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2].norm(dim=-1)
    weighted_error = height_error * torch.tanh(tanh_multiplier * planar_speed)
    return torch.exp(-torch.sum(weighted_error, dim=1) / std)
