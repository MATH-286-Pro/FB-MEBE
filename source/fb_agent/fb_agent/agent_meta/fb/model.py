# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

import math
import dataclasses
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import copy
from pathlib import Path
from safetensors.torch import save_model as safetensors_save_model
import json

from ..nn_models import build_backward, build_forward, build_actor, eval_mode, build_critic
from .. import config_from_dict, load_model

########### user define config start ############
from fb_agent.config import AGENT_CFG, MODEL_CFG, TRAIN_CFG
########### user define config end   ############

########### user define class start ############
class NORMALIZER_CLASS(nn.BatchNorm1d):
    @property
    def mean(self):
        return self.running_mean
    
    @property
    def std(self):
        return torch.sqrt(self.running_var)
########### user define class end   ############


class FBModel(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.cfg = config_from_dict(kwargs, MODEL_CFG)

        actor_obs_dim = self.cfg.actor_obs_dim
        critic_forward_obs_dim = self.cfg.critic_forward_obs_dim
        critic_backward_obs_dim = self.cfg.critic_backward_obs_dim
        action_dim = self.cfg.action_dim
        critic_reg_obs_dim = self.cfg.critic_reg_obs_dim
        arch = self.cfg.archi

        # create networks
        self._forward_map = build_forward(input_dim=critic_forward_obs_dim, z_dim=arch.z_dim, action_dim=action_dim, cfg=arch.f)
        self._backward_map = build_backward(input_dim=critic_backward_obs_dim, z_dim=arch.z_dim, cfg=arch.b)
        self._actor = build_actor(input_dim=actor_obs_dim, z_dim=arch.z_dim, action_dim=action_dim, cfg=arch.actor)

        self._actor_obs_normalizer = NORMALIZER_CLASS(num_features=actor_obs_dim, affine=False, momentum=self.cfg.momentum) if self.cfg.norm_obs else nn.Identity()
        self._critic_forward_obs_normalizer = NORMALIZER_CLASS(num_features=critic_forward_obs_dim,    affine=False, momentum=self.cfg.momentum) if self.cfg.norm_obs else nn.Identity()
        self._critic_backward_obs_normalizer = NORMALIZER_CLASS(num_features=critic_backward_obs_dim,   affine=False, momentum=self.cfg.momentum) if self.cfg.norm_obs else nn.Identity()
        self._critic_reg_obs_normalizer = NORMALIZER_CLASS(num_features=critic_reg_obs_dim, affine=False, momentum=self.cfg.momentum) if self.cfg.norm_obs else nn.Identity()

        if self.cfg.archi.critic.enable:
            self._critic = build_critic(input_dim=critic_reg_obs_dim, action_dim=action_dim, archi=arch.critic, output_dim=1)

    def _prepare_for_train(self) -> None:
        # create TARGET networks
        self._target_backward_map = copy.deepcopy(self._backward_map)
        self._target_forward_map = copy.deepcopy(self._forward_map)
        if self.cfg.archi.critic.enable:
            self._target_critic = copy.deepcopy(self._critic)

    def to(self, *args, **kwargs):
        device, _, _, _ = torch._C._nn._parse_to(*args, **kwargs)
        if device is not None:
            self.cfg.device = str(device)
        return super().to(*args, **kwargs)

    @classmethod
    def load(cls, path: str, device: str | None = None):
        return load_model(path, device, cls=cls)

    def save(self, output_folder: str) -> None:
        output_folder = Path(output_folder)
        output_folder.mkdir(exist_ok=True)
        safetensors_save_model(self, output_folder / "model.safetensors")
        with (output_folder / "config.json").open("w+") as f:
            json.dump(dataclasses.asdict(self.cfg), f, indent=4)

    ######################## convinient tools ####################
    def sample_z(self, size: int, device: str = "cpu") -> torch.Tensor:
        z = torch.randn((size, self.cfg.archi.z_dim), dtype=torch.float32, device=device)
        return self.project_z(z)

    def project_z(self, z):
        if self.cfg.archi.norm_z:
            z = math.sqrt(z.shape[-1]) * F.normalize(z, dim=-1)
        return z
    
    ######################## Network ####################
    def normalize_actor_obs(self, actor_obs: torch.Tensor):
        with torch.no_grad(), eval_mode(self._actor_obs_normalizer):
            return self._actor_obs_normalizer(input=actor_obs)

    def normalize_critic_forward_obs(self, critic_forward_obs: torch.Tensor):
        with torch.no_grad(), eval_mode(self._critic_forward_obs_normalizer):
            return self._critic_forward_obs_normalizer(input=critic_forward_obs)
    
    def normalize_critic_backward_obs(self, critic_backward_obs: torch.Tensor):
        with torch.no_grad(), eval_mode(self._critic_backward_obs_normalizer):
            return self._critic_backward_obs_normalizer(input=critic_backward_obs)
    
    def normalize_critic_reg_obs(self, critic_reg_obs: torch.Tensor):
        with torch.no_grad(), eval_mode(self._critic_reg_obs_normalizer):
            return self._critic_reg_obs_normalizer(input=critic_reg_obs)

    @torch.no_grad()
    def backward_map(self, critic_backward_obs: torch.Tensor):
        return self._backward_map(x=self.normalize_critic_backward_obs(critic_backward_obs=critic_backward_obs))

    @torch.no_grad()
    def forward_map(self, critic_forward_obs: torch.Tensor, z: torch.Tensor, action: torch.Tensor):
        return self._forward_map(obs=self.normalize_critic_forward_obs(critic_forward_obs=critic_forward_obs), z=z, action=action)

    @torch.no_grad()
    def actor(self, actor_obs: torch.Tensor, z: torch.Tensor, std: float):
        return self._actor(obs=self.normalize_actor_obs(actor_obs=actor_obs), z=z, std=std)

    def act(self, actor_obs: torch.Tensor, z: torch.Tensor, mean: bool = True) -> torch.Tensor:
        dist = self.actor(actor_obs=actor_obs, z=z, std=self.cfg.actor_std)
        if mean:
            return dist.mean
        return dist.sample()
    
    ######################## Inference ####################
    def reward_inference(self, next_critic_backward_obs: torch.Tensor, reward: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
        num_batches = int(np.ceil(next_critic_backward_obs.shape[0] / self.cfg.inference_batch_size))
        z = 0
        wr = reward if weight is None else reward * weight
        for i in range(num_batches):
            start_idx, end_idx = i * self.cfg.inference_batch_size, (i + 1) * self.cfg.inference_batch_size
            B = self.backward_map(critic_backward_obs=next_critic_backward_obs[start_idx:end_idx].to(self.cfg.device))
            z += torch.matmul(wr[start_idx:end_idx].to(self.cfg.device).T, B)
        return self.project_z(z)

    def reward_wr_inference(self, next_critic_backward_obs: torch.Tensor, reward: torch.Tensor) -> torch.Tensor:
        return self.reward_inference(next_critic_backward_obs=next_critic_backward_obs, reward=reward, weight=F.softmax(10 * reward, dim=0))

    def goal_inference(self, target_critic_backward_obs: torch.Tensor) -> torch.Tensor:
        z = self.backward_map(critic_backward_obs=target_critic_backward_obs)
        return self.project_z(z)

    def tracking_inference(self, next_critic_backward_obs: torch.Tensor) -> torch.Tensor:
        z = self.backward_map(critic_backward_obs=next_critic_backward_obs)
        for step in range(z.shape[0]):
            end_idx = min(step + self.cfg.seq_length, z.shape[0])
            z[step] = z[step:end_idx].mean(dim=0)
        return self.project_z(z)
