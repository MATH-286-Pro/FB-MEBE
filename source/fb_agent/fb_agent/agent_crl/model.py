from fb_agent.config import MODEL_CFG
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy

from . import fb_meta_module as meta
import math


########################################################################################################################
class eval_mode:
    def __init__(self, *models) -> None:
        self.models = models
        self.prev_states = []

    def __enter__(self) -> None:
        self.prev_states = []
        for model in self.models:
            self.prev_states.append(model.training)
            model.train(False)

    def __exit__(self, *args) -> None:
        for model, state in zip(self.models, self.prev_states):
            model.train(state)


class NORMALIZER_CLASS(nn.BatchNorm1d):
    @property
    def mean(self):
        return self.running_mean
    
    @property
    def std(self):
        return torch.sqrt(self.running_var)

########################################################################################################################
class FBModel(nn.Module):

    def __init__(self, model_cfg: MODEL_CFG):

        super().__init__()

        self.model_cfg = model_cfg

        self.actor_obs_dim = model_cfg.actor_obs_dim
        self.critic_forward_obs_dim = model_cfg.critic_forward_obs_dim
        self.critic_backward_obs_dim = model_cfg.critic_backward_obs_dim
        self.critic_reg_obs_dim = model_cfg.critic_reg_obs_dim
        self.action_dim = model_cfg.action_dim

        # obs normalizer
        self._actor_obs_normalizer = NORMALIZER_CLASS(num_features=self.actor_obs_dim, affine=False, momentum=model_cfg.momentum).to(device=model_cfg.device) if model_cfg.norm_obs else nn.Identity().to(model_cfg.device)
        self._critic_forward_obs_normalizer = NORMALIZER_CLASS(num_features=self.critic_forward_obs_dim,    affine=False, momentum=model_cfg.momentum).to(device=model_cfg.device) if model_cfg.norm_obs else nn.Identity().to(model_cfg.device)
        self._critic_backward_obs_normalizer = NORMALIZER_CLASS(num_features=self.critic_backward_obs_dim,   affine=False, momentum=model_cfg.momentum).to(device=model_cfg.device) if model_cfg.norm_obs else nn.Identity().to(model_cfg.device)
        self._critic_reg_obs_normalizer = NORMALIZER_CLASS(num_features=self.critic_reg_obs_dim, affine=False, momentum=model_cfg.momentum).to(device=model_cfg.device) if model_cfg.norm_obs else nn.Identity().to(model_cfg.device)

        # Forward Network
        self._forward_map = meta.ForwardMap(input_dim=self.critic_forward_obs_dim, z_dim = model_cfg.archi.z_dim, action_dim = self.action_dim, archi = model_cfg.archi.f).to(device=model_cfg.device)

        # Backward Network
        self._backward_map = meta.BackwardMap(input_dim = self.critic_backward_obs_dim, z_dim = model_cfg.archi.z_dim, archi = model_cfg.archi.b).to(device=model_cfg.device)

        # Actor Network
        self._actor = meta.Actor(input_dim = self.actor_obs_dim,
                                 z_dim       = model_cfg.archi.z_dim, 
                                 action_dim  = self.action_dim, 
                                 archi       = model_cfg.archi.actor).to(device=model_cfg.device)

        # Critic Network
        if self.model_cfg.archi.critic.enable:
            self._critic = meta.ForwardMap(input_dim=self.critic_reg_obs_dim, z_dim = model_cfg.archi.z_dim, action_dim = self.action_dim, archi = model_cfg.archi.critic).to(device=model_cfg.device)
            self._target_critic = copy.deepcopy(self._critic)
            self._target_critic.load_state_dict(self._critic.state_dict())

        self.train(False)
        self.requires_grad_(False)
        self.to(self.model_cfg.device)

    ####################################################################################################################
    def _prepare_for_train(self) -> None:
        # 创建 TARGET networks
        self._target_backward_map = copy.deepcopy(self._backward_map)
        self._target_forward_map  = copy.deepcopy(self._forward_map)

        self._target_forward_map.load_state_dict(self._forward_map.state_dict())
        self._target_backward_map.load_state_dict(self._backward_map.state_dict())

    def to(self, *args, **kwargs):
        device, _, _, _ = torch._C._nn._parse_to(*args, **kwargs) # type: ignore
        if device is not None:
            self.model_cfg.device = device.type  # type: ignore
        return super().to(*args, **kwargs)
    

    ###################### 便捷方法 ####################
    def sample_z(self, size: int, device: str = "cpu") -> torch.Tensor:
        z = torch.randn((size, self.model_cfg.archi.z_dim), dtype=torch.float32, device=device)
        return self.project_z(z)

    def project_z(self, z):
        if self.model_cfg.archi.norm_z:
            z = math.sqrt(z.shape[-1]) * F.normalize(z, dim=-1)
        return z

    ################ 网络相关 #################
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
    def forward_map(self, critic_forward_obs: torch.Tensor, z: torch.Tensor, action: torch.Tensor):
        """
        Args:
            critic_forward_obs: unnormalized observations for this network
        Returns:
            Forward critic embeddings after observation normalization.
        """
        return self._forward_map(obs=self.normalize_critic_forward_obs(critic_forward_obs=critic_forward_obs), z=z, action=action)

    @torch.no_grad()
    def target_forward_map(self, critic_forward_obs: torch.Tensor, z: torch.Tensor, action: torch.Tensor):
        return self._target_forward_map(obs=self.normalize_critic_forward_obs(critic_forward_obs=critic_forward_obs), z=z, action=action)

    @torch.no_grad()
    def backward_map(self, critic_backward_obs: torch.Tensor):
        """
        Args:
            critic_backward_obs: unnormalized observations for this network
        Returns:
            Backward critic embeddings after observation normalization.
        """
        return self._backward_map(x=self.normalize_critic_backward_obs(critic_backward_obs=critic_backward_obs))
    
    @torch.no_grad()
    def target_backward_map(self, critic_backward_obs: torch.Tensor):
        return self._target_backward_map(x=self.normalize_critic_backward_obs(critic_backward_obs=critic_backward_obs))

    @torch.no_grad()
    def actor(self, actor_obs: torch.Tensor, z: torch.Tensor, std: float):
        """
        Args:
            actor_obs: unnormalized observations for this network
        Returns:
            Action distribution after actor observation normalization.
        """
        return self._actor(obs=self.normalize_actor_obs(actor_obs=actor_obs), z=z, std=std)
    
    @torch.no_grad()
    def critic(self, critic_reg_obs: torch.Tensor, z: torch.Tensor, action: torch.Tensor):
        """
        Args:
            critic_reg_obs: unnormalized observations for this network
        Returns:
            Regularization values after observation normalization.
        """
        return self._critic(obs=self.normalize_critic_reg_obs(critic_reg_obs=critic_reg_obs), z=z, action=action)

    @torch.no_grad()
    def target_critic(self, critic_reg_obs: torch.Tensor, z: torch.Tensor, action: torch.Tensor):
        return self._target_critic(obs=self.normalize_critic_reg_obs(critic_reg_obs=critic_reg_obs), z=z, action=action)

    def act(self, actor_obs: torch.Tensor, z: torch.Tensor, mean: bool = True) -> torch.Tensor:
        """
        Args:
            actor_obs: unnormalized observations for this network
        """
        dist = self.actor(actor_obs=actor_obs, z=z, std=self.model_cfg.actor_std)
        if mean:
            return dist.mean
        return dist.sample()