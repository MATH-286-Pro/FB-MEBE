import torch
import torch.nn as nn
from pathlib import Path
import omegaconf as omgcf
from . import nn_models as meta
import math
import torch.nn.functional as F

from fb_agent.checkpoint import migrate_model_config, migrate_policy_checkpoint

class FBPolicyLoader:

    def __init__(self, path: str, device: str = 'cpu'):
        self.device = str(torch.device(device))

        model_path = Path(path)
        config_path = model_path.parent.parent / 'hydra_config.yaml'
        
        # 用 OmegaConf 加载 hydra 配置文件
        hydra_config = omgcf.OmegaConf.load(str(config_path))
        omgcf.OmegaConf.resolve(hydra_config)

        # 获取配置
        hydra_config.agent.model = migrate_model_config(config=hydra_config.agent.model)
        self.agent_cfg = hydra_config.agent
        self.model_cfg = hydra_config.agent.model


        # 创建网络结构
        actor_obs_dim = self.model_cfg.actor_obs_dim
        critic_backward_obs_dim = self.model_cfg.critic_backward_obs_dim
        action_dim = self.model_cfg.action_dim
        archi      = self.model_cfg.archi

        self._backward_map = meta.build_backward(input_dim=critic_backward_obs_dim, z_dim=archi.z_dim, cfg=archi.b)
        self._actor = meta.build_actor(input_dim=actor_obs_dim, z_dim=archi.z_dim, action_dim=action_dim, cfg=archi.actor)
        self._actor_obs_normalizer = nn.BatchNorm1d(num_features=actor_obs_dim)
        self._critic_backward_obs_normalizer = nn.BatchNorm1d(num_features=critic_backward_obs_dim)

        # 加载 checkpoint
        self.checkpoint = migrate_policy_checkpoint(checkpoint=torch.load(
            f=model_path,
            weights_only=True,
            map_location=self.device,
        ))
        self._backward_map.load_state_dict(state_dict=self.checkpoint['backward_map'])
        self._actor.load_state_dict(self.checkpoint['actor'])
        
        # 对于 normalizer，只加载统计信息（running_mean, running_var）
        actor_obs_normalizer_state = self.checkpoint['actor_obs_normalizer']
        self._actor_obs_normalizer.running_mean.copy_(other=actor_obs_normalizer_state['running_mean'])
        self._actor_obs_normalizer.running_var.copy_(other=actor_obs_normalizer_state['running_var'])
        
        critic_backward_obs_normalizer_state = self.checkpoint['critic_backward_obs_normalizer']
        self._critic_backward_obs_normalizer.running_mean.copy_(other=critic_backward_obs_normalizer_state['running_mean'])
        self._critic_backward_obs_normalizer.running_var.copy_(other=critic_backward_obs_normalizer_state['running_var'])

        # 移动到指定设备
        self._backward_map   = self._backward_map.to(self.device)
        self._actor          = self._actor.to(self.device)
        self._actor_obs_normalizer = self._actor_obs_normalizer.to(device=self.device)
        self._critic_backward_obs_normalizer   = self._critic_backward_obs_normalizer.to(device=self.device)

        # 评估模式
        self._backward_map.eval()
        self._actor.eval()
        self._actor_obs_normalizer.eval()
        self._critic_backward_obs_normalizer.eval()
    
    # 访问接口
    @torch.no_grad()
    def actor(self, actor_obs: torch.Tensor, z: torch.Tensor, std: float):
        return self._actor(obs=self._actor_obs_normalizer(input=actor_obs), z=z, std=std)
    
    @torch.no_grad()
    def backward_map(self, critic_backward_obs: torch.Tensor):
        return self._backward_map(x=self._critic_backward_obs_normalizer(input=critic_backward_obs))
    
    @torch.no_grad()
    def act(self, actor_obs: torch.Tensor, z: torch.Tensor, mean: bool = True) -> torch.Tensor:
        dist = self.actor(actor_obs=actor_obs, z=z, std=self.model_cfg.actor_std)
        if mean:
            return dist.mean
        return dist.sample()
    
    @torch.no_grad()
    def __call__(self, actor_obs: torch.Tensor, z: torch.Tensor, mean: bool = True) -> torch.Tensor:
        return self.act(actor_obs=actor_obs, z=z, mean=mean)

    @torch.no_grad()
    def reward_inference(self, backward_embeddings: torch.Tensor, reward: torch.Tensor) -> torch.Tensor:

        if len(reward.shape) == 1:
            reward = reward.unsqueeze(-1)

        Z    = torch.matmul(reward.T, backward_embeddings)
        Z    = math.sqrt(Z.shape[-1]) * F.normalize(Z, dim=-1) 
        return Z
    
    ###############################################################
    @torch.no_grad()
    def refresh_z(self, z: torch.Tensor | None, step_count: torch.Tensor) -> torch.Tensor:

        # get mask for environmets where we need to change z
        if z is not None:
            mask_reset_z = step_count % self.agent_cfg.train.update_z_every_step == 0
            new_z = self.sample_z(z.shape[0], device=self.device)
            z = torch.where(mask_reset_z, new_z, z.to(self.device))
        else:
            z = self.sample_z(step_count.shape[0], device=self.device)
        return z
    
    ######################## convinient tools ####################
    def sample_z(self, size: int, device: str = "cpu") -> torch.Tensor:
        z = torch.randn((size, self.agent_cfg.model.archi.z_dim), dtype=torch.float32, device=device)
        return self.project_z(z)

    def project_z(self, z):
        if self.agent_cfg.model.archi.norm_z:
            z = math.sqrt(z.shape[-1]) * F.normalize(z, dim=-1)
        return z
