# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

import dataclasses
import math
import torch
import torch.nn.functional as F
from typing import Dict, Tuple

from .model import FBModel, config_from_dict
from ..nn_models import weight_init, _soft_update_params, eval_mode
from ..misc.zbuffer import ZBuffer
from pathlib import Path
import json
import safetensors

########### user define config start ############
from fb_agent.config import AGENT_CFG, MODEL_CFG, TRAIN_CFG
from fb_agent.density_estimator.agent_normalizing_flow import NF_AGENT
########### user define config end   ############

torch._inductor.config.pattern_matcher = False

@dataclasses.dataclass
class GOAL_RANGE:
    vx = [-1.8, +1.8]
    vy = [-1.3, +1.3]
    vz = [-1.0, +1.0]
    wx = [-0.3, +0.3]
    wy = [-0.3, +0.3]
    wz = [-2.0, +2.0]

class FBAgent:
    def __init__(self, **kwargs):
        for role in ("forward", "backward"):
            legacy_name = f"fb_td_{role}_clip_grad_norm"
            if kwargs.get("train", {}).get(legacy_name) is not None:
                raise ValueError(f"train.{legacy_name} clipped only fb_offdiag; use train.fb_main_{role}_clip_grad_norm to clip fb_offdiag + fb_diag together")
        self.cfg = config_from_dict(kwargs, AGENT_CFG)
        for name in ("fb_main_forward_clip_grad_norm", "fb_main_backward_clip_grad_norm"):
            limit = getattr(self.cfg.train, name)
            if limit is not None and (not math.isfinite(limit) or limit <= 0):
                raise ValueError(f"train.{name} must be a finite positive value or null")
        self.cfg.train.fb_target_tau = float(min(max(self.cfg.train.fb_target_tau, 0), 1))
        self._model = FBModel(**dataclasses.asdict(self.cfg.model))
        self.setup_training()
        self.setup_compile()
        self._model.to(self.cfg.model.device)

        self.estimator = NF_AGENT(
            cfg = self.cfg,
            goal_indices = [0, 1],
            update_freq  = 1000,
            goal_range   = [GOAL_RANGE.vx,
                            GOAL_RANGE.vy],
            device = self.cfg.model.device,
        )

        self.t = 0
        self.update_actor_freq = 2

    @property
    def device(self):
        return self._model.cfg.device

    
    def reward_inference(self, next_critic_backward_obs: torch.Tensor, reward: torch.Tensor) -> torch.Tensor:
        return self._model.reward_inference(next_critic_backward_obs=next_critic_backward_obs, reward=reward, weight=None)

    def setup_training(self) -> None:
        self._model.train(True)
        self._model.requires_grad_(True)
        self._model.apply(weight_init)
        self._model._prepare_for_train()  # ensure that target nets are initialized after applying the weights

        self.backward_optimizer = torch.optim.Adam(
            self._model._backward_map.parameters(),
            lr=self.cfg.train.lr_b,
            capturable=self.cfg.cudagraphs and not self.cfg.compile,
            weight_decay=self.cfg.train.weight_decay,
        )
        self.forward_optimizer = torch.optim.Adam(
            self._model._forward_map.parameters(),
            lr=self.cfg.train.lr_f,
            capturable=self.cfg.cudagraphs and not self.cfg.compile,
            weight_decay=self.cfg.train.weight_decay,
        )
        self.actor_optimizer = torch.optim.Adam(
            self._model._actor.parameters(),
            lr=self.cfg.train.lr_actor,
            capturable=self.cfg.cudagraphs and not self.cfg.compile,
            weight_decay=self.cfg.train.weight_decay,
        )

        if self.cfg.model.archi.critic.enable:
            self.critic_optimizer = torch.optim.Adam(
                self._model._critic.parameters(),
                lr=self.cfg.train.lr_critic,
                capturable=self.cfg.cudagraphs and not self.cfg.compile,
                weight_decay=self.cfg.train.weight_decay,
            )

        # prepare parameter list
        self._forward_map_paramlist = tuple(x for x in self._model._forward_map.parameters())
        self._target_forward_map_paramlist = tuple(x for x in self._model._target_forward_map.parameters())
        self._backward_map_paramlist = tuple(x for x in self._model._backward_map.parameters())
        self._target_backward_map_paramlist = tuple(x for x in self._model._target_backward_map.parameters())

        if self.cfg.model.archi.critic.enable:
            self._critic_paramlist = tuple(x for x in self._model._critic.parameters())
            self._target_critic_paramlist = tuple(x for x in self._model._target_critic.parameters())

        # precompute some useful variables
        self.off_diag = 1 - torch.eye(self.cfg.train.batch_size, self.cfg.train.batch_size, device=self.device)
        self.off_diag_sum = self.off_diag.sum()

        self.z_buffer = ZBuffer(self.cfg.train.z_buffer_size, self.cfg.model.archi.z_dim, self.cfg.model.device)

    def setup_compile(self):
        print(f"compile {self.cfg.compile}")
        if self.cfg.compile:
            if self.cfg.train.fb_main_forward_clip_grad_norm is not None or self.cfg.train.fb_main_backward_clip_grad_norm is not None:
                # AOTAutograd must keep saved buffers for the second backward.
                # This process-wide compiler option is only changed when FB-main
                # clipping is enabled; older Torch versions have no donation flag.
                import torch._functorch.config as functorch_config
                if hasattr(functorch_config, "donated_buffer"):
                    functorch_config.donated_buffer = False
            mode = "reduce-overhead" if not self.cfg.cudagraphs else None
            print(f"compiling with mode '{mode}'")
            self.update_fb = torch.compile(self.update_fb, mode=mode)  # use fullgraph=True to debug for graph breaks
            self.update_actor = torch.compile(self.update_actor, mode=mode)  # use fullgraph=True to debug for graph breaks
            # self.sample_mixed_z = torch.compile(self.sample_mixed_z, mode=mode, fullgraph=True)

            if self.cfg.model.archi.critic.enable:
                self.update_critic = torch.compile(self.update_critic, mode=mode)

        print(f"cudagraphs {self.cfg.cudagraphs}")
        if self.cfg.cudagraphs:
            from tensordict.nn import CudaGraphModule

            self.update_fb = CudaGraphModule(self.update_fb, warmup=5)
            self.update_actor = CudaGraphModule(self.update_actor, warmup=5)

            if self.cfg.model.archi.critic.enable:
                self.update_critic = CudaGraphModule(self.update_critic, warmup=5)

    def act(self, actor_obs: torch.Tensor, z: torch.Tensor, mean: bool = True) -> torch.Tensor:
        return self._model.act(actor_obs=actor_obs, z=z, mean=mean)

    @torch.no_grad()
    def sample_mixed_z(self):
        # samples a batch from the z distribution used to update the networks
        num_explore_sample = int(self.cfg.train.train_goal_ratio * self.cfg.train.batch_size)
        num_random_sample = self.cfg.train.batch_size - num_explore_sample

        # reverse sample
        sampled_critic_backward_obs = self.estimator.inverse_sample_from_buffer(num_samples=num_explore_sample)
        z_exp = self._model.backward_map(critic_backward_obs=sampled_critic_backward_obs)

        # random sample
        z_random = self._model.sample_z(num_random_sample, device=self.device)

        # mix
        z = torch.cat([z_exp, z_random], dim=0)

        return z

    def update(self, replay_buffer, step: int) -> Dict[str, torch.Tensor]:
        batch = replay_buffer["train"].sample(self.cfg.train.batch_size)

        observations, action, next_observations, terminated, reward_reg = (
            batch["observation"],
            batch["action"],
            batch["next"]["observation"],
            batch["next"]["terminated"],
            batch["next"]["reward_reg"], # r(s,a) is the reg_reward of s', so should use next
        )
        discount = self.cfg.train.discount * ~terminated

        # use obs without noise to update normalizer
        self._model._actor_obs_normalizer(input=observations['actor_obs'])
        self._model._critic_forward_obs_normalizer(input=observations['critic_F_obs'])
        self._model._critic_backward_obs_normalizer(input=observations['critic_B_obs'])
        self._model._critic_reg_obs_normalizer(input=observations['critic_reg_obs'])

        self._model._actor_obs_normalizer(input=next_observations['actor_obs'])
        self._model._critic_forward_obs_normalizer(input=next_observations['critic_F_obs'])
        self._model._critic_backward_obs_normalizer(input=next_observations['critic_B_obs'])
        self._model._critic_reg_obs_normalizer(input=next_observations['critic_reg_obs'])

        normalized_observations = {
            "actor_obs": self._model.normalize_actor_obs(actor_obs=observations['actor_obs']),
            "critic_F_obs": self._model.normalize_critic_forward_obs(critic_forward_obs=observations['critic_F_obs']),
            "critic_B_obs": self._model.normalize_critic_backward_obs(critic_backward_obs=observations['critic_B_obs']),
            "critic_reg_obs": self._model.normalize_critic_reg_obs(critic_reg_obs=observations['critic_reg_obs']),
        }
        normalized_next_observations = {
            "actor_obs": self._model.normalize_actor_obs(actor_obs=next_observations['actor_obs']),
            "critic_F_obs": self._model.normalize_critic_forward_obs(critic_forward_obs=next_observations['critic_F_obs']),
            "critic_B_obs": self._model.normalize_critic_backward_obs(critic_backward_obs=next_observations['critic_B_obs']),
            "critic_reg_obs": self._model.normalize_critic_reg_obs(critic_reg_obs=next_observations['critic_reg_obs']),
        }

        # Keep normalized observations separate from the replay buffer inputs.

        # filter out data with [gz > -0.93]
        gz = observations['critic_B_obs'][:, 8]
        valid_mask = gz <= -0.93
        if valid_mask.any():
            self.estimator.observe(critic_backward_obs=observations['critic_B_obs'][valid_mask])

        torch.compiler.cudagraph_mark_step_begin()
        z = self.sample_mixed_z().clone()
        self.z_buffer.add(z)

        q_loss_coef = self.cfg.train.q_loss_coef if self.cfg.train.q_loss_coef > 0 else None
        clip_grad_norm = self.cfg.train.clip_grad_norm
        if clip_grad_norm is not None and clip_grad_norm <= 0:
            clip_grad_norm = None

        torch.compiler.cudagraph_mark_step_begin()
        metrics = self.update_fb(
            normalized_observations=normalized_observations,
            action=action,
            discount=discount,
            normalized_next_observations=normalized_next_observations,
            normalized_next_critic_backward_obs=normalized_next_observations['critic_B_obs'],
            z=z,
            q_loss_coef=q_loss_coef,
            clip_grad_norm=clip_grad_norm,
        )

        if self.cfg.model.archi.critic.enable:
            metrics.update(
                self.update_critic(
                    normalized_observations=normalized_observations,
                    action=action,
                    discount=discount,
                    normalized_next_observations=normalized_next_observations,
                    z=z,
                    reward_reg=reward_reg,
                    clip_grad_norm=clip_grad_norm,
                )
            )

        self.t += 1
        if self.t % self.update_actor_freq == 0:
            metrics.update(
                self.update_actor(
                    normalized_observations=normalized_observations,
                    action=action,
                    z=z,
                    clip_grad_norm=clip_grad_norm,
                )
            )
            self.t = 0

        with torch.no_grad():
            _soft_update_params(self._forward_map_paramlist, self._target_forward_map_paramlist, self.cfg.train.fb_target_tau)
            _soft_update_params(self._backward_map_paramlist, self._target_backward_map_paramlist, self.cfg.train.fb_target_tau)

            if self.cfg.model.archi.critic.enable:
                _soft_update_params(self._critic_paramlist, self._target_critic_paramlist, self.cfg.train.fb_target_tau)

        return metrics

    def update_fb(
        self,
        normalized_observations: dict[str, torch.Tensor],
        action: torch.Tensor,
        discount: torch.Tensor,
        normalized_next_observations: dict[str, torch.Tensor],
        normalized_next_critic_backward_obs: torch.Tensor,
        z: torch.Tensor,
        q_loss_coef: float | None,
        clip_grad_norm: float | None,
    ) -> Dict[str, torch.Tensor]:
        with torch.no_grad():
            dist = self._model._actor(obs=normalized_next_observations['actor_obs'], z=z, std=self._model.cfg.actor_std)
            next_action = dist.sample(clip=self.cfg.train.stddev_clip)
            target_Fs = self._model._target_forward_map(obs=normalized_next_observations['critic_F_obs'], z=z, action=next_action)  # num_parallel x batch x z_dim
            target_B = self._model._target_backward_map(x=normalized_next_critic_backward_obs)  # batch x z_dim
            target_Ms = torch.matmul(target_Fs, target_B.T)  # num_parallel x batch x batch
            _, _, target_M = self.get_targets_uncertainty(target_Ms, self.cfg.train.fb_pessimism_penalty)  # batch x batch

        # compute FB loss
        Fs = self._model._forward_map(obs=normalized_observations['critic_F_obs'], z=z, action=action)  # num_parallel x batch x z_dim
        B = self._model._backward_map(x=normalized_next_critic_backward_obs)  # batch x z_dim
        Ms = torch.matmul(Fs, B.T)  # num_parallel x batch x batch

        diff = Ms - discount * target_M  # num_parallel x batch x batch
        fb_offdiag = 0.5 * (diff * self.off_diag).pow(2).sum() / self.off_diag_sum
        fb_diag = -torch.diagonal(Ms, dim1=1, dim2=2).mean() * Ms.shape[0]
        fb_main_loss = fb_offdiag + fb_diag

        # compute orthonormality loss for backward embedding
        Cov = torch.matmul(B, B.T)
        orth_loss_diag = -Cov.diag().mean()
        orth_loss_offdiag = 0.5 * (Cov * self.off_diag).pow(2).sum() / self.off_diag_sum
        orth_loss = orth_loss_offdiag + orth_loss_diag
        fb_loss = fb_main_loss + self.cfg.train.ortho_coef * orth_loss

        q_loss = torch.zeros(1, device=z.device, dtype=z.dtype)
        if q_loss_coef is not None:
            with torch.no_grad():
                next_Qs = (target_Fs * z).sum(dim=-1)  # num_parallel x batch
                _, _, next_Q = self.get_targets_uncertainty(next_Qs, self.cfg.train.fb_pessimism_penalty)  # batch
                cov = torch.matmul(B.T, B) / B.shape[0]  # z_dim x z_dim
                inv_cov = torch.inverse(cov)  # z_dim x z_dim
                implicit_reward = (torch.matmul(B, inv_cov) * z).sum(dim=-1)  # batch
                target_Q = implicit_reward.detach() + discount.squeeze() * next_Q  # batch
                expanded_targets = target_Q.expand(Fs.shape[0], -1)
            Qs = (Fs * z).sum(dim=-1)  # num_parallel x batch
            q_loss = 0.5 * Fs.shape[0] * F.mse_loss(Qs, expanded_targets)
            fb_loss += q_loss_coef * q_loss

        # optimize FB
        self.forward_optimizer.zero_grad(set_to_none=True)
        self.backward_optimizer.zero_grad(set_to_none=True)
        fb_main_clip_metrics = {}
        if self.cfg.train.fb_main_forward_clip_grad_norm is not None or self.cfg.train.fb_main_backward_clip_grad_norm is not None:
            auxiliary_loss = self.cfg.train.ortho_coef * orth_loss
            if q_loss_coef is not None:
                auxiliary_loss = auxiliary_loss + q_loss_coef * q_loss
            fb_main_clip_metrics = self._backward_fb_with_main_clipping(main_loss=fb_main_loss, auxiliary_loss=auxiliary_loss)
        else:
            fb_loss.backward()
        
        # 记录梯度绝对值大小（在 clip 之前）
        with torch.no_grad():
            forward_grad_norms  = []
            backward_grad_norms = []
            for p in self._model._forward_map.parameters():
                if p.grad is not None:
                    forward_grad_norms.append(p.grad.abs().mean())
            for p in self._model._backward_map.parameters():
                if p.grad is not None:
                    backward_grad_norms.append(p.grad.abs().mean())
            
            forward_grad_abs_mean  = sum(forward_grad_norms) / len(forward_grad_norms) if forward_grad_norms else 0.0
            backward_grad_abs_mean = sum(backward_grad_norms) / len(backward_grad_norms) if backward_grad_norms else 0.0
            forward_grad_abs_max   = max(forward_grad_norms) if forward_grad_norms else 0.0
            backward_grad_abs_max  = max(backward_grad_norms) if backward_grad_norms else 0.0
        
        if clip_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(self._model._forward_map.parameters(), clip_grad_norm)
            torch.nn.utils.clip_grad_norm_(self._model._backward_map.parameters(), clip_grad_norm)
        self.forward_optimizer.step()
        self.backward_optimizer.step()

        with torch.no_grad():
            output_metrics = {
                "target_M": target_M.mean(),
                "M1": Ms[0].mean(),
                "F1": Fs[0].mean(),
                "B": B.mean(),
                "B_norm": torch.norm(B, dim=-1).mean(),
                "z_norm": torch.norm(z, dim=-1).mean(),
                "fb_loss": fb_loss,
                "fb_main_loss": fb_main_loss,
                "fb_diag": fb_diag,
                "fb_offdiag": fb_offdiag,
                "fb_q_loss": q_loss,
                "orth_loss": orth_loss,
                "orth_loss_diag": orth_loss_diag,
                "orth_loss_offdiag": orth_loss_offdiag,
                "forward_grad_abs_mean": forward_grad_abs_mean,
                "forward_grad_abs_max": forward_grad_abs_max,
                "backward_grad_abs_mean": backward_grad_abs_mean,
                "backward_grad_abs_max": backward_grad_abs_max,
            }
        output_metrics.update(fb_main_clip_metrics)
        return output_metrics

    @torch.compiler.disable
    def _backward_fb_with_main_clipping(self, main_loss, auxiliary_loss):
        """Accumulate clipped FB (offdiag + diag) plus auxiliary gradients into .grad.

        The caller clears gradients first and applies any final aggregate clipping
        afterwards. Norms are over all parameters of each selected network.
        Keep gradient-buffer orchestration eager; the forward and its generated
        backward kernels remain compiled by the surrounding update_fb function.
        """
        main_loss.backward(retain_graph=True)
        metrics = {}
        for role, parameters, limit in (
            ("forward", self._forward_map_paramlist, self.cfg.train.fb_main_forward_clip_grad_norm),
            ("backward", self._backward_map_paramlist, self.cfg.train.fb_main_backward_clip_grad_norm),
        ):
            if limit is not None:
                before = torch.nn.utils.clip_grad_norm_(parameters=parameters, max_norm=limit)
                metrics[f"fb_main_{role}_grad_l2_before_clip"] = before.detach().clone()
                metrics[f"fb_main_{role}_grad_l2_after_clip"] = torch.stack(tensors=[p.grad.detach().float().square().sum() for p in parameters if p.grad is not None]).sum().sqrt()
                metrics[f"fb_main_{role}_clip_scale"] = (limit / (before.detach() + 1e-6)).clamp(max=1.0).clone()
        # Reuse the forward graph. No subtraction of a potentially huge FB-main
        # gradient from the total, which would lose small auxiliary contributions.
        auxiliary_loss.backward()
        return metrics

    def update_actor(
        self,
        normalized_observations: dict[str, torch.Tensor],
        action: torch.Tensor,
        z: torch.Tensor,
        clip_grad_norm: float | None,
    ) -> Dict[str, torch.Tensor]:
        return self.update_td3_actor(normalized_observations=normalized_observations, z=z, clip_grad_norm=clip_grad_norm)

    def update_td3_actor(self, normalized_observations: dict[str, torch.Tensor], z: torch.Tensor, clip_grad_norm: float | None) -> Dict[str, torch.Tensor]:

        metrics = {}

        dist = self._model._actor(obs=normalized_observations['actor_obs'], z=z, std=self._model.cfg.actor_std)
        action = dist.sample(clip=self.cfg.train.stddev_clip)
        Fs = self._model._forward_map(obs=normalized_observations['critic_F_obs'], z=z, action=action)  # num_parallel x batch x z_dim
        Qs_fb = (Fs * z).sum(-1)  # num_parallel x batch
        _, _, Q_fb = self.get_targets_uncertainty(Qs_fb, self.cfg.train.actor_pessimism_penalty)  # batch
        actor_loss = -Q_fb.mean()
        metrics["actor_loss_fb"] = actor_loss.detach().clone()

        if self.cfg.model.archi.critic.enable:
            Qs_critic = self._model._critic(obs=normalized_observations['critic_reg_obs'], action=action)  # with grad
            _, _, Q_critic = self.get_targets_uncertainty(Qs_critic, self.cfg.train.critic_pessimism_penalty)
            
            actor_loss -= Q_critic.mean() * self.cfg.train.reg_coeff
            metrics["actor_loss_critic"] = -(Q_critic.mean() * self.cfg.train.reg_coeff).detach().clone()

        # optimize actor
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        if clip_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(self._model._actor.parameters(), clip_grad_norm)
        self.actor_optimizer.step()

        metrics["actor_loss"] = actor_loss.detach().clone()
        return metrics

    def update_critic(
            self,
            normalized_observations: dict[str, torch.Tensor],
            action: torch.Tensor,
            discount: torch.Tensor,
            normalized_next_observations: dict[str, torch.Tensor],
            z: torch.Tensor,
            reward_reg: torch.Tensor,
            clip_grad_norm: float | None,
        ) -> Dict[str, torch.Tensor]:

        num_parallel = self.cfg.model.archi.critic.num_parallel

        with torch.no_grad():
            dist = self._model._actor(obs=normalized_next_observations['actor_obs'], z=z, std=self.cfg.model.actor_std)
            next_action = dist.sample(clip=self.cfg.train.stddev_clip)
            next_Qs = self._model._target_critic(obs=normalized_next_observations['critic_reg_obs'], action=next_action)
            Q_mean, Q_unc, next_Q = self.get_targets_uncertainty(next_Qs, self.cfg.train.critic_pessimism_penalty)

            target_Q = reward_reg + discount * next_Q
            target_Qs = target_Q.expand(num_parallel, -1, -1)

        Qs = self._model._critic(obs=normalized_observations['critic_reg_obs'], action=action)  # with grad
        critic_loss = 0.5 * num_parallel * F.mse_loss(Qs, target_Qs)

        # optimize critic
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        
        # 记录 critic 梯度绝对值大小
        with torch.no_grad():
            critic_grad_norms = []
            for p in self._model._critic.parameters():
                if p.grad is not None:
                    critic_grad_norms.append(p.grad.abs().mean())
            
            critic_grad_abs_mean = sum(critic_grad_norms) / len(critic_grad_norms) if critic_grad_norms else 0.0
            critic_grad_abs_max = max(critic_grad_norms) if critic_grad_norms else 0.0
        
        if clip_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(self._model._critic.parameters(), clip_grad_norm)
        self.critic_optimizer.step()

        with torch.no_grad():
            output_metrics = {
                "target_Q_reg": target_Q.mean().detach(),
                "Q_reg_1": Q_mean.mean().detach(),
                "unc_Q_reg": Q_unc.mean().detach(),
                "critic_loss": critic_loss.mean().detach(),
                "mean_reg_reward": reward_reg.mean().detach(),
                "critic_grad_abs_mean": critic_grad_abs_mean,
                "critic_grad_abs_max": critic_grad_abs_max,
            }
        
        return output_metrics



    def get_targets_uncertainty(
        self, preds: torch.Tensor, pessimism_penalty: torch.Tensor | float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dim = 0
        preds_mean = preds.mean(dim=dim)
        preds_uns = preds.unsqueeze(dim=dim)  # 1 x n_parallel x ...
        preds_uns2 = preds.unsqueeze(dim=dim + 1)  # n_parallel x 1 x ...
        preds_diffs = torch.abs(preds_uns - preds_uns2)  # n_parallel x n_parallel x ...
        num_parallel_scaling = preds.shape[dim] ** 2 - preds.shape[dim]
        preds_unc = (
            preds_diffs.sum(
                dim=(dim, dim + 1),
            )
            / num_parallel_scaling
        )
        return preds_mean, preds_unc, preds_mean - pessimism_penalty * preds_unc

    @torch.no_grad()
    def refresh_z(self, z: torch.Tensor | None, step_count: torch.Tensor) -> torch.Tensor:
        # get mask for environmets where we need to change z
        if z is not None:
            mask_reset_z = step_count % self.cfg.train.update_z_every_step == 0
            num_envs = z.shape[0]
            p_reverse = 0.8

            if num_envs > 0 and self.estimator.buffer.size > num_envs * 10:
                sampled_critic_backward_obs = self.estimator.inverse_sample_from_buffer(num_samples=num_envs)
                z_exp = self._model.backward_map(critic_backward_obs=sampled_critic_backward_obs)
                z_rnd = self._model.sample_z(num_envs, device=self.cfg.model.device)
                mix_mask = torch.rand((num_envs, 1), device=self.cfg.model.device) < p_reverse
                new_z = torch.where(mix_mask, z_exp, z_rnd)
            else:
                new_z = self._model.sample_z(z.shape[0], device=self.cfg.model.device)
            z = torch.where(mask_reset_z, new_z, z.to(self.cfg.model.device))
        else:
            z = self._model.sample_z(step_count.shape[0], device=self.cfg.model.device)
        return z
    

    def save(self, path: str):
        torch.save(
            obj={'actor': self._model._actor.state_dict(),
                'actor_obs_normalizer': self._model._actor_obs_normalizer.state_dict(),
                'backward_map': self._model._backward_map.state_dict(),
                'critic_backward_obs_normalizer': self._model._critic_backward_obs_normalizer.state_dict(),},
            f=path
        )
        print(f"Model saved to {path}")
