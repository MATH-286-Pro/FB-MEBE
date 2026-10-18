"""Isaac Lab manager-based environment adapter for FB training."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy

import torch

from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg


def _never_terminate(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Disabled termination term used during fixed-length FB evaluation."""

    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


class FbManagerBasedRLEnv(ManagerBasedRLEnv):
    """Manager-based environment exposing FB-compatible metrics and commands.

    The simulator behavior stays in the upstream ``ManagerBasedRLEnv``.  This
    adapter only provides the small compatibility surface used by the existing
    FB evaluation code.
    """

    def __init__(
        self,
        cfg: ManagerBasedRLEnvCfg,
        render_mode: str | None = None,
        normalize_observation: bool = False,
        **kwargs,
    ):
        # Normalization belongs in the algorithm wrapper.  The keyword is
        # accepted for compatibility with the existing FB launcher.
        self.normalize_observation = normalize_observation
        self._fixed_velocity_command: torch.Tensor | None = None
        self._fb_is_eval_mode = False
        self._termination_type = "contact"
        super().__init__(cfg=cfg, render_mode=render_mode, **kwargs)

        # Compatibility aliases used by older evaluation and visualization code.
        self._robot = self.scene["robot"]
        self._contact_sensor = self.scene.sensors["contact_forces"]
        self._illegal_contact_cfg = deepcopy(self.termination_manager.get_term_cfg("illegal_contact"))
        self._reg_reward = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._fb_reward_metrics: dict[str, torch.Tensor] = {}
        self._fb_env_metrics: dict[str, torch.Tensor] = {}

    def set_debug_vis(self, debug_vis: bool):
        """Toggle command markers through Isaac Lab's command manager.

        FB training and playback call this environment-level interface when
        entering and leaving evaluation, including headless video recording.
        """

        self.command_manager.set_debug_vis(debug_vis=debug_vis)

    @property
    def desired_velocity(self) -> torch.Tensor:
        """Return the representative velocity command used for evaluation."""

        if self._fixed_velocity_command is not None:
            return self._fixed_velocity_command[0].clone()
        return self.command_manager.get_command("base_velocity")[0].clone()

    @desired_velocity.setter
    def desired_velocity(self, value: torch.Tensor | Sequence[float]):
        self.set_velocity_command(value)

    def set_velocity_command(self, value: torch.Tensor | Sequence[float] | None):
        """Fix the command for every environment, or resume random sampling."""

        if value is None:
            self._fixed_velocity_command = None
            return
        command = torch.as_tensor(value, device=self.device, dtype=torch.float32)
        if command.shape == (3,):
            command = command.unsqueeze(0).expand(self.num_envs, -1).clone()
        elif command.shape != (self.num_envs, 3):
            raise ValueError(
                "Velocity command must have shape (3,) or "
                f"({self.num_envs}, 3), received {tuple(command.shape)}."
            )
        self._fixed_velocity_command = command.clone()
        self._apply_fixed_velocity_command()

    def _apply_fixed_velocity_command(self):
        if self._fixed_velocity_command is None or not hasattr(self, "command_manager"):
            return
        command_term = self.command_manager.get_term("base_velocity")
        command_term.command[:] = self._fixed_velocity_command

    @property
    def _commands(self) -> torch.Tensor:
        """Legacy alias for the manager-owned velocity command tensor."""

        return self.command_manager.get_command("base_velocity")

    @property
    def _is_eval_mode(self) -> bool:
        return self._fb_is_eval_mode

    @_is_eval_mode.setter
    def _is_eval_mode(self, enabled: bool):
        self._fb_is_eval_mode = bool(enabled)
        if not hasattr(self, "command_manager"):
            return
        if enabled:
            self.set_velocity_command(self._commands)
        else:
            self.set_velocity_command(None)

    @property
    def termination_type(self) -> str:
        return self._termination_type

    @termination_type.setter
    def termination_type(self, value: str):
        if value not in {"contact", "contact_delay", "none"}:
            raise ValueError(f"Unknown termination condition: {value}")
        self._termination_type = value
        if not hasattr(self, "termination_manager") or not hasattr(self, "_illegal_contact_cfg"):
            return

        term_cfg = deepcopy(self._illegal_contact_cfg)
        if value == "none":
            term_cfg.func = _never_terminate
            term_cfg.params = {}
        self.termination_manager.set_term_cfg("illegal_contact", term_cfg)

    def reset(
        self,
        seed: int | None = None,
        env_ids: Sequence[int] | None = None,
        options: dict | None = None,
    ):
        observations, extras = super().reset(seed=seed, env_ids=env_ids, options=options)
        self._apply_fixed_velocity_command()
        return observations, extras

    def step(self, action: torch.Tensor):
        # Ensure rewards are evaluated against a user-selected command even if
        # the command manager resampled on the previous step.
        self._apply_fixed_velocity_command()
        observations, _, terminated, truncated, extras = super().step(action)
        self._apply_fixed_velocity_command()

        # Isaac Lab's RewardManager scales the aggregate by step_dt.  The FB
        # trainer consumes the unscaled task term and regularization separately.
        step_rewards = self.reward_manager._step_reward
        term_index = {name: index for index, name in enumerate(self.reward_manager.active_terms)}
        reward = step_rewards[:, term_index["locomotion"]].clone()
        self._reg_reward = sum(
            (step_rewards[:, term_index[name]] for name in ("joint_acc", "action_rate", "feet_slide")),
            start=torch.zeros_like(reward),
        )

        self._fb_env_metrics["reward_reg"] = self._reg_reward
        self._fb_env_metrics["reset_percent"] = (terminated | truncated).float() * 100.0
        extras["rew_dict"] = {name: value.clone() for name, value in self._fb_reward_metrics.items()}
        return observations, reward, terminated, truncated, extras

    def get_reg_reward(self) -> torch.Tensor:
        """Return the regularization reward separately from the FB task reward."""

        return self._reg_reward

    def get_env_metrics(self) -> dict[str, torch.Tensor]:
        """Return scalar metrics consumed by the legacy FB logger."""

        # The legacy FB training logger consumes scalar values.  Its evaluation
        # logger accepts the same scalars and broadcasts them to each selected
        # environment, matching the contract of the original Direct Go2 task.
        return {name: value.detach().float().mean().clone() for name, value in self._fb_env_metrics.items()}
