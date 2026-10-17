"""Reuse the compatible PPO settings with a separate Go1 experiment name."""

from isaaclab.utils import configclass

from ...go2.agents.rsl_rl_ppo_cfg import FbGo2FlatPPORunnerCfg


@configclass
class FbGo1FlatPPORunnerCfg(FbGo2FlatPPORunnerCfg):
    experiment_name = "fb_go1_flat"
