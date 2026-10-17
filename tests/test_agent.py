"""Exercise the learning package without a simulator or GPU."""

import dataclasses
import importlib.abc
from pathlib import Path
import sys
import tempfile
import unittest

import torch
from omegaconf import OmegaConf


class RejectSimulatorImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in {"isaaclab", "isaaclab_tasks", "isaacsim", "omni", "pxr", "rsl_rl"}:
            raise AssertionError(f"The agent must not import {fullname}")


sys.meta_path.insert(0, RejectSimulatorImports())
from fb_agent import AGENT_CFG, DictBuffer, FBAgent
from fb_agent.agent_crl.agent import FB_CRL_AGENT
from fb_agent.inference import FBPolicyLoader


def small_config():
    cfg = AGENT_CFG()
    cfg.train.batch_size = 4
    cfg.train.z_buffer_size = 16
    cfg.train.train_goal_ratio = 0.5
    cfg.model.policy_dim = 45
    cfg.model.obs_dim = 34
    cfg.model.goal_dim = 10
    cfg.model.critic_dim = 54
    cfg.model.action_dim = 12
    cfg.model.archi.z_dim = 8
    cfg.model.archi.critic.enable = True
    for network in (cfg.model.archi.f, cfg.model.archi.b, cfg.model.archi.actor, cfg.model.archi.critic):
        network.hidden_dim = 16
        network.hidden_layers = 1
    return cfg


class AgentTests(unittest.TestCase):
    def test_cpu_update_and_checkpoint(self):
        torch.set_num_threads(1)
        torch.manual_seed(seed=7)
        cfg = small_config()
        agent = FBAgent(**dataclasses.asdict(obj=cfg))
        observations = {
            name: torch.randn(size=(8, dim)) * 0.1
            for name, dim in (("policy", 45), ("obs", 34), ("goal", 10), ("critic", 54))
        }
        replay = DictBuffer(capacity=16, device="cpu")
        replay.extend(data={
            "observation": observations,
            "action": torch.randn(size=(8, 12)) * 0.1,
            "next": {
                "observation": observations,
                "terminated": torch.zeros(size=(8, 1), dtype=torch.bool),
                "reward_reg": torch.zeros(size=(8, 1)),
            },
        })
        agent.estimator.observe(goal_full=observations["goal"])
        before = next(agent._model._forward_map.parameters()).detach().clone()
        for step in range(2):
            metrics = agent.update(replay_buffer={"train": replay}, step=step)
            self.assertTrue(expr=metrics)
            for value in metrics.values():
                self.assertTrue(expr=torch.isfinite(input=torch.as_tensor(data=value)).all().item())
        self.assertFalse(expr=torch.equal(input=before, other=next(agent._model._forward_map.parameters())))
        agent._model.eval()
        z = agent._model.sample_z(size=8, device="cpu")
        expected = agent.act(obs=observations["policy"], z=z, mean=True)
        self.assertEqual(first=expected.shape, second=(8, 12))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "models").mkdir()
            path = root / "models/model.pt"
            OmegaConf.save(config=OmegaConf.create(obj={"agent": dataclasses.asdict(obj=cfg)}), f=root / "hydra_config.yaml")
            agent.save(path=str(path))
            loaded = FBPolicyLoader(path=str(path), device="cpu")
            actual = loaded.act(obs=observations["policy"], z=z, mean=True)
            torch.testing.assert_close(actual=actual, expected=expected)

    def test_crl_agent_remains_available(self):
        cfg = small_config()
        agent = FB_CRL_AGENT(agent_cfg=cfg)
        agent._model.eval()
        z = agent._model.sample_z(size=4, device="cpu")
        actions = agent.act(obs=torch.zeros(size=(4, 45)), z=z, mean=True)
        self.assertEqual(first=actions.shape, second=(4, 12))


if __name__ == "__main__":
    unittest.main()
