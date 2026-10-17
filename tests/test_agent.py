"""Exercise the learning package without a simulator or GPU."""

import dataclasses
import importlib.abc
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch
from omegaconf import OmegaConf
from safetensors.torch import save_file


class RejectSimulatorImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in {"isaaclab", "isaaclab_tasks", "isaacsim", "omni", "pxr", "rsl_rl"}:
            raise AssertionError(f"The agent must not import {fullname}")


sys.meta_path.insert(0, RejectSimulatorImports())
from fb_agent import AGENT_CFG, DictBuffer, FBAgent
from fb_agent.agent_crl.agent import FB_CRL_AGENT
from fb_agent.agent_meta.fb.model import FBModel
from fb_agent.agent_meta.fb.agent_AWAC import FBAWAgent
from fb_agent.inference import FBPolicyLoader


def small_config():
    cfg = AGENT_CFG()
    cfg.train.batch_size = 4
    cfg.train.z_buffer_size = 16
    cfg.train.train_goal_ratio = 0.5
    cfg.model.actor_obs_dim = 45
    cfg.model.critic_forward_obs_dim = 34
    cfg.model.critic_backward_obs_dim = 10
    cfg.model.critic_reg_obs_dim = 54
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
            for name, dim in (("actor_obs", 45), ("critic_F_obs", 34), ("critic_B_obs", 10), ("critic_reg_obs", 54))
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
        agent.estimator.observe(critic_backward_obs=observations["critic_B_obs"])
        before = next(agent._model._forward_map.parameters()).detach().clone()
        for step in range(2):
            metrics = agent.update(replay_buffer={"train": replay}, step=step)
            self.assertTrue(expr=metrics)
            for value in metrics.values():
                self.assertTrue(expr=torch.isfinite(input=torch.as_tensor(data=value)).all().item())
        self.assertFalse(expr=torch.equal(input=before, other=next(agent._model._forward_map.parameters())))
        agent._model.eval()
        z = agent._model.sample_z(size=8, device="cpu")
        expected = agent.act(actor_obs=observations["actor_obs"], z=z, mean=True)
        self.assertEqual(first=expected.shape, second=(8, 12))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "models").mkdir()
            path = root / "models/model.pt"
            OmegaConf.save(config=OmegaConf.create(obj={"agent": dataclasses.asdict(obj=cfg)}), f=root / "hydra_config.yaml")
            agent.save(path=str(path))
            loaded = FBPolicyLoader(path=str(path), device="cpu")
            actual = loaded.act(actor_obs=observations["actor_obs"], z=z, mean=True)
            torch.testing.assert_close(actual=actual, expected=expected)
            expected_backward = agent._model.backward_map(critic_backward_obs=observations["critic_B_obs"])
            torch.testing.assert_close(
                actual=loaded.backward_map(critic_backward_obs=observations["critic_B_obs"]), expected=expected_backward
            )
            reward = torch.ones(size=(8, 1))
            torch.testing.assert_close(
                actual=loaded.reward_inference(backward_embeddings=expected_backward, reward=reward),
                expected=agent.reward_inference(next_critic_backward_obs=observations["critic_B_obs"], reward=reward),
            )

            # Existing training runs keep their old Hydra and checkpoint fields.
            legacy_cfg = dataclasses.asdict(obj=cfg)
            for current, legacy in (
                ("actor_obs_dim", "policy_dim"), ("critic_forward_obs_dim", "obs_dim"),
                ("critic_backward_obs_dim", "goal_dim"), ("critic_reg_obs_dim", "critic_dim"),
            ):
                legacy_cfg["model"][legacy] = legacy_cfg["model"].pop(current)
            OmegaConf.save(config=OmegaConf.create(obj={"agent": legacy_cfg}), f=root / "hydra_config.yaml")
            checkpoint = torch.load(f=path, weights_only=True)
            self.assertEqual(first=set(checkpoint), second={"actor", "actor_obs_normalizer", "backward_map", "critic_backward_obs_normalizer"})
            for current, legacy in (
                ("actor_obs_normalizer", "policy_normalizer"),
                ("backward_map", "B"), ("critic_backward_obs_normalizer", "B_normalizer"),
            ):
                checkpoint[legacy] = checkpoint.pop(current)
            torch.save(obj=checkpoint, f=path)
            legacy_loaded = FBPolicyLoader(path=str(path), device="cpu")
            self.assertNotIn(member="policy_dim", container=legacy_loaded.model_cfg)
            torch.testing.assert_close(actual=legacy_loaded.act(actor_obs=observations["actor_obs"], z=z), expected=expected)
            torch.testing.assert_close(
                actual=legacy_loaded.backward_map(critic_backward_obs=observations["critic_B_obs"]), expected=expected_backward
            )

    def test_full_model_checkpoint_names_and_legacy_loading(self):
        cfg = small_config().model
        model = FBModel(**dataclasses.asdict(obj=cfg))
        model.eval()
        normalizer_names = {
            "_actor_obs_normalizer": "_policy_normalizer",
            "_critic_forward_obs_normalizer": "_F_normalizer",
            "_critic_backward_obs_normalizer": "_B_normalizer",
            "_critic_reg_obs_normalizer": "_critic_normalizer",
        }
        for index, name in enumerate(normalizer_names):
            normalizer = getattr(model, name)
            normalizer.running_mean.fill_(value=index + 0.5)
            normalizer.running_var.fill_(value=index + 1.5)
        with tempfile.TemporaryDirectory() as directory:
            model.save(output_folder=directory)
            loaded = FBModel.load(path=directory, device="cpu")
            torch.testing.assert_close(actual=loaded.state_dict(), expected=model.state_dict())

            legacy_config = dataclasses.asdict(obj=cfg)
            for current, legacy in (
                ("actor_obs_dim", "policy_dim"), ("critic_forward_obs_dim", "obs_dim"),
                ("critic_backward_obs_dim", "goal_dim"), ("critic_reg_obs_dim", "critic_dim"),
            ):
                legacy_config[legacy] = legacy_config.pop(current)
            root = Path(directory)
            (root / "config.json").write_text(data=json.dumps(obj=legacy_config))
            legacy_state = {}
            for key, tensor in model.state_dict().items():
                module, separator, parameter = key.partition(".")
                legacy_state[normalizer_names.get(module, module) + separator + parameter] = tensor
            save_file(tensors=legacy_state, filename=root / "model.safetensors")
            legacy_loaded = FBModel.load(path=directory, device="cpu")
            torch.testing.assert_close(actual=legacy_loaded.state_dict(), expected=model.state_dict())

    def test_awac_actor_uses_normalized_observation_roles(self):
        agent = FBAWAgent(**dataclasses.asdict(obj=small_config()))
        normalized_observations = {
            name: torch.randn(size=(4, dim)) * 0.1
            for name, dim in (("actor_obs", 45), ("critic_F_obs", 34), ("critic_B_obs", 10), ("critic_reg_obs", 54))
        }
        before = next(agent._model._actor.parameters()).detach().clone()
        metrics = agent.update_actor(
            normalized_observations=normalized_observations, action=torch.zeros(size=(4, 12)),
            z=agent._model.sample_z(size=4), clip_grad_norm=None,
        )
        self.assertFalse(expr=torch.equal(input=before, other=next(agent._model._actor.parameters())))
        for value in metrics.values():
            self.assertTrue(expr=torch.isfinite(input=torch.as_tensor(data=value)).all().item())

    def test_crl_agent_remains_available(self):
        cfg = small_config()
        agent = FB_CRL_AGENT(agent_cfg=cfg)
        observations = {
            name: torch.randn(size=(8, dim)) * 0.1
            for name, dim in (("actor_obs", 45), ("critic_F_obs", 34), ("critic_B_obs", 10), ("critic_reg_obs", 54))
        }
        replay = DictBuffer(capacity=16, device="cpu")
        replay.extend(data={
            "observation": observations,
            "action": torch.zeros(size=(8, 12)),
            "next": {
                "observation": observations,
                "terminated": torch.zeros(size=(8, 1), dtype=torch.bool),
                "reward_reg": torch.zeros(size=(8, 1)),
            },
        })
        metrics = agent.update(replay_buffer={"train": replay}, step=0)
        self.assertTrue(expr=metrics)
        for value in metrics.values():
            self.assertTrue(expr=torch.isfinite(input=torch.as_tensor(data=value)).all().item())
        agent._model.eval()
        z = agent._model.sample_z(size=4, device="cpu")
        actions = agent.act(actor_obs=torch.zeros(size=(4, 45)), z=z, mean=True)
        self.assertEqual(first=actions.shape, second=(4, 12))


if __name__ == "__main__":
    unittest.main()
