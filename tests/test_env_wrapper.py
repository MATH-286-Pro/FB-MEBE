"""Exercise the FB vector wrapper with real tensors and a simulator-free env."""

from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import gymnasium as gym
import torch


class FakeManagerBasedRLEnv(gym.Env):
    def __init__(self, num_envs: int):
        self.num_envs = num_envs
        self.device = "cpu"
        self.max_episode_length = 100
        self.action_manager = SimpleNamespace(total_action_dim=12)
        dimensions = {"actor_obs": 45, "critic_F_obs": 34, "critic_B_obs": 10, "critic_reg_obs": 54}
        self.observation_manager = SimpleNamespace(group_obs_dim={name: (dim,) for name, dim in dimensions.items()})
        self.observations = {name: torch.zeros(size=(num_envs, dim)) for name, dim in dimensions.items()}
        self.observations["raw_obs"] = {"base_height": torch.zeros(size=(num_envs,))}
        self.episode_length_buf = torch.zeros(size=(num_envs,), dtype=torch.long)

    def reset(self, *, seed=None, options=None):
        self.episode_length_buf.zero_()
        return self.observations, {}

    def step(self, action):
        self.episode_length_buf.add_(other=1)
        self.observations["actor_obs"].add_(other=1)
        reward = torch.ones(size=(self.num_envs,))
        terminated = torch.zeros(size=(self.num_envs,), dtype=torch.bool)
        truncated = torch.zeros_like(input=terminated)
        terminated[-1] = True
        return self.observations, reward, terminated, truncated, {"rew_dict": {"locomotion": reward}}

    def get_reg_reward(self):
        return -torch.ones(size=(self.num_envs,))

    def get_env_metrics(self):
        return {"reward_reg": torch.tensor(data=-1.0)}


class EnvWrapperTests(unittest.TestCase):
    def test_reset_and_step_preserve_vector_shapes_and_observation_groups(self):
        env_module = ModuleType("isaaclab.envs")
        env_module.ManagerBasedRLEnv = FakeManagerBasedRLEnv
        env_module.DirectRLEnv = FakeManagerBasedRLEnv
        path = Path(__file__).resolve().parents[1] / "scripts/reinforcement_learning/fb_mod/wrapper/wrapper_env.py"
        with patch.dict(in_dict=sys.modules, values={"isaaclab": ModuleType("isaaclab"), "isaaclab.envs": env_module}):
            wrapper_class = runpy.run_path(path_name=str(path))["FB_VecEnvWrapper"]

        # A single environment must retain its batch dimension too.
        for num_envs in (1, 3):
            with self.subTest(num_envs=num_envs):
                wrapper = wrapper_class(env=FakeManagerBasedRLEnv(num_envs=num_envs))
                initial, _ = wrapper.reset()
                for name in ("done", "reward_task", "reward_reg"):
                    self.assertEqual(first=initial[name].shape, second=(num_envs,))
                    self.assertEqual(first=initial[name].count_nonzero().item(), second=0)
                self.assertEqual(first=initial["time"].shape, second=(num_envs, 1))
                self.assertEqual(first=set(initial["obs"]), second={"actor_obs", "critic_F_obs", "critic_B_obs", "critic_reg_obs", "raw_obs"})

                next_td, reward, terminated, truncated, info = wrapper.step(actions=torch.zeros(size=(num_envs, 12)))
                torch.testing.assert_close(actual=next_td["done"], expected=terminated | truncated)
                torch.testing.assert_close(actual=next_td["reward_task"], expected=reward)
                torch.testing.assert_close(actual=next_td["reward_reg"], expected=-reward)
                self.assertEqual(first=next_td["obs"]["actor_obs"].shape, second=(num_envs, 45))
                self.assertEqual(first=initial["obs"]["actor_obs"].count_nonzero().item(), second=0)
                self.assertIn(member="locomotion", container=info["rew_dict"])
                wrapper.close()


if __name__ == "__main__":
    unittest.main()
