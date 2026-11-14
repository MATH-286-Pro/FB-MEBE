"""Clip the FB-main gradient sum while preserving auxiliary contributions."""
import dataclasses
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import hydra
import torch

from test_agent import small_config
from fb_agent import FBAgent
from fb_agent.config import TRAIN_CFG


class FBMainGradientClippingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_auxiliary_gradients_are_added_after_per_network_clipping(self):
        for forward_limit in (None, 1.0, 100.0):
            with self.subTest(forward_limit=forward_limit):
                forward = tuple(torch.nn.Parameter(data=torch.ones(size=())) for _ in range(2))
                backward = tuple(torch.nn.Parameter(data=torch.ones(size=())) for _ in range(2))
                agent = SimpleNamespace(
                    cfg=SimpleNamespace(train=TRAIN_CFG(
                        fb_main_forward_clip_grad_norm=forward_limit,
                        fb_main_backward_clip_grad_norm=2.0,
                    )),
                    _forward_map_paramlist=forward, _backward_map_paramlist=backward,
                )
                # Shared intermediates require retaining the forward graph. Main
                # norms are 5 for F and 10 for B, over both parameters together.
                f_value = torch.stack(tensors=forward) * 2
                b_value = torch.stack(tensors=backward) * 2
                # Large opposing terms cancel before clipping; clipping either
                # term separately would destroy the expected [3,4]/[6,8] sums.
                offdiag_loss = (f_value * f_value.new_tensor(data=[51.5, 52])).sum() + (b_value * b_value.new_tensor(data=[53, 54])).sum()
                diagonal_loss = -50 * (f_value.sum() + b_value.sum())
                main_loss = offdiag_loss + diagonal_loss
                auxiliary_loss = -0.5 * f_value[0] + 3.5 * b_value[1]
                metrics = FBAgent._backward_fb_with_main_clipping(self=agent, main_loss=main_loss, auxiliary_loss=auxiliary_loss)
                f_scale = min(1.0, forward_limit / (5 + 1e-6)) if forward_limit is not None else 1.0
                b_scale = 2 / (10 + 1e-6)
                torch.testing.assert_close(actual=torch.stack(tensors=[p.grad for p in forward]), expected=torch.tensor(data=[3 * f_scale - 1, 4 * f_scale]))
                torch.testing.assert_close(actual=torch.stack(tensors=[p.grad for p in backward]), expected=torch.tensor(data=[6 * b_scale, 8 * b_scale + 7]))
                self.assertAlmostEqual(first=metrics['fb_main_backward_grad_l2_before_clip'].item(), second=10)
                self.assertLessEqual(a=metrics['fb_main_backward_grad_l2_after_clip'].item(), b=2.000001)
                # The auxiliary gradient deliberately makes the combined norm
                # exceed the main cap; clipping the combined loss would fail this.
                self.assertGreater(a=torch.stack(tensors=[p.grad for p in backward]).norm().item(), b=8)

    def test_backward_cap_leaves_forward_update_and_reported_losses_unchanged(self):
        cfg = small_config()
        cfg.model.archi.z_dim = 2
        cfg.model.archi.critic.enable = False
        torch.manual_seed(seed=31)
        reference = FBAgent(**dataclasses.asdict(obj=cfg))
        cfg.train.fb_main_backward_clip_grad_norm = 0.01
        torch.manual_seed(seed=31)
        clipped = FBAgent(**dataclasses.asdict(obj=cfg))
        observations = {name: torch.randn(size=(4, dim)) for name, dim in (
            ('actor_obs', 45), ('critic_F_obs', 34), ('critic_B_obs', 10), ('critic_reg_obs', 54),
        )}
        inputs = dict(
            normalized_observations=observations,
            normalized_next_observations={k: v + .03 for k, v in observations.items()},
            normalized_next_critic_backward_obs=observations['critic_B_obs'] + .03,
            action=torch.randn(size=(4, 12)), z=reference._model.sample_z(size=4),
            discount=torch.full(size=(4, 1), fill_value=.98), q_loss_coef=.1, clip_grad_norm=None,
        )
        state = torch.get_rng_state()
        expected = reference.update_fb(**inputs)
        torch.set_rng_state(new_state=state)
        actual = clipped.update_fb(**inputs)
        for name in ('fb_loss', 'fb_main_loss', 'fb_offdiag', 'fb_diag', 'fb_q_loss', 'orth_loss'):
            torch.testing.assert_close(actual=actual[name], expected=expected[name], rtol=0, atol=0)
        torch.testing.assert_close(actual=actual['fb_main_loss'], expected=actual['fb_offdiag'] + actual['fb_diag'])
        torch.testing.assert_close(actual=clipped._model._forward_map.state_dict(), expected=reference._model._forward_map.state_dict(), atol=1e-6, rtol=1e-5)
        self.assertLessEqual(a=actual['fb_main_backward_grad_l2_after_clip'].item(), b=.010001)
        self.assertLess(a=actual['fb_main_backward_clip_scale'].item(), b=1)
        self.assertNotIn(member='fb_main_forward_clip_scale', container=actual)
        self.assertNotIn(member='fb_main_backward_clip_scale', container=expected)
        self.assertTrue(expr=any(not torch.allclose(input=a.grad, other=b.grad) for a, b in zip(reference._backward_map_paramlist, clipped._backward_map_paramlist)))

    def test_update_fb_clips_the_sum_not_only_offdiag(self):
        # With orthogonality and Q disabled, the uncapped full gradient is
        # exactly the FB-main gradient. Check the integration call, not just
        # the helper, against that independent single-backward reference.
        for forward_limit, backward_limit in ((None, .01), (.02, None), (.02, .01), (1e20, 1e20)):
            with self.subTest(forward_limit=forward_limit, backward_limit=backward_limit):
                cfg = small_config()
                cfg.model.archi.z_dim = 2
                cfg.model.archi.critic.enable = False
                cfg.train.ortho_coef = 0.0
                torch.manual_seed(seed=31)
                reference = FBAgent(**dataclasses.asdict(obj=cfg))
                cfg.train.fb_main_forward_clip_grad_norm = forward_limit
                cfg.train.fb_main_backward_clip_grad_norm = backward_limit
                torch.manual_seed(seed=31)
                clipped = FBAgent(**dataclasses.asdict(obj=cfg))
                observations = {name: torch.randn(size=(4, dim)) for name, dim in (
                    ('actor_obs', 45), ('critic_F_obs', 34), ('critic_B_obs', 10), ('critic_reg_obs', 54),
                )}
                inputs = dict(
                    normalized_observations=observations,
                    normalized_next_observations={k: v + .03 for k, v in observations.items()},
                    normalized_next_critic_backward_obs=observations['critic_B_obs'] + .03,
                    action=torch.randn(size=(4, 12)), z=reference._model.sample_z(size=4),
                    discount=torch.full(size=(4, 1), fill_value=.98), q_loss_coef=None, clip_grad_norm=None,
                )
                state = torch.get_rng_state()
                reference_metrics = reference.update_fb(**inputs)
                torch.set_rng_state(new_state=state)
                metrics = clipped.update_fb(**inputs)
                self.assertNotEqual(first=reference_metrics['fb_diag'].item(), second=0)
                for role, limit in (('forward', forward_limit), ('backward', backward_limit)):
                    reference_params = getattr(reference, f'_{role}_map_paramlist')
                    clipped_params = getattr(clipped, f'_{role}_map_paramlist')
                    reference_norm = torch.stack(tensors=[p.grad.norm() for p in reference_params]).norm()
                    scale = min(1.0, limit / (reference_norm.item() + 1e-6)) if limit is not None else 1.0
                    for expected, actual in zip(reference_params, clipped_params):
                        torch.testing.assert_close(actual=actual.grad, expected=expected.grad * scale, atol=1e-6, rtol=1e-4)
                    if limit is not None:
                        torch.testing.assert_close(actual=metrics[f'fb_main_{role}_grad_l2_before_clip'], expected=reference_norm)

    def test_legacy_td_cap_is_not_silently_reinterpreted(self):
        for role in ('forward', 'backward'):
            with self.subTest(role=role):
                cfg = dataclasses.asdict(obj=small_config())
                cfg['train'][f'fb_td_{role}_clip_grad_norm'] = 10000
                with self.assertRaisesRegex(expected_exception=ValueError, expected_regex=f'fb_main_{role}_clip_grad_norm'):
                    FBAgent(**cfg)

    def test_invalid_caps_rejected_before_model_creation(self):
        for name in ('fb_main_forward_clip_grad_norm', 'fb_main_backward_clip_grad_norm'):
            for value in (0, -1, float('nan'), float('inf')):
                with self.subTest(name=name, value=value):
                    cfg = small_config()
                    setattr(cfg.train, name, value)
                    with self.assertRaisesRegex(expected_exception=ValueError, expected_regex=name):
                        FBAgent(**dataclasses.asdict(obj=cfg))

    def test_hydra_command_enables_only_backward_main_cap(self):
        directory = Path(__file__).resolve().parents[1] / 'scripts/reinforcement_learning/fb_mod/configs'
        with hydra.initialize_config_dir(config_dir=str(directory), version_base='1.3'):
            cfg = hydra.compose(config_name='Isaaclab_pretrain_config_go1', overrides=[
                'agent.model.archi.critic.enable=false', 'agent.train.fb_main_backward_clip_grad_norm=10000',
                'wandb.name=NoCriticReg_FBMainClipB10000', 'wandb.group=NoCriticReg_FBMainClipB10000',
            ])
        self.assertEqual(first=cfg.agent.train.fb_main_backward_clip_grad_norm, second=10000)
        self.assertIsNone(obj=cfg.agent.train.fb_main_forward_clip_grad_norm)
        self.assertEqual(first=cfg.agent.train.clip_grad_norm, second=1.0)
        self.assertFalse(expr=cfg.agent.model.archi.critic.enable)

    @unittest.skipUnless(condition=os.environ.get('FB_TEST_CUDA') == '1', reason='Set FB_TEST_CUDA=1 for the compiled CUDA regression test')
    def test_compiled_cuda_supports_retained_graph_and_backward_only_cap(self):
        self.assertTrue(expr=torch.cuda.is_available())
        cfg = small_config()
        cfg.compile = True
        cfg.model.device = 'cuda:0'
        cfg.model.archi.critic.enable = False
        cfg.train.batch_size = 32
        cfg.train.fb_main_backward_clip_grad_norm = .01
        agent = FBAgent(**dataclasses.asdict(obj=cfg))
        observations = {name: torch.randn(size=(32, dim), device='cuda:0') for name, dim in (
            ('actor_obs', 45), ('critic_F_obs', 34), ('critic_B_obs', 10), ('critic_reg_obs', 54),
        )}
        for _ in range(4):
            metrics = agent.update_fb(
                normalized_observations=observations,
                normalized_next_observations={k: v + .03 for k, v in observations.items()},
                action=torch.randn(size=(32, 12), device='cuda:0'),
                z=agent._model.sample_z(size=32, device='cuda:0'),
                discount=torch.full(size=(32, 1), fill_value=.98, device='cuda:0'),
                normalized_next_critic_backward_obs=observations['critic_B_obs'] + .03,
                q_loss_coef=.1, clip_grad_norm=1.0,
            )
            torch.cuda.synchronize()
            self.assertLessEqual(a=metrics['fb_main_backward_grad_l2_after_clip'].item(), b=.010001)
            self.assertNotIn(member='fb_main_forward_clip_scale', container=metrics)
            self.assertTrue(expr=all(torch.isfinite(input=value).all().item() for value in metrics.values()))


if __name__ == '__main__':
    unittest.main()
