import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.data_utils import sphere_dataset
from src.efficient import SeparableMoESDF, TopKMoE, orthogonal_gaussian
from src.models import MoESDF, build_model, count_parameters
from src.run_sweep import MOE_BASE
from src.train import train_model

SMALL = {'seed': 0, 'experts': 24, 'expert_feature_dim': 8, 'query_key_dim': 8, 'query_hidden_dim': 16,
         'query_hidden_layers': 2, 'residual_hidden_dim': 16, 'residual_hidden_layers': 2,
         'distance_modulation': True}


def small(model, **extra):
    return build_model(dict(SMALL, model=model, **extra), sphere_dataset()).double()


def direct_separable(model, x):
    """sum_j a(x, j) (n_j . (x - p_j) + c_j . [h(x), 1]) written as an explicit loop-free sum over experts."""
    a = model.attention(x)
    c = model.readout(model.latents)
    values = ((x[:, None, :] - model.anchors[None]) * model.normals[None]).sum(-1) + model.features(x) @ c.T
    return (a * values).sum(1, keepdim=True)


class TopKTests(unittest.TestCase):
    def test_all_experts_is_exact_and_mass_grows_with_k(self):
        model = small('moe')
        x = torch.rand(50, 3, dtype=torch.float64) * 2 - 1
        with torch.no_grad():
            torch.testing.assert_close(TopKMoE(model, 24)(x), model(x))
            masses = [TopKMoE(model, k).kept_mass(x).mean().item() for k in (1, 4, 12, 24)]
        self.assertTrue(all(a <= b + 1e-12 for a, b in zip(masses, masses[1:])))
        self.assertAlmostEqual(masses[-1], 1.0, places=10)
        with self.assertRaises(TypeError):
            TopKMoE(small('moe_sep'), 4)

    def test_without_residual(self):
        model = small('moe', residual=False)
        x = torch.rand(20, 3, dtype=torch.float64)
        with torch.no_grad():
            torch.testing.assert_close(TopKMoE(model, 24)(x), model(x))


class SeparableTests(unittest.TestCase):
    def test_softmax_matches_direct_sum(self):
        for modulated in (True, False):
            model = small('moe_sep', distance_modulation=modulated)
            x = torch.rand(40, 3, dtype=torch.float64) * 2 - 1
            torch.testing.assert_close(model(x), direct_separable(model, x))

    def test_fused_logits_differ_by_a_per_query_constant(self):
        for modulated in (True, False):
            model = small('moe_sep', distance_modulation=modulated, sigma_init=0.05)
            x = torch.rand(40, 3, dtype=torch.float64) * 2 - 1
            gap = model.attention_logits(x) - model.fused_logits(x)
            torch.testing.assert_close(gap, gap[:, :1].expand_as(gap))

    def test_favor_cache_matches_its_explicit_weights(self):
        model = small('moe_favor', features=32).eval()
        x = torch.rand(40, 3, dtype=torch.float64) * 2 - 1
        with torch.no_grad():
            weights = model.attention(x)
            self.assertTrue((weights >= 0).all())
            torch.testing.assert_close(weights.sum(1), torch.ones(40, dtype=torch.float64))
            cached = model(x)
            self.assertIsNotNone(model._cache)
            torch.testing.assert_close(cached, direct_separable_with(model, x, weights))
        model.train()
        self.assertIsNone(model._cache)
        torch.testing.assert_close(model(x).detach(), cached)

    def test_favor_approaches_softmax_for_wide_kernels(self):
        torch.manual_seed(0)
        model = small('moe_sep', sigma_init=3.0, temperature=4.0)
        x = torch.rand(200, 3, dtype=torch.float64) * 2 - 1
        with torch.no_grad():
            exact = model(x)
            errors = []
            for r in (8, 4096):
                model.set_attention('favor', features=r, seed=1)
                errors.append((model(x) - exact).abs().mean().item())
        self.assertLess(errors[1], 0.2 * errors[0])
        self.assertLess(errors[1], 1e-2)

    def test_cache_size_does_not_depend_on_expert_count(self):
        shapes = []
        for k in (8, 24):
            model = small('moe_favor', experts=k, features=16)
            shapes.append({key: tuple(t.shape) for key, t in model.precompute().items()})
        self.assertEqual(shapes[0], shapes[1])
        self.assertEqual(shapes[0]['C'], (16, 17))

    def test_large_scale_logits_stay_finite(self):
        model = small('moe_favor', sigma_init=0.01, features=64)
        x = torch.rand(30, 3, dtype=torch.float64) * 2 - 1
        self.assertTrue(torch.isfinite(model(x)).all())
        self.assertTrue(torch.isfinite(model.float()(x.float())).all())

    def test_parameter_count_close_to_brute_force_moe(self):
        data = sphere_dataset()
        brute = count_parameters(build_model(dict(MOE_BASE, experts=256, distance_modulation=True, seed=42), data))
        for name in ('moe_sep', 'moe_favor'):
            ours = count_parameters(build_model(dict(MOE_BASE, model=name, experts=256, distance_modulation=True,
                                                     seed=42), data))
            self.assertLess(abs(ours - brute) / brute, 0.02)

    def test_rejects_per_expert_sigma_and_unknown_attention(self):
        with self.assertRaises(ValueError):
            small('moe_sep', per_expert_sigma=True)
        with self.assertRaises(ValueError):
            small('moe_sep').set_attention('linear')

    def test_orthogonal_blocks(self):
        omega = orthogonal_gaussian(10, 5, torch.Generator().manual_seed(0))
        gram = omega[:5] @ omega[:5].T
        torch.testing.assert_close(gram - torch.diag(torch.diag(gram)), torch.zeros(5, 5), atol=1e-5, rtol=0)

    def test_training_and_checkpoint_round_trip(self):
        data = sphere_dataset()
        config = dict(SMALL, model='moe_favor', features=16, epochs=2, batch_size=256, learning_rate=1e-3)
        model = build_model(config, data)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'best.pt'
            history, _, _ = train_model(model, data, config, 'cpu', path, verbose=False)
            self.assertTrue(np.isfinite(history['val_mae']).all())
            ckpt = torch.load(path, weights_only=False)
            again = build_model(dict(ckpt['config'], seed=config['seed']), data)
            again.load_state_dict(ckpt['model_state'])
        x = torch.as_tensor(data['x_test'][:64])
        with torch.no_grad():
            torch.testing.assert_close(again.eval()(x), model.eval()(x))


def direct_separable_with(model, x, weights):
    c = model.readout(model.latents)
    values = ((x[:, None, :] - model.anchors[None]) * model.normals[None]).sum(-1) + model.features(x) @ c.T
    return (weights * values).sum(1, keepdim=True)



class SweepConfigTests(unittest.TestCase):
    def test_variants_share_the_main_sweep_protocol(self):
        from src.efficient_sweep import efficient_configs
        configs = efficient_configs()
        self.assertEqual(list(configs), ['moe_sep_k256', 'moe_favor_k256', 'moe_favor_r512_k256'])
        for _, config in configs.values():
            self.assertEqual((config['experts'], config['epochs'], config['batch_size'], config['learning_rate']),
                             (256, 100, 512, 1e-3))
            self.assertTrue(config['distance_modulation'])
            self.assertNotIn('seed', config)
        self.assertEqual(efficient_configs(epochs=5)['moe_sep_k256'][1]['epochs'], 5)


if __name__ == '__main__':
    unittest.main()
