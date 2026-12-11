import math
import unittest

import torch

from src.attention_ablation import BASE, VARIANTS, ablation_configs, attention_statistics
from src.attention_kernels import COMPACT_RADIUS, KERNELS, KernelMoESDF, log_modulation
from src.data_utils import sphere_dataset
from src.efficient import TopKMoE
from src.models import build_model, count_parameters
from src.train import set_seed, train_model

SMALL = {'seed': 0, 'experts': 24, 'expert_feature_dim': 8, 'query_key_dim': 8, 'query_hidden_dim': 16,
         'query_hidden_layers': 2, 'residual_hidden_dim': 16, 'residual_hidden_layers': 2}
DATA = sphere_dataset()


def kernel_model(kernel, **extra):
    set_seed(0)
    return build_model(dict(SMALL, model='moe_kernel', kernel=kernel, **extra), DATA).double()


def reference_moe(**extra):
    set_seed(0)
    return build_model(dict(SMALL, model='moe', **extra), DATA).double()


class KernelConstructionTests(unittest.TestCase):
    def test_softmax_and_gaussian_reproduce_moesdf(self):
        x = torch.rand(64, 3, dtype=torch.float64) * 2 - 1
        for kernel, modulated in (('softmax', False), ('gaussian', True)):
            model, ref = kernel_model(kernel), reference_moe(distance_modulation=modulated)
            self.assertEqual(count_parameters(model), count_parameters(ref))
            with torch.no_grad():
                torch.testing.assert_close(model(x), ref(x))
        model, ref = kernel_model('gaussian', per_expert_sigma=True), reference_moe(distance_modulation=True,
                                                                                    per_expert_sigma=True)
        with torch.no_grad():
            torch.testing.assert_close(model(x), ref(x))

    def test_parameter_counts(self):
        base = count_parameters(kernel_model('gaussian'))
        for kernel in ('laplace', 'cauchy', 'compact'):
            self.assertEqual(count_parameters(kernel_model(kernel)), base)
        self.assertEqual(count_parameters(kernel_model('learned')), base - 1 + 4)     # fixed sigma_0, 4 coefficients
        self.assertEqual(count_parameters(kernel_model('gaussian', per_expert_sigma=True)), base - 1 + 24)
        model = kernel_model('distance')
        unused = sum(p.numel() for p in [*model.query_hidden.parameters(), *model.query_out.parameters(), model.keys])
        self.assertEqual(count_parameters(model), base - unused)

    def test_invalid_options(self):
        with self.assertRaises(ValueError):
            kernel_model('triangle')
        with self.assertRaises(ValueError):
            kernel_model('softmax', per_expert_sigma=True)


class KernelBehaviourTests(unittest.TestCase):
    def test_every_kernel_is_finite_with_finite_gradients(self):
        anchors_and_far = None
        for kernel in KERNELS:
            model = kernel_model(kernel)
            if anchors_and_far is None:     # queries exactly on anchors, near the surface and far outside
                anchors_and_far = torch.cat([model.anchors[:5], torch.rand(40, 3, dtype=torch.float64) * 2 - 1,
                                             torch.full((3, 3), 3.0, dtype=torch.float64)])
            x = anchors_and_far.clone().requires_grad_(True)
            s = model(x)
            weights = model.attention(x)
            self.assertTrue(torch.isfinite(s).all(), kernel)
            torch.testing.assert_close(weights.sum(1), torch.ones(len(x), dtype=torch.float64))
            s.sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all(), kernel)
            for name, p in model.named_parameters():
                if p.requires_grad:
                    self.assertTrue(p.grad is not None and torch.isfinite(p.grad).all(), f'{kernel} {name}')

    def test_same_curvature_at_zero(self):
        sigma = torch.tensor(0.1, dtype=torch.float64)
        d2 = torch.tensor([1e-8, 4e-8], dtype=torch.float64)    # log g = -rho^2/2 + O(rho^3) for Wendland
        gaussian = log_modulation('gaussian', d2, sigma)
        for kernel in ('cauchy', 'compact'):
            torch.testing.assert_close(log_modulation(kernel, d2, sigma), gaussian, rtol=2e-3, atol=0)

    def test_learned_starts_close_to_the_gaussian(self):
        model = kernel_model('learned')
        sigma = model.log_sigma.exp()
        d = torch.linspace(0, 3, 50, dtype=torch.float64) * sigma
        gaussian = torch.exp(-d ** 2 / (2 * sigma ** 2))
        torch.testing.assert_close(model.profile(d), gaussian, atol=0.02, rtol=0)

    def test_compact_support(self):
        model = kernel_model('compact')
        radius = float(model.support_radius().detach())
        self.assertAlmostEqual(radius, COMPACT_RADIUS * float(model.log_sigma.exp()))
        x = torch.rand(200, 3, dtype=torch.float64) * 2 - 1
        with torch.no_grad():
            weights = model.attention(x)
            dist = torch.cdist(x, model.anchors)
            empty = (dist >= radius).all(1)
            outside = (dist >= radius) & ~empty[:, None]
            self.assertTrue((weights[outside] == 0).all())
            far = torch.full((2, 3), 5.0, dtype=torch.float64)          # no expert in the support
            far_weights = model.attention(far)
            nearest = torch.cdist(far, model.anchors).argmin(1)
            torch.testing.assert_close(far_weights.max(1).values, torch.ones(2, dtype=torch.float64))
            self.assertTrue((far_weights.argmax(1) == nearest).all())

    def test_topk_wrapper_uses_the_kernel(self):
        for kernel in ('compact', 'cauchy', 'distance'):
            model = kernel_model(kernel)
            x = torch.rand(30, 3, dtype=torch.float64) * 2 - 1
            with torch.no_grad():
                torch.testing.assert_close(TopKMoE(model, 24)(x), model(x))

    def test_statistics_and_training(self):
        model = kernel_model('compact').float()
        stats = attention_statistics(model, DATA['x_test'][:256])
        self.assertLessEqual(stats['nonzero_experts'], 24)
        self.assertGreaterEqual(stats['effective_experts'], 1 - 1e-6)
        self.assertTrue(all(math.isfinite(v) for v in stats.values()))
        config = dict(SMALL, model='moe_kernel', kernel='learned', epochs=2, batch_size=256, learning_rate=1e-3)
        set_seed(0)
        model = build_model(config, DATA)
        history, _, _ = train_model(model, DATA, config, 'cpu', verbose=False)
        self.assertTrue(all(math.isfinite(v) for v in history['val_mae']))


class SweepConfigTests(unittest.TestCase):
    def test_variants_change_only_the_attention(self):
        configs = ablation_configs('cpu')(None, epochs=3)
        self.assertEqual(list(configs), list(VARIANTS))
        allowed = {'kernel', 'per_expert_sigma', 'temperature'}
        for variant, (_, config) in configs.items():
            self.assertEqual(config['model'], 'moe_kernel')
            self.assertEqual((config['experts'], config['epochs'], config['device']), (256, 3, 'cpu'))
            changed = {k for k in config if config[k] != BASE.get(k)} - {'epochs', 'device'}
            self.assertLessEqual(changed, allowed, variant)
            self.assertIsInstance(build_model(dict(SMALL, **{k: config[k] for k in allowed if k in config},
                                                   model='moe_kernel'), DATA), KernelMoESDF)


if __name__ == '__main__':
    unittest.main()
