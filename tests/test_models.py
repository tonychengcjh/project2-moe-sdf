import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.data_utils import sphere_dataset
from src.models import (MLPSDF, MoESDF, build_model, count_parameters, farthest_point_sampling,
                        matched_mlp_config, mlp_parameter_count)
from src.train import (append_metrics, dataset_path_for_shape, dataset_record_for_version, discover_datasets,
                       evaluate, load_dataset, run_experiment, train_model)


class ModelTests(unittest.TestCase):
    def test_mlp_shapes_and_signs(self):
        model = MLPSDF({'hidden_dim': 16, 'hidden_layers': 3})
        out = model(torch.zeros(5, 3))
        self.assertEqual(tuple(out.shape), (5, 1))
        with self.assertRaises(ValueError):
            model(torch.zeros(5, 2))

    def test_parameter_formula_and_matching(self):
        for hidden, layers, skip in [(8, 2, False), (32, 3, False), (64, 6, True), (64, 4, False)]:
            model = MLPSDF({'hidden_dim': hidden, 'hidden_layers': layers, 'skip': skip})
            self.assertEqual(count_parameters(model), mlp_parameter_count(hidden, layers, skip))
        config = matched_mlp_config(10_000, hidden_layers=3)
        self.assertLess(abs(count_parameters(build_model(config)) - 10_000) / 10_000, 0.05)

    def test_finite_gradients(self):
        model = MLPSDF({'hidden_dim': 16, 'hidden_layers': 3})
        x = torch.rand(32, 3, requires_grad=True)
        grad = torch.autograd.grad(model(x).sum(), x)[0]
        self.assertTrue(torch.isfinite(grad).all())


MOE_CONFIG = {'model': 'moe', 'seed': 0, 'experts': 16, 'expert_feature_dim': 8, 'query_key_dim': 8,
              'query_hidden_dim': 16, 'query_hidden_layers': 2, 'residual_hidden_dim': 16,
              'residual_hidden_layers': 2, 'temperature': 1.0, 'distance_modulation': False}


def reference_moe(model, x):
    """Direct evaluation of the MoE formula with the residual MLP applied to [x - p_j, n_j, e_j]."""
    k = model.anchors.shape[0]
    rel = x[:, None, :] - model.anchors[None]                                      # [B, K, 3]
    inp = torch.cat([rel, model.normals[None].expand(len(x), k, 3),
                     model.latents[None].expand(len(x), k, -1)], dim=-1)
    w = torch.cat([model.res_x.weight, model.res_n.weight, model.res_e.weight], dim=1)
    h = model.act(inp @ w.T + model.res_x.bias)
    for layer in model.res_hidden:
        h = model.act(layer(h))
    values = model.res_out(h).squeeze(-1) + (rel * model.normals[None]).sum(-1)
    q = x
    for layer in model.query_hidden:
        q = model.act(layer(q))
    logits = model.query_out(q) @ model.keys.T / model.temperature
    if model.modulated:
        logits = logits - (rel ** 2).sum(-1) / (2 * model.log_sigma.exp() ** 2)
    return (torch.softmax(logits, dim=1) * values).sum(1, keepdim=True)


class MoETests(unittest.TestCase):
    data = sphere_dataset(seed=3)

    def test_fps_indices(self):
        points = self.data['surface_points']
        ids = farthest_point_sampling(points, 32, seed=5)
        self.assertEqual(len(set(ids.tolist())), 32)
        np.testing.assert_array_equal(ids, farthest_point_sampling(points, 32, seed=5))
        for i in range(1, 32):  # each new point is the farthest from those already chosen
            gaps = np.linalg.norm(points[:, None] - points[ids[:i]][None], axis=2).min(axis=1)
            self.assertAlmostEqual(gaps[ids[i]], gaps.max(), places=5)
        with self.assertRaises(ValueError):
            farthest_point_sampling(points, len(points) + 1)

    def test_shapes_weights_and_registry(self):
        for modulated, per_expert in [(False, False), (True, False), (True, True)]:
            config = dict(MOE_CONFIG, distance_modulation=modulated, per_expert_sigma=per_expert)
            model = build_model(config, self.data)
            self.assertIsInstance(model, MoESDF)
            x = torch.rand(7, 3) * 2 - 1
            self.assertEqual(tuple(model(x).shape), (7, 1))
            weights = model.attention(x)
            self.assertEqual(tuple(weights.shape), (7, 16))
            self.assertTrue((weights >= 0).all())
            torch.testing.assert_close(weights.sum(1), torch.ones(7))
            if modulated:
                self.assertEqual(model.log_sigma.numel(), 16 if per_expert else 1)
        with self.assertRaises(ValueError):
            model(torch.zeros(3, 2))
        with self.assertRaises(ValueError):
            build_model(MOE_CONFIG)  # anchors need surface samples

    def test_anchors_come_from_surface_samples(self):
        model = build_model(MOE_CONFIG, self.data)
        ids = farthest_point_sampling(self.data['surface_points'], 16, seed=0)
        np.testing.assert_allclose(model.anchors.numpy(), self.data['surface_points'][ids])
        np.testing.assert_allclose(model.normals.numpy(), self.data['surface_normals'][ids], atol=1e-6)

    def test_matches_reference_formula(self):
        for modulated in (False, True):
            torch.manual_seed(1)
            model = build_model(dict(MOE_CONFIG, distance_modulation=modulated, per_expert_sigma=True), self.data)
            x = torch.rand(9, 3) * 2 - 1
            torch.testing.assert_close(model(x), reference_moe(model, x), rtol=1e-5, atol=1e-6)

    def test_planar_limit(self):
        # Zero residual and one expert: the model is the tangent plane n^T (x - p).
        model = build_model(dict(MOE_CONFIG, experts=1), self.data)
        with torch.no_grad():
            model.res_out.weight.zero_()
            model.res_out.bias.zero_()
        x = torch.rand(5, 3)
        expected = (x - model.anchors) @ model.normals[0]
        torch.testing.assert_close(model(x)[:, 0], expected)

    def test_small_sigma_selects_nearest_anchor(self):
        model = build_model(dict(MOE_CONFIG, distance_modulation=True, sigma_init=0.02), self.data)
        x = model.anchors[:5] + 0.01
        self.assertEqual(model.attention(x).argmax(1).tolist(), list(range(5)))

    def test_gradients_and_checkpoint_roundtrip(self):
        model = build_model(dict(MOE_CONFIG, distance_modulation=True), self.data)
        x = torch.rand(16, 3, requires_grad=True)
        model(x).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        for name, p in model.named_parameters():
            self.assertTrue(p.grad is not None and torch.isfinite(p.grad).all(), name)
        state = model.state_dict()
        other = build_model(dict(MOE_CONFIG, distance_modulation=True, seed=9), self.data)
        other.load_state_dict(state)  # anchors are buffers, so a different seed is overwritten
        torch.testing.assert_close(other(x.detach()), model(x.detach()))

    def test_budget_matching(self):
        model = build_model(MOE_CONFIG, self.data)
        mlp = build_model(matched_mlp_config(count_parameters(model)))
        self.assertLess(abs(count_parameters(mlp) - count_parameters(model)) / count_parameters(model), 0.05)

    def test_training_improves(self):
        config = dict(MOE_CONFIG, distance_modulation=True, learning_rate=3e-3, batch_size=256, epochs=10,
                      loss='l1', device='cpu')
        torch.manual_seed(0)
        model = build_model(config, self.data)
        before = evaluate(model, self.data['x_val'], self.data['sdf_val'], 'cpu')['mae']
        train_model(model, self.data, config, 'cpu', verbose=False)
        after = evaluate(model, self.data['x_val'], self.data['sdf_val'], 'cpu')['mae']
        self.assertLess(after, 0.5 * before)

    def test_diagnostic_options(self):
        x = torch.as_tensor(self.data['x_test'][:32])
        torch.manual_seed(5)
        base = build_model(MOE_CONFIG, self.data)
        torch.manual_seed(5)
        explicit = build_model(dict(MOE_CONFIG, key_init_scale=1.0, residual=True), self.data)
        torch.manual_seed(5)
        scaled = build_model(dict(MOE_CONFIG, key_init_scale=10.0), self.data)
        torch.manual_seed(5)
        planar = build_model(dict(MOE_CONFIG, residual=False), self.data)
        for name, value in base.state_dict().items():
            self.assertTrue(torch.equal(value, explicit.state_dict()[name]), name)
            self.assertTrue(torch.equal(value, planar.state_dict()[name]), name)   # same initialization
        self.assertTrue(torch.allclose(scaled.keys, 10 * base.keys))
        self.assertTrue(torch.equal(base(x), explicit(x)))
        with torch.no_grad():
            rel = x[:, None, :] - planar.anchors[None]
            expected = (planar.attention(x) * (rel * planar.normals[None]).sum(-1)).sum(1, keepdim=True)
            torch.testing.assert_close(planar(x), expected)
        n_residual = sum(p.numel() for m in [base.res_x, base.res_n, base.res_e, *base.res_hidden, base.res_out]
                         for p in m.parameters()) + base.latents.numel()
        self.assertEqual(count_parameters(planar), count_parameters(base) - n_residual)


class EpochCallbackTests(unittest.TestCase):
    def test_callback_sees_every_epoch_and_changes_nothing(self):
        from src.attention_diagnostics import attention_statistics
        data = sphere_dataset(seed=3)
        config = dict(MOE_CONFIG, learning_rate=3e-3, batch_size=256, epochs=4, loss='l1', device='cpu')
        histories, seen = [], []

        def callback(epoch, model):
            stats = attention_statistics(model, data['x_val'][:64], data['sdf_val'][:64])
            seen.append((epoch, stats['effective_experts']))

        for cb in (None, callback):
            torch.manual_seed(0)
            model = build_model(config, data)
            history, _, _ = train_model(model, data, config, 'cpu', verbose=False, epoch_callback=cb)
            histories.append(history['val_mae'])
        self.assertEqual(histories[0], histories[1])
        self.assertEqual([e for e, _ in seen], [1, 2, 3, 4])
        self.assertTrue(all(1 <= eff <= MOE_CONFIG['experts'] for _, eff in seen))

    def test_attention_statistics_limits(self):
        from src.attention_diagnostics import attention_statistics
        data = sphere_dataset(seed=3)
        x = data['x_test'][:128]
        local = build_model(dict(MOE_CONFIG, distance_modulation=True, sigma_init=1e-3), data)
        stats = attention_statistics(local, x)
        self.assertAlmostEqual(stats['effective_experts'], 1.0, places=3)   # all weight on the nearest anchor
        self.assertAlmostEqual(stats['near8_mass'], 1.0, places=5)
        self.assertAlmostEqual(stats['attended_distance'], stats['nearest_distance'], places=5)
        uniform = build_model(dict(MOE_CONFIG, temperature=1e6), data)
        stats = attention_statistics(uniform, x, data['sdf_test'][:128])
        self.assertAlmostEqual(stats['effective_experts'], MOE_CONFIG['experts'], places=2)
        self.assertAlmostEqual(stats['near8_mass'], 8 / MOE_CONFIG['experts'], places=4)
        self.assertGreater(stats['logit_grad'], 0)


class TrainingTests(unittest.TestCase):
    config = {'model': 'mlp', 'seed': 0, 'hidden_dim': 32, 'hidden_layers': 3, 'activation': 'softplus',
              'learning_rate': 3e-3, 'batch_size': 256, 'epochs': 15, 'loss': 'l1',
              'eikonal_weight': 0.0, 'device': 'cpu'}

    def test_training_improves_and_keeps_best_validation(self):
        torch.manual_seed(0)
        data = sphere_dataset(seed=1)
        model = build_model(self.config)
        before = evaluate(model, data['x_val'], data['sdf_val'], 'cpu')['mae']
        history, _, _ = train_model(model, data, self.config, 'cpu', verbose=False)
        after = evaluate(model, data['x_val'], data['sdf_val'], 'cpu')['mae']
        self.assertLess(after, 0.5 * before)
        self.assertAlmostEqual(after, min(history['val_mae']), places=6)
        self.assertAlmostEqual(after, history['best_val_mae'], places=6)

    def test_seed_reproducibility(self):
        data = sphere_dataset(seed=1)
        results = []
        for _ in range(2):
            torch.manual_seed(self.config['seed'])
            model = build_model(self.config)
            history, _, _ = train_model(model, data, dict(self.config, epochs=3), 'cpu', verbose=False)
            results.append(history['val_mae'])
        np.testing.assert_allclose(results[0], results[1], rtol=1e-6)

    def test_full_experiment_writes_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / 'data' / 'processed' / 'sphere_test'
            folder.mkdir(parents=True)
            np.savez(folder / 'samples.npz', **sphere_dataset(seed=2))
            (folder / 'metadata.json').write_text(json.dumps({'dataset': 'analytic', 'shape_id': 'sphere'}))
            (root / 'data' / 'processed' / 'latest_dataset.json').write_text(
                json.dumps({'samples_path': 'data/processed/sphere_test/samples.npz'}))
            data, metadata, version = load_dataset(root)
            self.assertEqual((metadata['shape_id'], version), ('sphere', 'sphere_test'))

            result = run_experiment(root, dict(self.config, epochs=3), verbose=False)
            self.assertTrue(result['checkpoint'].exists())
            saved = torch.load(result['checkpoint'], map_location='cpu', weights_only=False)
            self.assertEqual(saved['epoch'], result['history']['best_epoch'])
            self.assertTrue((result['run_dir'] / 'history.json').exists())
            with (root / 'results' / 'metrics.csv').open() as handle:
                header = handle.readline().strip().split(',')
            for field in ['run_id', 'test_mae', 'test_mse', 'parameters', 'git_commit', 'query_ms']:
                self.assertIn(field, header)

    def test_metrics_header_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'metrics.csv'
            append_metrics({'run_id': 'a', 'test_mae': '1'}, path)
            append_metrics({'run_id': 'b', 'test_mae': '2', 'val_mae': '3'}, path)
            lines = path.read_text().splitlines()
            self.assertEqual(len(lines), 3)
            self.assertIn('val_mae', lines[0])
            self.assertNotIn(b'\r\n', path.read_bytes())

    def test_dataset_discovery_and_shape_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            roots = {
                '100028': root / 'moe-sdf-local' / 'data' / 'processed',
                '789077': root / 'moe-sdf-lite' / 'data' / 'processed',
            }
            for shape_id, processed in roots.items():
                folder = processed / f'thingi10k_{shape_id}_seed42_test'
                folder.mkdir(parents=True)
                np.savez(folder / 'samples.npz', **sphere_dataset(seed=int(shape_id) % 10))
                (folder / 'metadata.json').write_text(
                    json.dumps({'dataset': 'Thingi10K', 'shape_id': shape_id}))

            records = discover_datasets(root)
            self.assertEqual([record['shape_id'] for record in records], ['100028', '789077'])
            record = dataset_record_for_version(root, 'thingi10k_789077_seed42_test')
            self.assertEqual(record['shape_id'], '789077')
            selected = dataset_path_for_shape(root, '789077')
            self.assertEqual(selected.parent.name, 'thingi10k_789077_seed42_test')
            with self.assertRaises(FileNotFoundError):
                dataset_path_for_shape(root, 'missing')


if __name__ == '__main__':
    unittest.main()
