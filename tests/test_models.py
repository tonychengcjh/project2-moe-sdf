import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.data_utils import sphere_dataset
from src.models import MLPSDF, build_model, count_parameters, matched_mlp_config, mlp_parameter_count
from src.train import append_metrics, evaluate, load_dataset, run_experiment, train_model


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


if __name__ == '__main__':
    unittest.main()
