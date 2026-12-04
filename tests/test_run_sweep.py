import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_utils import sphere_dataset
from src.models import build_model, count_parameters
from src.run_sweep import OUT_DIR, RUN_FIELDS, VARIANTS, model_configs, write_summary


class ModelConfigTests(unittest.TestCase):
    def test_twelve_variants_with_section_23_settings(self):
        configs = model_configs(sphere_dataset())
        self.assertEqual(list(configs), ['mlp_64', 'mlp_128', 'mlp_256', 'moe_k64', 'moe_mod_k64', 'mlp_matched_k64',
                                         'moe_k128', 'moe_mod_k128', 'mlp_matched_k128', 'moe_k256', 'moe_mod_k256',
                                         'mlp_matched_k256'])
        self.assertEqual(list(configs), VARIANTS)
        self.assertEqual([configs[f'mlp_matched_k{k}'][1]['hidden_dim'] for k in (64, 128, 256)], [67, 74, 87])
        self.assertTrue(configs['moe_mod_k256'][1]['distance_modulation'])
        self.assertFalse(configs['moe_k256'][1]['distance_modulation'])
        moe = build_model(dict(configs['moe_mod_k256'][1], seed=42), sphere_dataset())
        self.assertEqual(count_parameters(moe), 15602)
        for _, config in configs.values():
            self.assertEqual((config['epochs'], config['batch_size'], config['learning_rate']), (100, 512, 1e-3))
            self.assertNotIn('seed', config)
        longer = model_configs(sphere_dataset(), epochs=300)
        self.assertEqual(list(longer), VARIANTS)
        for variant, (label, config) in longer.items():
            self.assertEqual(config, dict(configs[variant][1], epochs=300))
            self.assertEqual(label, configs[variant][0])
        eikonal = model_configs(sphere_dataset(), eikonal_weight=0.1)
        for label, config in eikonal.values():
            self.assertEqual(config['eikonal_weight'], 0.1)


class SummaryTests(unittest.TestCase):
    def test_means_standard_deviations_and_comparisons(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / OUT_DIR
            out.mkdir(parents=True)
            values = {('1', 'moe_mod_k64'): [1.0, 3.0], ('1', 'mlp_matched_k64'): [4.0, 4.0],
                      ('2', 'moe_mod_k64'): [6.0, 6.0], ('2', 'mlp_matched_k64'): [5.0, 5.0]}
            with (out / 'runs.csv').open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=RUN_FIELDS, restval='')
                writer.writeheader()
                for (shape, variant), maes in values.items():
                    for seed, mae in zip((42, 43), maes):
                        writer.writerow({'shape_id': shape, 'variant': variant, 'label': variant, 'seed': seed,
                                         'status': 'ok', 'parameters': 1, 'test_mae': mae, 'volume_iou': mae / 10})
                writer.writerow({'shape_id': '1', 'variant': 'moe_mod_k64', 'seed': 44, 'status': 'failed: x'})
            summary = write_summary(tmp)
            self.assertEqual(list(summary['variant'].astype(str))[:2], ['moe_mod_k64', 'mlp_matched_k64'])
            self.assertEqual(list(dict.fromkeys(summary['shape_id'].astype(str))), ['1', '2', 'all'])
            summary = summary.set_index(['shape_id', 'variant'])
            self.assertEqual(summary.loc[('1', 'moe_mod_k64'), 'test_mae_mean'], 2.0)
            self.assertAlmostEqual(summary.loc[('1', 'moe_mod_k64'), 'test_mae_std'], np.sqrt(2.0))
            self.assertEqual(summary.loc[('1', 'moe_mod_k64'), 'n'], 2)       # the failed run is excluded
            self.assertEqual(summary.loc[('all', 'moe_mod_k64'), 'test_mae_mean'], 4.0)
            self.assertAlmostEqual(summary.loc[('all', 'moe_mod_k64'), 'test_mae_std'], np.sqrt(8.0))
            comparisons = pd.read_csv(out / 'comparisons.csv').set_index(['reference', 'metric'])
            mae = comparisons.loc[('mlp_matched_k64', 'test_mae')]
            self.assertEqual((mae['shapes'], mae['shapes_moe_better']), (2, 1))
            # shape 1: better by 2 with standard error 1 (not more than 2 SE); shape 2: worse by 1 with SE 0
            self.assertEqual((mae['shapes_moe_better_2se'], mae['shapes_moe_worse_2se']), (0, 1))
            self.assertAlmostEqual(mae['mean_relative_difference'], ((2 - 4) / 4 + (6 - 5) / 5) / 2)
            iou = comparisons.loc[('mlp_matched_k64', 'volume_iou')]
            self.assertEqual(iou['shapes_moe_better'], 1)


if __name__ == '__main__':
    unittest.main()
