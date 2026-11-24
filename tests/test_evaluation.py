import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.evaluation import U_WINDOW, region_check, update_metrics, window_points
from src.train import append_metrics


def two_blocks(nx=40, ny=20, merged=False):
    """SDF-like grid: negative inside two separate blocks (or one block covering both)."""
    grid = np.ones((ny, nx))
    grid[5:15, 5:15] = -1
    grid[5:15, 25:35] = -1
    if merged:
        grid[5:15, 5:35] = -1
    return grid


class RegionCheckTests(unittest.TestCase):
    def test_perfect_prediction(self):
        truth = two_blocks()
        check = region_check(truth, truth)
        self.assertEqual((check['sign_error'], check['fill_error'], check['iou']), (0.0, 0.0, 1.0))
        self.assertEqual((check['pred_components'], check['true_components']), (2, 2))

    def test_merged_prediction(self):
        truth, pred = two_blocks(), two_blocks(merged=True)
        check = region_check(pred, truth)
        self.assertEqual(check['pred_components'], 1)
        self.assertAlmostEqual(check['sign_error'], 100 / 800)
        self.assertAlmostEqual(check['fill_error'], 1.0)   # the whole gap between the blocks is filled
        self.assertAlmostEqual(check['iou'], 200 / 300)

    def test_window_grid(self):
        points, xs, ys = window_points(U_WINDOW)
        self.assertEqual(points.shape, (len(xs) * len(ys), 3))
        np.testing.assert_allclose(points[:, 2], U_WINDOW['level'], atol=1e-7)
        self.assertAlmostEqual(xs[-1], U_WINDOW['xlim'][1])
        self.assertAlmostEqual(ys[0], U_WINDOW['ylim'][0])

    def test_update_metrics_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'metrics.csv'
            append_metrics({'run_id': 'a', 'test_mae': '1'}, path)
            append_metrics({'run_id': 'b', 'test_mae': '2'}, path)
            update_metrics(path, 'b', {'u_sign_error': 0.5})
            lines = path.read_text().splitlines()
            self.assertIn('u_sign_error', lines[0])
            self.assertTrue(lines[1].endswith(','))
            self.assertTrue(lines[2].endswith(',0.5'))
            with self.assertRaises(KeyError):
                update_metrics(path, 'missing', {'u_sign_error': 0})


if __name__ == '__main__':
    unittest.main()
