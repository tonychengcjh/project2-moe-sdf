import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.evaluation import (U_WINDOW, ReconstructionReference, banded_truth, chamfer_distance, load_triangles,
                            marching_cubes, reconstruction_grid, region_check, update_metrics, window_points)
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


def box_triangles(half=0.5):
    """12 triangles of the axis-aligned cube [-half, half]^3."""
    corners = np.array([[x, y, z] for x in (-half, half) for y in (-half, half) for z in (-half, half)])
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return np.array([corners[[a, b, c]] for a, b, c, d in quads] + [corners[[a, c, d]] for a, b, c, d in quads])


def box_sdf(points, half=0.5, shift=0.0):
    q = np.abs(np.asarray(points, dtype=np.float64) - [shift, 0, 0]) - half
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0)


class ReconstructionTests(unittest.TestCase):
    config = {'padding': 0.1, 'step': 0.04, 'surface_samples': 4000, 'seed': 0}

    def test_chamfer_distance(self):
        a = np.zeros((1, 3))
        self.assertEqual(chamfer_distance(a, a), 0.0)
        self.assertAlmostEqual(chamfer_distance(a, np.array([[1.0, 0, 0]])), 2.0)

    def test_load_triangles_from_discovered_local_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / 'moe-sdf-local' / 'data' / 'processed' / 'thingi10k_1_seed42_test'
            folder.mkdir(parents=True)
            np.savez(folder / 'samples.npz', x_train=np.zeros((1, 3)), sdf_train=np.zeros((1, 1)),
                     x_val=np.zeros((1, 3)), sdf_val=np.zeros((1, 1)), x_test=np.zeros((1, 3)),
                     sdf_test=np.zeros((1, 1)))
            (folder / 'metadata.json').write_text('{"dataset": "Thingi10K", "shape_id": "1"}')
            triangles = box_triangles()
            np.savez(folder / 'normalized_mesh.npz', triangles=triangles)
            np.testing.assert_array_equal(load_triangles(root, folder.name), triangles)

    def test_exact_sdf_and_failures(self):
        reference = ReconstructionReference(box_triangles(), self.config, truth_fn=box_sdf)
        self.assertEqual(reference.components, 1)
        exact = reference.evaluate(reference.truth)
        self.assertEqual((exact['volume_iou'], exact['components'], exact['status']), (1.0, 1, 'ok'))
        self.assertAlmostEqual(exact['chamfer'], reference.chamfer_truth_grid)
        # Sampling floor and grid discretization are both small for a cube on this grid.
        self.assertLess(reference.chamfer_floor, 0.05)
        self.assertLess(reference.chamfer_truth_grid, reference.chamfer_floor + 0.04)

        shifted = reference.evaluate(box_sdf(reference.points, shift=0.2))
        self.assertLess(shifted['volume_iou'], 0.8)
        self.assertGreater(shifted['chamfer'], exact['chamfer'] + 0.05)

        empty = reference.evaluate(np.ones(reference.shape))
        self.assertEqual(empty['status'], 'failed: no zero crossing')
        self.assertTrue(np.isnan(empty['chamfer']))
        self.assertIsNone(marching_cubes(np.ones((4, 4, 4)), [np.arange(4.0)] * 3))

    def test_banded_truth_matches_sdf_query(self):
        import open3d as o3d
        from src.preprocessing import SDFQuery, triangles_of
        torus = triangles_of(o3d.geometry.TriangleMesh.create_torus(torus_radius=0.5, tube_radius=0.2))
        points, _ = reconstruction_grid(torus, 0.1, 0.05)
        band = 0.1
        banded, exact = banded_truth(torus, points, band, tile=0.15), SDFQuery(torus)(points)
        np.testing.assert_array_equal(banded < 0, exact < 0)
        near = np.abs(exact[:, 0]) < band / 2
        self.assertGreater(near.sum(), 1000)
        np.testing.assert_array_equal(banded[near], exact[near])
        np.testing.assert_allclose(banded, exact, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
