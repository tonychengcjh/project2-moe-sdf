"""Run with: python -m unittest discover -s tests -v."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import open3d as o3d

from src.preprocessing import (
    MeshValidationError, PreprocessConfig, SDFQuery, array_checksums,
    export_dataset, mesh_dataset, point_triangle_distances,
    triangles_of, validate_and_orient, validate_dataset,
)


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.box = triangles_of(o3d.geometry.TriangleMesh.create_box())
        self.triangles, _, _, _ = validate_and_orient(self.box)
        self.config = PreprocessConfig(train_count=64, val_count=32, test_count=32, surface_count=32)

    def test_analytic_box_distances_and_sign(self):
        x = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 1], [0.8, 0, 0]])
        np.testing.assert_allclose(SDFQuery(self.triangles)(x)[:, 0],
                                   [-0.8, 0.2, np.sqrt(0.12), 0], atol=1e-7)

    def test_triangle_interior_edges_vertices_and_skinny_face(self):
        tri = np.array([[[0., 0, 0], [1, 0, 0], [0, 1, 0]]])
        points = np.array([[0.2, 0.2, 1], [-1, 0, 0], [1, 1, 0]])
        np.testing.assert_allclose(point_triangle_distances(points, tri), [1, 1, np.sqrt(0.5)], atol=1e-12)
        thin = np.array([[[0., 0, 0], [1, 0, 0], [0.8, 1e-6, 0]]])
        np.testing.assert_allclose(point_triangle_distances(thin.mean(axis=1), thin), 0, atol=1e-12)

    def test_reversed_orientation_is_corrected(self):
        t, _, _, quality = validate_and_orient(self.box[:, [0, 2, 1]])
        self.assertEqual(quality['outward_flipped_components'], [0])
        self.assertLess(float(SDFQuery(t)(np.array([[0, 0, 0]]))[0, 0]), 0)

    def test_reject_open_duplicate_intersecting_and_nested_meshes(self):
        cases = [self.box[:-1], np.concatenate([self.box, self.box[:1]]),
                 np.concatenate([self.box, self.box + 0.5]),
                 np.concatenate([self.box, self.box * 0.5 + 0.25])]
        for triangles in cases:
            with self.subTest(triangles=len(triangles)):
                with self.assertRaises(MeshValidationError):
                    validate_and_orient(triangles)

    def test_determinism_disjoint_splits_and_unit_normals(self):
        a, diagnostics = mesh_dataset(self.triangles, self.config)
        b, _ = mesh_dataset(self.triangles, self.config)
        self.assertEqual(array_checksums(a), array_checksums(b))
        self.assertEqual(diagnostics['backend_checks']['winding_sign_mismatches'], 0)
        self.assertTrue(validate_dataset(a))
        a['x_val'][0] = a['x_train'][0]
        with self.assertRaisesRegex(ValueError, 'Overlapping'):
            validate_dataset(a)

    def test_export_roundtrip_rerun_and_corruption_detection(self):
        a, _ = mesh_dataset(self.triangles, self.config)
        metadata = {'source_sha256': 'test', 'shape_id': 'cube', 'config': {'seed': 42},
                    'source_code_sha256': {}, 'software': {}, 'array_sha256': array_checksums(a)}
        with tempfile.TemporaryDirectory() as temp:
            path = export_dataset(temp, a, metadata, self.triangles)
            self.assertEqual(export_dataset(temp, a, metadata, self.triangles), path)
            pointer = json.loads((Path(temp) / 'data/processed/latest_dataset.json').read_text())
            self.assertTrue((Path(temp) / pointer['samples_path']).exists())
            a['sdf_train'][0] += 1
            np.savez_compressed(path / 'samples.npz', **a)
            with self.assertRaises(FileExistsError):
                export_dataset(temp, a, metadata, self.triangles)

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            PreprocessConfig(ray_samples=2).validate()
        with self.assertRaises(ValueError):
            PreprocessConfig(half_extent=2).validate()


if __name__ == '__main__':
    unittest.main()
