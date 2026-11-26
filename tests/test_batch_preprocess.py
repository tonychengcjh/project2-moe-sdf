import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import open3d as o3d
import polars as pl

from src.batch_preprocess import candidate_table, export_and_verify, prepare_shape
from src.preprocessing import PreprocessConfig, triangles_of

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def metadata_row(file_id, thing, euler, faces, **changes):
    row = {'file_id': file_id, 'Thing ID': thing, 'euler_characteristic': euler, 'num_faces': faces,
           'num_vertices': faces // 2, 'num_boundary_edges': 0, 'edge_manifold': 1, 'vertex_manifold': 1,
           'oriented': 1, 'num_self_intersections': 0, 'num_geometrical_degenerated_faces': 0,
           'num_combinatorial_degenerated_faces': 0, 'num_duplicated_faces': 0, 'num_connected_components': 1,
           'Link': f'https://example.org/{file_id}.STL', 'Name': f'thing {thing}', 'Category': 'test', 'License': 'test'}
    row.update(changes)
    return row


def write_ascii_stl(path, triangles):
    lines = ['solid test']
    for triangle in triangles:
        lines += ['facet normal 0 0 0', 'outer loop', *[f'vertex {x!r} {y!r} {z!r}' for x, y, z in triangle.tolist()],
                  'endloop', 'endfacet']
    Path(path).write_text('\n'.join(lines + ['endsolid test']) + '\n')


class CandidateTableTests(unittest.TestCase):
    def test_filters_one_file_per_thing_and_ranking(self):
        rows = [
            metadata_row(1, 10, -2, 1000),                           # genus 2, replaced by file 2 of the same thing
            metadata_row(2, 10, -4, 2000),                           # genus 3, more faces
            metadata_row(3, 11, 0, 3000),                            # genus 1
            metadata_row(4, 12, -2, 3000, num_boundary_edges=4),     # open
            metadata_row(5, 13, -2, 3000, num_self_intersections=2),
            metadata_row(6, 14, -2, 3000, Link='https://example.org/6.obj'),
            metadata_row(7, 15, -2, 30000),                          # too many faces
            metadata_row(8, 16, -2, 3000),                           # corrupt id
            metadata_row(9, 17, -2, 3000, num_connected_components=2),
            metadata_row(20, 18, -10, 500),                          # genus 6
            metadata_row(21, 19, -8, 800),                           # genus 5, more faces than file 20
            metadata_row(22, 20, -200, 400),                         # genus 101
        ]
        ranked, counts = candidate_table(pl.DataFrame(rows), corrupt_ids=[8], max_faces=20000)
        self.assertEqual([(c['file_id'], c['stratum'], c['rank'], c['genus']) for c in ranked],
                         [(2, '2-4', 1, 3), (21, '5-15', 1, 5), (20, '5-15', 2, 6), (22, '>=51', 1, 101)])
        self.assertEqual(counts['files with metadata'], 11)
        self.assertEqual(counts['one file per thing'], 4)


class PrepareShapeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        (self.root / 'src').mkdir()
        for name in ('data_utils.py', 'preprocessing.py'):
            shutil.copy(PROJECT_ROOT / 'src' / name, self.root / 'src' / name)
        (self.root / 'data').mkdir()
        self.box = triangles_of(o3d.geometry.TriangleMesh.create_box())
        self.config = PreprocessConfig(train_count=64, val_count=32, test_count=32, surface_count=32)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_accepted_shape_exports_and_reloads(self):
        source = self.root / 'data' / '123.stl'
        write_ascii_stl(source, self.box)
        result = prepare_shape(self.root, source, self.config)
        self.assertTrue(result['accepted'], result.get('reason'))
        self.assertEqual(result['winding_mismatches'], 0)
        folder = export_and_verify(self.root, *result['payload'])
        metadata = json.loads((folder / 'metadata.json').read_text())
        self.assertEqual(metadata['shape_id'], '123')
        np.testing.assert_allclose(max(result['extent_x'], result['extent_y'], result['extent_z']), 1.6)

    def test_rejected_shape_records_stage_and_reason(self):
        source = self.root / 'data' / '124.stl'
        write_ascii_stl(source, np.concatenate([self.box, self.box + 0.5]))
        result = prepare_shape(self.root, source, self.config)
        self.assertFalse(result['accepted'])
        self.assertEqual(result['stage'], 'geometry checks')
        self.assertIn('self-intersections', result['reason'])
        self.assertNotIn('payload', result)


if __name__ == '__main__':
    unittest.main()
