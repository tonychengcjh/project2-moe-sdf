import json
from pathlib import Path
import shutil
import tempfile
import unittest
import zipfile

import numpy as np

from src.batch_preprocess import export_and_verify
from src.data_utils import read_obj
from src.preprocessing import PreprocessConfig
from src.shapenet_preprocess import extract_shapenet_model, prepare_shapenet_model


SYNSET = '03636649'
MODEL = 'abcdef0123456789'
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def binvox_bytes(occupancy):
    flat = np.asarray(occupancy, dtype=np.uint8).ravel()
    pairs = []
    start = 0
    while start < len(flat):
        value = int(flat[start])
        end = start + 1
        while end < len(flat) and flat[end] == value and end - start < 255:
            end += 1
        pairs.extend((value, end - start))
        start = end
    dims = ' '.join(str(value) for value in occupancy.shape)
    return f'#binvox 1\ndim {dims}\ntranslate 0 0 0\nscale 1\ndata\n'.encode() + bytes(pairs)


class ShapeNetPreprocessTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / 'src').mkdir()
        for name in ('data_utils.py', 'preprocessing.py'):
            shutil.copy(PROJECT_ROOT / 'src' / name, self.root / 'src' / name)
        self.archive_dir = self.root / 'archives'
        self.archive_dir.mkdir()
        self.archive = self.archive_dir / f'{SYNSET}.zip'
        prefix = f'{SYNSET}/{MODEL}/models'
        occupancy = np.zeros((6, 6, 6), dtype=np.uint8)
        occupancy[2:4, 2:4, 2:4] = 1
        # The OBJ is deliberately open so auto mode must record its rejection and
        # fall back to the solid BINVOX representation.
        with zipfile.ZipFile(self.archive, 'w') as handle:
            handle.writestr(f'{prefix}/model_normalized.obj',
                            'v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n')
            handle.writestr(f'{prefix}/model_normalized.solid.binvox', binvox_bytes(occupancy))

    def tearDown(self):
        self.temporary.cleanup()

    def test_obj_reader_triangulates_faces_and_supports_negative_indices(self):
        path = self.root / 'quad.obj'
        path.write_text('v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf -4 -3 -2 -1\n')
        triangles = read_obj(path)
        self.assertEqual(triangles.shape, (2, 3, 3))
        self.assertTrue(np.isfinite(triangles).all())

    def test_selective_extraction(self):
        result = extract_shapenet_model(self.archive, SYNSET, MODEL, self.root / 'extracted')
        self.assertEqual(set(result['files']), {'obj', 'solid-binvox'})
        self.assertTrue(all(path.is_file() for path in result['files'].values()))
        with self.assertRaises(KeyError):
            extract_shapenet_model(self.archive, SYNSET, '0000000000000000', self.root / 'missing')

    def test_auto_fallback_runs_existing_pipeline_and_exports(self):
        config = PreprocessConfig(train_count=64, val_count=32, test_count=32, surface_count=32,
                                  validation_face_count=4)
        result = prepare_shapenet_model(
            self.root, SYNSET, MODEL, archive_dir=self.archive_dir,
            extract_root=self.root / 'raw', representation='auto', config=config,
        )
        self.assertTrue(result['accepted'], result)
        self.assertEqual(result['representation'], 'solid-binvox')
        self.assertEqual([attempt['accepted'] for attempt in result['attempts']], [False, True])
        folder = export_and_verify(self.root, *result['payload'])
        self.assertTrue(folder.name.startswith(f'shapenet_{MODEL}_seed42_'))
        metadata = json.loads((folder / 'metadata.json').read_text())
        self.assertEqual(metadata['dataset'], 'ShapeNetCore')
        self.assertEqual(metadata['shape_id'], MODEL)
        self.assertEqual(metadata['shapenet_synset_id'], SYNSET)
        self.assertEqual(metadata['geometry_representation'], 'solid-binvox')
        self.assertEqual(metadata['backend_checks']['face_probe_count'], 4)
        self.assertFalse(metadata['backend_checks']['face_probes_exhaustive'])
        pointer = json.loads((self.root / 'data/processed/latest_dataset.json').read_text())
        self.assertEqual(pointer['dataset'], 'ShapeNetCore')


if __name__ == '__main__':
    unittest.main()
