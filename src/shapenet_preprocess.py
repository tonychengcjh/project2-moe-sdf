"""Extract one ShapeNetCore model from a category ZIP and run the SDF pipeline.

The original OBJ is attempted first. ShapeNet OBJs are not guaranteed to be closed
manifolds, so ``--representation auto`` falls back to the archive's solid BINVOX
occupancy and converts it to a watertight marching-cubes surface. Both routes then
use the same validation, normalization, SDF sampling and export code as Thingi10K.

Example, from the repository root::

    python -m src.shapenet_preprocess \
      --synset_id 03636649 \
      --model_id f672eccfe1739e962dcf15e1dea29cf0
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile

from src.batch_preprocess import export_and_verify, prepare_shape
from src.preprocessing import PreprocessConfig, file_sha256


SHAPENET_ARCHIVE_DIRS = (
    Path('moe-sdf-local/data/Shapenet'),
    Path('data/Shapenet'),
    Path('data/shapenet'),
)
REPRESENTATION_FILES = {
    'obj': 'model_normalized.obj',
    'solid-binvox': 'model_normalized.solid.binvox',
}


def _validate_ids(synset_id, model_id):
    synset_id, model_id = str(synset_id), str(model_id)
    if not re.fullmatch(r'\d{8}', synset_id):
        raise ValueError('synset_id must contain exactly eight digits.')
    if not re.fullmatch(r'[0-9a-fA-F]{8,64}', model_id):
        raise ValueError('model_id must be an 8-64 character hexadecimal ShapeNet ID.')
    return synset_id, model_id.lower()


def locate_archive(root, synset_id, archive_dir=None):
    """Find ``<synset_id>.zip`` in an explicit or standard local data directory."""
    synset_id, _ = _validate_ids(synset_id, '00000000')
    root = Path(root).resolve()
    directories = [Path(archive_dir)] if archive_dir else list(SHAPENET_ARCHIVE_DIRS)
    checked = []
    for directory in directories:
        directory = directory if directory.is_absolute() else root / directory
        candidate = directory / f'{synset_id}.zip'
        checked.append(str(candidate))
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"ShapeNet archive {synset_id}.zip not found. Checked: {', '.join(checked)}")


def extract_shapenet_model(archive, synset_id, model_id, output_root):
    """Safely extract only one model's OBJ and solid BINVOX from a category ZIP.

    Exact members are read and written explicitly instead of calling ``ZipFile.extract``;
    unrelated files and unsafe archive paths are never materialized.
    """
    synset_id, model_id = _validate_ids(synset_id, model_id)
    archive, output_root = Path(archive), Path(output_root)
    if not archive.is_file():
        raise FileNotFoundError(archive)
    target_dir = output_root / synset_id / model_id / 'models'
    extracted, archive_members = {}, {}
    with zipfile.ZipFile(archive) as handle:
        names = handle.namelist()
        for representation, filename in REPRESENTATION_FILES.items():
            suffix = f'{synset_id}/{model_id}/models/{filename}'
            matches = [name for name in names if name.rstrip('/').endswith(suffix)]
            if len(matches) > 1:
                raise ValueError(f'Archive contains multiple members for {suffix}.')
            if not matches:
                continue
            member = matches[0]
            payload = handle.read(member)  # also verifies the member CRC
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / filename
            if not target.exists() or hashlib.sha256(target.read_bytes()).digest() != hashlib.sha256(payload).digest():
                temporary = target.with_suffix(target.suffix + '.tmp')
                temporary.write_bytes(payload)
                temporary.replace(target)
            extracted[representation] = target
            archive_members[representation] = member
    if not extracted:
        raise KeyError(f'Model {model_id} was not found in {archive.name}.')
    return {'files': extracted, 'archive_members': archive_members}


def _relative_or_absolute(path, root):
    try:
        return str(Path(path).resolve().relative_to(Path(root).resolve()))
    except ValueError:
        return str(Path(path).resolve())


def _source_info(root, archive, synset_id, model_id, representation, member):
    return {
        'dataset': 'ShapeNetCore',
        'shape_id': model_id,
        'source_url': f'https://huggingface.co/datasets/ShapeNet/shapenetcore-glb/tree/main/{synset_id}',
        'license_note': 'ShapeNet terms apply; raw archives and extracted models are local-only and are not committed.',
        'shapenet_synset_id': synset_id,
        'shapenet_model_id': model_id,
        'geometry_representation': representation,
        'archive_path': _relative_or_absolute(archive, root),
        'archive_member': member,
    }


def prepare_shapenet_model(root, synset_id, model_id, archive_dir=None, extract_root=None,
                           representation='auto', config=None):
    """Extract and preprocess one ShapeNet model; return the ``prepare_shape`` record.

    ``auto`` tries the original OBJ and, if any pipeline stage rejects it, tries the
    solid BINVOX fallback. The result contains ``attempts`` so the choice is explicit.
    """
    if representation not in ('auto', *REPRESENTATION_FILES):
        raise ValueError("representation must be 'auto', 'obj' or 'solid-binvox'.")
    root = Path(root).resolve()
    synset_id, model_id = _validate_ids(synset_id, model_id)
    archive = locate_archive(root, synset_id, archive_dir)
    output_root = Path(extract_root) if extract_root else root / 'data' / 'shapenet_raw'
    if not output_root.is_absolute():
        output_root = root / output_root
    extracted = extract_shapenet_model(archive, synset_id, model_id, output_root)
    order = list(REPRESENTATION_FILES) if representation == 'auto' else [representation]
    attempts = []
    for selected in order:
        source = extracted['files'].get(selected)
        if source is None:
            attempts.append({'representation': selected, 'accepted': False, 'stage': 'extract',
                             'reason': f'{REPRESENTATION_FILES[selected]} is absent from the archive.'})
            continue
        info = _source_info(root, archive, synset_id, model_id, selected,
                            extracted['archive_members'][selected])
        result = prepare_shape(root, source, config or PreprocessConfig(), source_info=info)
        attempts.append({key: result.get(key) for key in ('accepted', 'stage', 'reason', 'seconds')})
        attempts[-1]['representation'] = selected
        if result['accepted']:
            result['attempts'] = attempts
            result['representation'] = selected
            metadata = result['payload'][1]
            metadata['source_code_sha256']['shapenet_preprocess.py'] = file_sha256(__file__)
            metadata['representation_attempts'] = attempts
            return result
    return {'accepted': False, 'stage': 'all representations',
            'reason': 'ShapeNet OBJ and solid BINVOX were unavailable or rejected.',
            'attempts': attempts, 'representation': None}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--synset_id', required=True, help='Eight-digit ShapeNet category/synset ID.')
    parser.add_argument('--model_id', required=True, help='ShapeNet model ID inside the category archive.')
    parser.add_argument('--archive_dir', default=None, help='Directory containing <synset_id>.zip.')
    parser.add_argument('--extract_root', default='data/shapenet_raw',
                        help='Local directory for the selected extracted model (ignored by Git).')
    parser.add_argument('--representation', choices=('auto', 'obj', 'solid-binvox'), default='auto')
    parser.add_argument('--extract_only', action='store_true', help='Extract the selected model without SDF preprocessing.')
    parser.add_argument('--train_count', type=int, default=32768)
    parser.add_argument('--val_count', type=int, default=8192)
    parser.add_argument('--test_count', type=int, default=8192)
    parser.add_argument('--surface_count', type=int, default=4096)
    args = parser.parse_args()

    root = Path.cwd()
    archive = locate_archive(root, args.synset_id, args.archive_dir)
    if args.extract_only:
        result = extract_shapenet_model(archive, args.synset_id, args.model_id, root / args.extract_root)
        print(json.dumps({key: {name: str(path) for name, path in value.items()} for key, value in result.items()}, indent=2))
        return
    config = PreprocessConfig(train_count=args.train_count, val_count=args.val_count,
                              test_count=args.test_count, surface_count=args.surface_count)
    result = prepare_shapenet_model(root, args.synset_id, args.model_id, args.archive_dir,
                                    args.extract_root, args.representation, config)
    if not result['accepted']:
        raise RuntimeError(json.dumps(result, indent=2))
    folder = export_and_verify(root, *result['payload'])
    print(json.dumps({'dataset_dir': str(folder), 'representation': result['representation'],
                      'attempts': result['attempts']}, indent=2))


if __name__ == '__main__':
    main()
