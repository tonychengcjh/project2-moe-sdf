"""Batch preparation of additional Thingi10K shapes with the existing preprocessing pipeline.

Selection
  Metadata of the thingi10k package at its pinned dataset revision: geometry_data.csv,
  input_summary.csv and contextual_data.csv. thingi10k.init() also downloads the 4 GB mesh
  archive, so only these CSV files are read here, with the field definitions of
  thingi10k.dataset() (closed = no boundary edges; genus = (2 - euler) / 2 for one closed,
  vertex-manifold component). Each selected raw STL is downloaded on its own from the same
  repository and revision.

  Filter: closed, edge and vertex manifold, oriented, no self-intersections, no degenerate or
  duplicated faces (the acceptance checks of src/preprocessing.py, as far as the metadata records
  them), one connected component, raw file in STL format, genus >= MIN_GENUS, faces <= MAX_FACES.
  MAX_FACES bounds the ground-truth cost: SDFQuery evaluates every query against every triangle.
  Ranking: one file per Thingiverse thing (the one with the most faces), GENUS_STRATA, and face
  count descending within a stratum. The first `per_stratum` accepted candidates of each stratum
  are kept. A rejected candidate is recorded with its reason and replaced by the next one.

Profiles (PROFILES)
  genus_strata   the selection above (default; handoff section 27)
  smooth_genus0  simple control shapes: genus 0, 10,000 to 20,000 faces, smooth surface by the
                 metadata dihedral angles (angle between adjacent face normals, radians): 95th
                 percentile <= 0.35 and maximum <= 1.2; ranked by the 95th percentile, ascending.
                 Before sampling, candidates with thin parts are rejected: the local thickness, the
                 distance from a surface sample to the opposite surface along the inward normal, is
                 below THIN['threshold'] on more than 1% of THIN['samples'] area-weighted samples.

Processing (the steps and parameters used for shape 100028 in notebook 01)
  read_stl -> validate_and_orient(half_extent) -> mesh_dataset(PreprocessConfig(seed=42))
  -> validate_dataset and surface-zero check -> build_metadata -> export_dataset -> reload check.
  src/preprocessing.py is used unchanged. data/processed/latest_dataset.json is restored after each
  export, so the notebooks keep loading the dataset they loaded before.

Outputs
  data/thingi10k_raw/<file_id>.stl                    raw input (ignored by Git)
  data/processed/thingi10k_<file_id>_seed42_<fp>/     samples, normalized mesh and metadata
  results/multi_shape/<output>.csv                    one row per processed candidate
  results/multi_shape/<output>.json                   selection rule, filter counts and the rows
  (<output> is batch_preprocess for genus_strata and batch_preprocess_smooth for smooth_genus0)

Command line (from the project root):
    python -m src.batch_preprocess [--profile genus_strata] [--workers 8] [--per_stratum 2]
"""
import argparse
import csv
import hashlib
import json
import shutil
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

REPO_ID = 'Thingi10K/Thingi10K'
MIN_GENUS = 2
MAX_FACES = 20000
GENUS_STRATA = ((2, 4), (5, 15), (16, 50), (51, None))
PER_STRATUM = 2
MAX_ATTEMPTS = 6          # candidates tried per stratum before giving up
RAW_DIR = Path('data') / 'thingi10k_raw'
OUT_DIR = Path('results') / 'multi_shape'
SEED = 42                 # PreprocessConfig(seed=42): the configuration of shape 100028
THIN = {'threshold': 0.04, 'samples': 20000, 'seed': 0}   # normalized units: 2.5% of the longest side
PROFILES = {
    'genus_strata': {'min_genus': MIN_GENUS, 'min_faces': 0, 'max_faces': MAX_FACES, 'strata': GENUS_STRATA,
                     'max_p95_dihedral': None, 'max_dihedral': None, 'rank_by': 'faces',
                     'max_thin_fraction': None, 'output': 'batch_preprocess'},
    'smooth_genus0': {'min_genus': 0, 'min_faces': 10000, 'max_faces': MAX_FACES, 'strata': ((0, 0),),
                      'max_p95_dihedral': 0.35, 'max_dihedral': 1.2, 'rank_by': 'p95_dihedral',
                      'max_thin_fraction': 0.01, 'output': 'batch_preprocess_smooth'},
}

CSV_FIELDS = ['stratum', 'rank', 'file_id', 'thing_id', 'name', 'category', 'license', 'genus', 'faces',
              'vertices', 'accepted', 'stage', 'reason', 'input_triangles', 'extent_x', 'extent_y',
              'extent_z', 'self_intersection_pairs', 'winding_probes', 'winding_mismatches',
              'max_surface_distance', 'train_negative_fraction', 'seconds', 'dataset_dir',
              'p95_dihedral', 'max_dihedral', 'thin_fraction']


def stratum_label(bounds):
    low, high = bounds
    return f'>={low}' if high is None else f'{low}-{high}'


def package_info():
    """Version, pinned dataset revision and known corrupt file ids of the thingi10k package."""
    import thingi10k
    from thingi10k._builder import DatasetConfig
    return {'thingi10k': thingi10k.__version__, 'revision': DatasetConfig.REVISION,
            'corrupt_file_ids': sorted(DatasetConfig.CORRUPT_FILE_IDS)}


def load_metadata(revision):
    """One row per file: geometry metadata joined with the thing id, raw link, license, category and name."""
    import polars as pl
    from huggingface_hub import hf_hub_download

    def read(name):
        path = hf_hub_download(REPO_ID, f'metadata/{name}.csv', repo_type='dataset', revision=revision)
        return pl.read_csv(path, ignore_errors=True)

    summary = read('input_summary').select(['ID', 'Thing ID', 'Link', 'License'])
    context = read('contextual_data').select(['Thing ID', 'Category', 'Name'])
    return (read('geometry_data').join(summary, left_on='file_id', right_on='ID', how='left')
            .join(context, on='Thing ID', how='left'))


def candidate_table(df, corrupt_ids=(), min_genus=MIN_GENUS, max_faces=MAX_FACES, strata=GENUS_STRATA,
                    min_faces=0, max_p95_dihedral=None, max_dihedral=None, rank_by='faces'):
    """Filter and rank the metadata. Returns (ranked candidate dicts, remaining count after each filter).

    rank_by 'faces': face count descending within a stratum; 'p95_dihedral': 95th percentile of the
    dihedral angle ascending (smoothest first).
    """
    import polars as pl
    col = pl.col
    genus = (2 - col('euler_characteristic')) // 2
    steps = [
        ('closed', col('num_boundary_edges') == 0),
        ('edge and vertex manifold', (col('edge_manifold') == 1) & (col('vertex_manifold') == 1)),
        ('oriented', col('oriented') == 1),
        ('no self-intersections', col('num_self_intersections') == 0),
        ('no degenerate or duplicated faces', (col('num_geometrical_degenerated_faces') == 0)
         & (col('num_combinatorial_degenerated_faces') == 0) & (col('num_duplicated_faces') == 0)),
        ('one connected component', col('num_connected_components') == 1),
        ('raw file is STL', col('Link').str.to_lowercase().str.ends_with('.stl')),
        (f'genus >= {min_genus}', (col('euler_characteristic') % 2 == 0) & (genus >= min_genus)),
        (f'faces <= {max_faces}', col('num_faces') <= max_faces),
    ]
    if min_faces:
        steps.append((f'faces >= {min_faces}', col('num_faces') >= min_faces))
    if max_p95_dihedral is not None or max_dihedral is not None:
        steps.append((f'dihedral angle p95 <= {max_p95_dihedral}, max <= {max_dihedral}',
                      (col('p95_dihedral_angle') <= (max_p95_dihedral if max_p95_dihedral is not None else np.inf))
                      & (col('max_dihedral_angle') <= (max_dihedral if max_dihedral is not None else np.inf))))
    d = df.filter(~col('file_id').is_in(list(corrupt_ids)))
    counts = {'files with metadata': d.height}
    for name, condition in steps:
        d = d.filter(condition.fill_null(False))
        counts[name] = d.height
    # One file per thing: files of one thing are often near copies or parts of the same model.
    key = pl.coalesce(col('Thing ID'), -col('file_id')).alias('_thing')
    d = (d.with_columns(genus.alias('genus'), key).sort(['num_faces', 'file_id'], descending=[True, False])
         .unique('_thing', keep='first', maintain_order=True))
    counts['one file per thing'] = d.height
    if rank_by == 'p95_dihedral':
        d = d.sort(['p95_dihedral_angle', 'file_id'])
    elif rank_by != 'faces':
        raise ValueError("rank_by must be 'faces' or 'p95_dihedral'.")
    ranked = []
    for index, (low, high) in enumerate(strata):
        part = d.filter((col('genus') >= low) & (col('genus') <= high if high is not None else pl.lit(True)))
        for rank, row in enumerate(part.iter_rows(named=True), start=1):
            ranked.append({'stratum_index': index, 'stratum': stratum_label((low, high)), 'rank': rank,
                           'file_id': int(row['file_id']), 'thing_id': row['Thing ID'], 'name': (row['Name'] or '').strip(),
                           'category': row['Category'], 'license': row['License'], 'genus': int(row['genus']),
                           'faces': int(row['num_faces']), 'vertices': int(row['num_vertices']),
                           'p95_dihedral': row.get('p95_dihedral_angle'), 'max_dihedral': row.get('max_dihedral_angle')})
        counts[f'stratum genus {stratum_label((low, high))}'] = part.height
    return ranked, counts


def thin_fraction(triangles, threshold=THIN['threshold'], samples=THIN['samples'], seed=THIN['seed']):
    """Area fraction of the surface whose local thickness is below threshold.

    Thickness at an area-weighted surface sample: distance along the inward normal to the next
    surface hit (Open3D ray casting). triangles must be oriented outward (validate_and_orient).
    """
    import open3d as o3d
    from src.data_utils import sample_surface
    from src.preprocessing import to_legacy_mesh
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(to_legacy_mesh(triangles)))
    points, normals = sample_surface(np.asarray(triangles, dtype=np.float64), samples, seed)
    rays = np.concatenate([points - 1e-5 * normals, -normals], axis=1).astype(np.float32)
    thickness = scene.cast_rays(o3d.core.Tensor(rays))['t_hit'].numpy()
    return float(np.mean(thickness < threshold))


def download_raw(root, file_id, revision):
    """Copy raw_meshes/<file_id>.stl of the pinned revision to data/thingi10k_raw/. Returns its path."""
    from huggingface_hub import hf_hub_download
    cached = Path(hf_hub_download(REPO_ID, f'raw_meshes/{file_id}.stl', repo_type='dataset', revision=revision))
    target = Path(root) / RAW_DIR / f'{file_id}.stl'
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(cached.read_bytes()).hexdigest()
    if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != digest:
        shutil.copyfile(cached, target)
    return target


def prepare_shape(root, source, config=None, max_thin_fraction=None, source_info=None):
    """Notebook 01 steps for one supported mesh, without the export. Runs in a worker process.

    With max_thin_fraction, a mesh whose thin_fraction exceeds it is rejected before sampling.
    Returns a dict with accepted, stage, reason and summary values; accepted shapes also carry
    'payload' = (arrays, metadata, triangles) for export_dataset.
    """
    from src.data_utils import read_mesh
    from src.preprocessing import (MeshValidationError, PreprocessConfig, SDFQuery, build_metadata, mesh_dataset,
                                   validate_and_orient, validate_dataset)
    config = config or PreprocessConfig(seed=SEED)
    root, source = Path(root), Path(source)
    out, stage, start = {'accepted': False}, 'read', time.perf_counter()
    try:
        raw = read_mesh(source)
        out['input_triangles'] = int(len(raw))
        stage = 'geometry checks'
        triangles, _, transform, quality = validate_and_orient(raw, half_extent=config.half_extent)
        extent = np.ptp(triangles.reshape(-1, 3), axis=0)
        out.update({'extent_x': float(extent[0]), 'extent_y': float(extent[1]), 'extent_z': float(extent[2]),
                    'self_intersection_pairs': quality['self_intersection_pairs']})
        stage = 'thin parts'
        out['thin_fraction'] = thin_fraction(triangles)
        if max_thin_fraction is not None and out['thin_fraction'] > max_thin_fraction:
            raise MeshValidationError(f"Thickness below {THIN['threshold']} on {out['thin_fraction']:.1%} of the "
                                      f'surface (limit {max_thin_fraction:.0%}).')
        stage = 'sampling and labels'
        arrays, diagnostics = mesh_dataset(triangles, config)
        checks = diagnostics['backend_checks']
        out.update({'winding_probes': checks['winding_probe_count'], 'winding_mismatches': checks['winding_sign_mismatches'],
                    'max_surface_distance': checks['max_surface_distance'],
                    'train_negative_fraction': diagnostics['split_summary']['train']['negative_fraction']})
        stage = 'dataset checks'
        validate_dataset(arrays)
        surface = float(np.abs(SDFQuery(triangles, config.ray_samples)(arrays['surface_points'])).max())
        if not surface < 2e-6:
            raise MeshValidationError(f'Surface samples have distance {surface:.3g} from the mesh.')
        metadata = build_metadata(source, root, config, transform, quality, diagnostics, arrays, source_info)
    except Exception as error:  # every failure is recorded; the batch continues with the next candidate
        out.update({'stage': stage, 'reason': f'{type(error).__name__}: {error}',
                    'seconds': round(time.perf_counter() - start, 1)})
        return out
    out.update({'accepted': True, 'stage': 'exported', 'reason': '', 'seconds': round(time.perf_counter() - start, 1),
                'payload': (arrays, metadata, triangles)})
    return out


def export_and_verify(root, arrays, metadata, triangles):
    """export_dataset, then the reload check of notebook 01. Returns the dataset folder."""
    from src.preprocessing import array_checksums, export_dataset, validate_dataset
    folder = export_dataset(root, arrays, metadata, triangles)
    with np.load(folder / 'samples.npz', allow_pickle=False) as archive:
        reloaded = dict(archive)
    saved = json.loads((folder / 'metadata.json').read_text())
    if not validate_dataset(reloaded) or array_checksums(reloaded) != saved['array_sha256']:
        raise RuntimeError(f'Reload check failed for {folder}.')
    return folder


def write_outputs(root, records, info, counts, args, profile='genus_strata'):
    settings = PROFILES[profile]
    out = Path(root) / OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    records = sorted(records, key=lambda r: (r['stratum_index'], r['rank']))
    with (out / f"{settings['output']}.csv").open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction='ignore', restval='')
        writer.writeheader()
        writer.writerows(records)
    ranking = {'faces': 'faces descending', 'p95_dihedral': '95th percentile dihedral angle ascending'}[settings['rank_by']]
    selection = {'profile': profile, 'min_genus': settings['min_genus'], 'min_faces': settings['min_faces'],
                 'max_faces': settings['max_faces'], 'genus_strata': [stratum_label(s) for s in settings['strata']],
                 'max_p95_dihedral': settings['max_p95_dihedral'], 'max_dihedral': settings['max_dihedral'],
                 'max_thin_fraction': settings['max_thin_fraction'], 'thin': THIN,
                 'per_stratum': args.per_stratum, 'max_attempts_per_stratum': args.max_attempts,
                 'ranking': f'one file per thing (most faces); {ranking} within a stratum'}
    from dataclasses import asdict
    from src.preprocessing import PreprocessConfig
    summary = {**info, 'selection': selection, 'preprocess_config': asdict(PreprocessConfig(seed=SEED)),
               'filter_counts': counts, 'accepted': [r['file_id'] for r in records if r['accepted']],
               'records': [{k: r.get(k) for k in CSV_FIELDS} for r in records]}
    (out / f"{settings['output']}.json").write_text(json.dumps(summary, indent=2) + '\n')


def run_batch(root, workers=8, per_stratum=PER_STRATUM, max_attempts=MAX_ATTEMPTS, profile='genus_strata'):
    root = Path(root).resolve()
    settings = PROFILES[profile]
    info = package_info()
    ranked, counts = candidate_table(load_metadata(info['revision']), info['corrupt_file_ids'],
                                     min_genus=settings['min_genus'], max_faces=settings['max_faces'],
                                     strata=settings['strata'], min_faces=settings['min_faces'],
                                     max_p95_dihedral=settings['max_p95_dihedral'],
                                     max_dihedral=settings['max_dihedral'], rank_by=settings['rank_by'])
    for name, value in counts.items():
        print(f'{name:40s} {value}', flush=True)
    queues = {i: [c for c in ranked if c['stratum_index'] == i] for i in range(len(settings['strata']))}
    accepted = {i: 0 for i in queues}
    attempts = {i: 0 for i in queues}
    pointer = root / 'data' / 'processed' / 'latest_dataset.json'
    saved_pointer = pointer.read_text() if pointer.exists() else None
    records, running = [], {}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        def submit_next(i):
            if attempts[i] >= max_attempts or not queues[i]:
                return
            entry = queues[i].pop(0)
            attempts[i] += 1
            path = download_raw(root, entry['file_id'], info['revision'])
            print(f"[{time.perf_counter() - t0:7.0f}s] start  {entry['file_id']} (genus {entry['genus']}, "
                  f"{entry['faces']} faces, stratum {entry['stratum']} rank {entry['rank']})", flush=True)
            running[pool.submit(prepare_shape, root, path, None, settings['max_thin_fraction'])] = entry

        for i in queues:
            for _ in range(per_stratum):
                submit_next(i)
        while running:
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                entry = running.pop(future)
                result = future.result()
                payload = result.pop('payload', None)
                if payload is not None:
                    try:
                        folder = export_and_verify(root, *payload)
                        result['dataset_dir'] = folder.relative_to(root).as_posix()
                    except Exception as error:
                        result.update({'accepted': False, 'stage': 'export', 'reason': f'{type(error).__name__}: {error}'})
                    finally:
                        if saved_pointer is None:
                            pointer.unlink(missing_ok=True)
                        else:
                            pointer.write_text(saved_pointer)
                records.append({**entry, **result})
                i = entry['stratum_index']
                status = 'ACCEPTED' if result['accepted'] else f"rejected at {result['stage']}: {result['reason']}"
                print(f"[{time.perf_counter() - t0:7.0f}s] finish {entry['file_id']} after {result['seconds']}s: {status}",
                      flush=True)
                if result['accepted']:
                    accepted[i] += 1
                else:
                    submit_next(i)
    return records, info, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--per_stratum', type=int, default=PER_STRATUM)
    ap.add_argument('--max_attempts', type=int, default=MAX_ATTEMPTS)
    ap.add_argument('--profile', choices=sorted(PROFILES), default='genus_strata')
    args = ap.parse_args()
    records, info, counts = run_batch(Path.cwd(), args.workers, args.per_stratum, args.max_attempts, args.profile)
    write_outputs(Path.cwd(), records, info, counts, args, args.profile)
    for r in sorted(records, key=lambda r: (r['stratum_index'], r['rank'])):
        print(f"{r['file_id']:>8} genus {r['genus']:>4} faces {r['faces']:>6} "
              f"{'accepted' if r['accepted'] else 'rejected: ' + r['reason']}")


if __name__ == '__main__':
    main()
