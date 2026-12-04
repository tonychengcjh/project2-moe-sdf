"""Validated, reproducible per-shape SDF preprocessing using Open3D on CPU.

Supported geometry: closed, non-self-intersecting, orientable meshes whose
connected components are disjoint and non-nested. Invalid meshes are rejected;
we never silently fill holes, delete components, or change vertex positions.
"""

from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import tempfile

import numpy as np
import open3d as o3d

from src.data_utils import inspect_triangles, normalize_triangles, read_mesh, sample_surface


class MeshValidationError(ValueError):
    """A mesh does not satisfy the supported solid-geometry assumptions."""


@dataclass(frozen=True)
class PreprocessConfig:
    seed: int = 42
    train_count: int = 32768
    val_count: int = 8192
    test_count: int = 8192
    surface_count: int = 4096
    near_fraction: float = 0.5
    near_sigmas: tuple = (0.005, 0.03)
    half_extent: float = 0.8
    query_half_extent: float = 1.0
    chunk_size: int = 8192
    ray_samples: int = 5
    validation_face_count: int = 512

    def validate(self):
        for key in ('train_count', 'val_count', 'test_count', 'surface_count', 'chunk_size',
                    'validation_face_count'):
            value = getattr(self, key)
            if type(value) is not int or value <= 0:
                raise ValueError(f'{key} must be a positive integer.')
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError('seed must be a nonnegative integer.')
        if not 0 < self.half_extent < self.query_half_extent:
            raise ValueError('The mesh must fit strictly inside the query box.')
        if not 0 < self.near_fraction < 1:
            raise ValueError('near_fraction must be between zero and one.')
        if not self.near_sigmas or not all(np.isfinite(s) and s > 0 for s in self.near_sigmas):
            raise ValueError('near_sigmas must contain positive finite values.')
        if type(self.ray_samples) is not int or self.ray_samples <= 0 or self.ray_samples % 2 == 0:
            raise ValueError('ray_samples must be a positive odd integer.')


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def to_legacy_mesh(triangles):
    triangles = np.asarray(triangles, dtype=np.float64)
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or len(triangles) == 0:
        raise ValueError('Expected nonempty triangles with shape [F, 3, 3].')
    if not np.isfinite(triangles).all():
        raise ValueError('Mesh coordinates must be finite.')
    vertices, inverse = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    return o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices),
        o3d.utility.Vector3iVector(inverse.reshape(-1, 3)),
    )


def triangles_of(mesh):
    return np.asarray(mesh.vertices)[np.asarray(mesh.triangles)].copy()


class SDFQuery:
    """Float64 point-triangle distance, signed by Open3D ray parity.

    The all-triangle distance pass avoids float32 closest-point cancellation on
    skinny triangles. It is intended for preprocessing modest meshes, not for
    benchmarking neural-query speed. Memory is bounded by the pair budget.
    """

    def __init__(self, triangles, ray_samples=5):
        if ray_samples <= 0 or ray_samples % 2 == 0:
            raise ValueError('ray_samples must be positive and odd.')
        self.scene = o3d.t.geometry.RaycastingScene(nthreads=1)
        self.triangles = np.asarray(triangles, dtype=np.float64)
        tensor_mesh = o3d.t.geometry.TriangleMesh.from_legacy(to_legacy_mesh(triangles))
        self.scene.add_triangles(tensor_mesh)
        self.ray_samples = ray_samples

    def __call__(self, points, chunk_size=8192):
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError('Expected finite query points [N, 3].')
        if chunk_size <= 0:
            raise ValueError('chunk_size must be positive.')
        result = np.empty((len(points), 1), dtype=np.float32)
        chunk_size = min(chunk_size, max(1, 250000 // len(self.triangles)))
        for start in range(0, len(points), chunk_size):
            batch = np.ascontiguousarray(points[start:start + chunk_size])
            tensor = o3d.core.Tensor(batch)
            occupancy = self.scene.compute_occupancy(tensor, nthreads=1, nsamples=self.ray_samples).numpy()
            unsigned = point_triangle_distances(batch.astype(np.float64), self.triangles)
            result[start:start + chunk_size, 0] = unsigned * (1 - 2 * occupancy)
        if not np.isfinite(result).all():
            raise RuntimeError('The SDF backend returned nonfinite values.')
        return result


def point_triangle_distances(points, triangles):
    """Minimum Euclidean distance over triangle interiors and edge segments."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac = b - a, c - a
    normal = np.cross(ab, ac)
    normal_squared = np.sum(normal * normal, axis=1)
    if (normal_squared <= 0).any():
        raise ValueError('Distance queries require nondegenerate triangles.')
    offset = points[:, None, :] - a[None, :, :]
    u = np.einsum('bfi,fi->bf', np.cross(offset, ac), normal) / normal_squared
    v = np.einsum('bfi,fi->bf', np.cross(ab, offset), normal) / normal_squared
    inside = (u >= 0) & (v >= 0) & (u + v <= 1)
    plane_squared = np.einsum('bfi,fi->bf', offset, normal) ** 2 / normal_squared
    distances_squared = np.where(inside, plane_squared, np.inf)
    for start, end in ((a, b), (b, c), (c, a)):
        direction = end - start
        offset = points[:, None, :] - start[None, :, :]
        fraction = np.clip(np.einsum('bfi,fi->bf', offset, direction) / np.sum(direction * direction, axis=1), 0, 1)
        difference = offset - fraction[:, :, None] * direction[None, :, :]
        distances_squared = np.minimum(distances_squared, np.sum(difference * difference, axis=2))
    return np.sqrt(np.maximum(distances_squared.min(axis=1), 0))


def winding_numbers(points, triangles, chunk_size=64):
    """Independent solid-angle containment check, away from the surface."""
    result = []
    for start in range(0, len(points), chunk_size):
        vectors = triangles[None, :, :, :] - np.asarray(points[start:start + chunk_size])[:, None, None, :]
        a, b, c = vectors[:, :, 0], vectors[:, :, 1], vectors[:, :, 2]
        la, lb, lc = (np.linalg.norm(v, axis=-1) for v in (a, b, c))
        numerator = np.einsum('bfi,bfi->bf', a, np.cross(b, c))
        denominator = la * lb * lc + np.sum(a * b, axis=-1) * lc + np.sum(b * c, axis=-1) * la + np.sum(c * a, axis=-1) * lb
        result.append((2 * np.arctan2(numerator, denominator)).sum(axis=1) / (4 * np.pi))
    return np.concatenate(result) if result else np.empty(0)


def validate_and_orient(triangles, half_extent=0.8):
    """Normalize, validate solid geometry, and orient every component outward."""
    normalized, transform = normalize_triangles(np.asarray(triangles), half_extent)
    basic, _ = inspect_triangles(normalized)
    bad = [k for k in ('boundary_edges', 'nonmanifold_edges', 'zero_area_faces', 'duplicate_faces') if basic[k]]
    mesh = to_legacy_mesh(normalized)
    quality = {
        **basic,
        'vertex_manifold': bool(mesh.is_vertex_manifold()),
        'orientable': bool(mesh.is_orientable()),
        'self_intersection_pairs': int(len(mesh.get_self_intersecting_triangles())),
        'self_intersections_checked': True,
    }
    area2 = np.linalg.norm(np.cross(normalized[:, 1] - normalized[:, 0], normalized[:, 2] - normalized[:, 0]), axis=1)
    quality['near_degenerate_faces'] = int((area2 < 1e-12).sum())
    if not quality['vertex_manifold']:
        bad.append('nonmanifold vertices')
    if not quality['orientable']:
        bad.append('nonorientable surface')
    if quality['self_intersection_pairs']:
        bad.append('self-intersections')
    if quality['near_degenerate_faces']:
        bad.append('near-degenerate faces')
    if bad:
        raise MeshValidationError('Rejected mesh: ' + ', '.join(bad))
    if not mesh.orient_triangles():
        raise MeshValidationError('Could not consistently orient triangles.')
    oriented = triangles_of(mesh)
    labels, _, _ = mesh.cluster_connected_triangles()
    labels = np.asarray(labels)
    flips = []
    volumes = []
    for label in np.unique(labels):
        component = oriented[labels == label]
        centered = component - component.mean(axis=(0, 1))
        volume = np.einsum('ij,ij->i', centered[:, 0], np.cross(centered[:, 1], centered[:, 2])).sum() / 6
        if abs(volume) < 1e-12:
            raise MeshValidationError('A component has negligible enclosed volume.')
        if volume < 0:
            oriented[labels == label] = component[:, [0, 2, 1], :]
            flips.append(int(label))
        volumes.append(float(abs(volume)))
    # With no surface intersections, one surface vertex per connected component
    # suffices to detect containment. Nested shells require an explicit policy.
    component_ids = np.unique(labels)
    for outer in component_ids:
        other = [oriented[labels == inner][0, 0] for inner in component_ids if inner != outer]
        if other and (np.abs(winding_numbers(np.asarray(other), oriented[labels == outer])) > 0.5).any():
            raise MeshValidationError('Nested components are unsupported; specify cavity/union semantics first.')
    final, _ = inspect_triangles(oriented)
    quality.update({
        'accepted': True, 'component_count': int(len(component_ids)),
        'component_volumes_normalized': volumes, 'outward_flipped_components': flips,
        'winding_corrected': not np.array_equal(normalized, oriented),
        'nested_components': False, 'component_policy': 'all disjoint non-nested components retained',
        'final_inconsistent_shared_edges': final['inconsistent_shared_edges'],
    })
    return oriented, labels, transform, quality


def audit_file(path):
    path = Path(path)
    report = {'file': path.name, 'source_sha256': file_sha256(path), 'accepted': False}
    try:
        triangles = read_mesh(path)
        basic, _ = inspect_triangles(triangles)
        report.update(basic)
        mesh = to_legacy_mesh(triangles)
        report.update({
            'vertex_manifold': bool(mesh.is_vertex_manifold()),
            'self_intersection_pairs': int(len(mesh.get_self_intersecting_triangles())),
            'self_intersections_checked': True,
        })
        _, _, _, quality = validate_and_orient(triangles)
        report.update(quality)
    except (ValueError, RuntimeError) as error:
        report['reason'] = str(error)
    return report


def validate_query_backend(triangles, query, seed=42, face_probe_count=512):
    """Verify signs and distances with deterministic face probes and winding parity.

    Topology and self-intersections are still checked on the complete mesh by
    ``validate_and_orient``. Sampling face probes here avoids an O(F^2) distance
    pass on complex meshes while retaining an explicit, reproducible sign check.
    """
    if type(face_probe_count) is not int or face_probe_count <= 0:
        raise ValueError('face_probe_count must be a positive integer.')
    triangles = np.asarray(triangles)
    rng = np.random.default_rng(seed)
    if len(triangles) > face_probe_count:
        face_ids = np.sort(rng.choice(len(triangles), face_probe_count, replace=False))
        probe_triangles = triangles[face_ids]
    else:
        probe_triangles = triangles
    cross = np.cross(probe_triangles[:, 1] - probe_triangles[:, 0],
                     probe_triangles[:, 2] - probe_triangles[:, 0])
    normals = cross / np.linalg.norm(cross, axis=1, keepdims=True)
    centers = probe_triangles.mean(axis=1)
    # Conservative offset per face, relative to its minimum altitude.
    edge_lengths = np.linalg.norm(probe_triangles - probe_triangles[:, [1, 2, 0]], axis=2)
    min_altitude = np.linalg.norm(cross, axis=1) / edge_lengths.max(axis=1)
    epsilon = np.minimum(1e-4, min_altitude * 0.01)[:, None]
    inside = query(centers - epsilon * normals)[:, 0]
    outside = query(centers + epsilon * normals)[:, 0]
    if not (inside < 0).all() or not (outside > 0).all():
        raise MeshValidationError('Face-normal offset probes failed the inside/outside sign check.')
    surface_error = float(np.abs(query(centers)).max())
    if surface_error > 2e-6:
        raise MeshValidationError('Unexpected nonzero distance on the surface.')
    far = np.array([[2, 2, 2], [-2, -2, -2], [2, -2, 2]], dtype=np.float32)
    if not (query(far) > 0).all():
        raise MeshValidationError('Far-field exterior probes must have positive SDF.')
    random_probes = rng.uniform(-1, 1, (512, 3))
    probes = np.concatenate([random_probes, centers - epsilon * normals, centers + epsilon * normals])
    distances = np.concatenate([query(random_probes)[:, 0], inside, outside])
    mask = np.abs(distances) > 2e-6
    winding_inside = np.abs(winding_numbers(probes[mask], triangles)) > 0.5
    mismatch = int(np.count_nonzero(winding_inside != (distances[mask] < 0)))
    if mismatch:
        raise MeshValidationError(f'Ray casting disagrees with winding containment on {mismatch} probes.')
    return {'face_probe_count': int(len(centers)), 'total_face_count': int(len(triangles)),
            'face_probes_exhaustive': bool(len(centers) == len(triangles)), 'all_offset_signs_passed': True,
            'max_surface_distance': surface_error, 'winding_probe_count': int(mask.sum()),
            'winding_sign_mismatches': mismatch, 'far_field_signs_passed': True}


def mesh_dataset(triangles, config=PreprocessConfig()):
    """Build independent query splits; SDF is computed at stored float32 points."""
    config.validate()
    query = SDFQuery(triangles, config.ray_samples)
    validation = validate_query_backend(triangles, query, config.seed, config.validation_face_count)
    streams = np.random.SeedSequence(config.seed).spawn(4)
    arrays = {}
    summary = {}
    for split, count, stream in zip(('train', 'val', 'test'),
                                    (config.train_count, config.val_count, config.test_count), streams[:3]):
        rng = np.random.default_rng(stream)
        near_count = int(count * config.near_fraction)
        if near_count == 0 or near_count == count:
            raise ValueError('Each split must contain both uniform and near-surface points.')
        # Separate surface pool per split; no shared noise anchors across splits.
        surface_seed = int(rng.integers(0, 2**32))
        near, _ = sample_surface(triangles, near_count, surface_seed)
        noise_ids = np.arange(near_count) % len(config.near_sigmas)
        rng.shuffle(noise_ids)
        sigmas = np.asarray(config.near_sigmas)[noise_ids, None]
        near = near + rng.normal(size=near.shape) * sigmas
        uniform = rng.uniform(-config.query_half_extent, config.query_half_extent, (count - near_count, 3))
        points = np.concatenate([near, uniform]).astype(np.float32)
        # Gaussian perturbations are intentionally not clipped to the query box.
        regions = np.concatenate([noise_ids + 1, np.zeros(len(uniform), dtype=int)]).astype(np.uint8)
        order = rng.permutation(count)
        points, regions = points[order], regions[order]
        distances = query(points, config.chunk_size)
        arrays[f'x_{split}'], arrays[f'sdf_{split}'] = points, distances
        arrays[f'region_{split}'] = regions
        summary[split] = {'count': count, 'negative_fraction': float((distances < 0).mean()),
                          'min_sdf': float(distances.min()), 'max_sdf': float(distances.max()),
                          'near_surface_count': near_count, 'uniform_count': count - near_count}
        if not (distances < 0).any() or not (distances > 0).any():
            raise MeshValidationError(f'{split} is missing interior or exterior examples.')
    surface_seed = int(np.random.default_rng(streams[3]).integers(0, 2**32))
    arrays['surface_points'], arrays['surface_normals'] = sample_surface(triangles, config.surface_count, surface_seed)
    validate_dataset(arrays)
    return arrays, {'backend_checks': validation, 'split_summary': summary}


def validate_dataset(arrays):
    point_sets = []
    for split in ('train', 'val', 'test'):
        x, y = arrays[f'x_{split}'], arrays[f'sdf_{split}']
        if x.ndim != 2 or x.shape[1] != 3 or y.shape != (len(x), 1) or not len(x):
            raise ValueError(f'Invalid {split} shapes.')
        if x.dtype != np.float32 or y.dtype != np.float32 or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f'Invalid {split} dtype or nonfinite values.')
        rows = np.ascontiguousarray(x).view(np.dtype((np.void, x.dtype.itemsize * 3))).ravel()
        unique = np.unique(rows)
        if len(unique) != len(x):
            raise ValueError(f'Duplicate coordinates within {split}.')
        for previous in point_sets:
            if np.intersect1d(previous, unique).size:
                raise ValueError('Overlapping coordinates across query splits.')
        point_sets.append(unique)
    p, n = arrays['surface_points'], arrays['surface_normals']
    if p.shape != n.shape or p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError('Invalid surface arrays.')
    if not np.isfinite(n).all() or not np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-5):
        raise ValueError('Surface normals must be finite unit vectors.')
    return True


def array_checksums(arrays):
    return {key: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
            for key, value in sorted(arrays.items())}


def build_metadata(source, root, config, transform, quality, diagnostics, arrays, source_info=None):
    root, source = Path(root), Path(source)
    source_info = dict(source_info or {})
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=root, text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    try:
        source_path = str(source.relative_to(root))
    except ValueError:
        source_path = str(source)
    metadata = {
        'schema_version': 1, 'dataset': source_info.pop('dataset', 'Thingi10K'),
        'shape_id': source_info.pop('shape_id', source.stem),
        'source_path': source_info.pop('source_path', source_path), 'source_sha256': file_sha256(source),
        'source_url': source_info.pop(
            'source_url', f'https://huggingface.co/datasets/Thingi10K/Thingi10K/blob/main/raw_meshes/{source.name}'),
        'license_note': source_info.pop(
            'license_note', 'Source object license applies; raw meshes are not redistributed in Git.'),
        'source_format': source.suffix.lower().lstrip('.'),
        'config': asdict(config), 'normalization': transform,
        'sign_convention': 'negative_inside', 'distance_units': 'normalized coordinates',
        'inverse_transform': 'x_original = x_normalized / scale + center; sdf_original = sdf_normalized / scale',
        'sampling_regions': {'0': 'uniform query box', **{str(i + 1): f'Gaussian surface noise sigma={s}' for i, s in enumerate(config.near_sigmas)}},
        'gaussian_points_clipped': False, 'split_protocol': 'independent RNG streams and surface anchors; per-shape fitting',
        'backend': 'float64 all-triangle Euclidean distance; Open3D CPU ray-parity sign',
        'geometry_quality': quality, **diagnostics,
        'arrays': {k: {'shape': list(v.shape), 'dtype': str(v.dtype)} for k, v in arrays.items()},
        'array_sha256': array_checksums(arrays),
        'software': {**{k: importlib.metadata.version(k) for k in ('numpy', 'open3d')}, 'python': platform.python_version()},
        'git_commit': commit, 'working_tree_dirty': dirty,
        'source_code_sha256': {name: file_sha256(root / 'src' / name) for name in ('data_utils.py', 'preprocessing.py')},
    }
    metadata.update(source_info)
    return metadata


def export_dataset(root, arrays, metadata, triangles):
    """Atomic first export; safe idempotent reruns; reject mismatched artifacts."""
    root = Path(root)
    identity = {k: metadata[k] for k in ('source_sha256', 'config', 'source_code_sha256', 'software')}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:10]
    dataset = metadata.get('dataset', 'Thingi10K')
    dataset_name = str(dataset).lower()
    if dataset_name == 'thingi10k':
        prefix = 'thingi10k'
    elif dataset_name.startswith('shapenet'):
        prefix = 'shapenet'
    else:
        prefix = re.sub(r'[^a-z0-9]+', '-', dataset_name).strip('-')
    folder = root / 'data' / 'processed' / f"{prefix}_{metadata['shape_id']}_seed{metadata['config']['seed']}_{fingerprint}"
    folder.parent.mkdir(parents=True, exist_ok=True)
    if folder.exists():
        existing = json.loads((folder / 'metadata.json').read_text())
        with np.load(folder / 'samples.npz', allow_pickle=False) as archive:
            existing_arrays = dict(archive)
        if (existing['array_sha256'] != array_checksums(existing_arrays)
                or existing['array_sha256'] != array_checksums(arrays)):
            raise FileExistsError('Existing dataset differs or is corrupted; no files overwritten.')
        with np.load(folder / 'normalized_mesh.npz', allow_pickle=False) as archive:
            if not np.array_equal(archive['triangles'], triangles):
                raise FileExistsError('Existing normalized mesh differs; no files overwritten.')
    else:
        import shutil
        staging = Path(tempfile.mkdtemp(prefix='.preprocess-', dir=folder.parent))
        try:
            np.savez_compressed(staging / 'samples.npz', **arrays)
            np.savez_compressed(staging / 'normalized_mesh.npz', triangles=triangles)
            (staging / 'metadata.json').write_text(json.dumps(metadata, indent=2, sort_keys=True) + '\n')
            staging.rename(folder)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    pointer = {'dataset_dir': str(folder.relative_to(root)), 'samples_path': str((folder / 'samples.npz').relative_to(root)),
               'dataset': dataset, 'shape_id': metadata['shape_id']}
    pointer_path = folder.parent / 'latest_dataset.json'
    temporary = pointer_path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(pointer, indent=2) + '\n')
    temporary.replace(pointer_path)
    return folder
