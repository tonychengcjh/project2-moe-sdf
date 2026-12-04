"""Small, dependency-light helpers for the data preparation notebook.

Topology checks do not certify the absence of self-intersections.
"""

import re
import struct
from pathlib import Path

import numpy as np


def read_stl(path):
    """Read binary or ASCII STL triangles as float64 [F, 3, 3]."""
    data = Path(path).read_bytes()
    count = struct.unpack_from('<I', data, 80)[0] if len(data) >= 84 else 0
    if len(data) == 84 + 50 * count:
        dtype = np.dtype([
            ('normal', '<f4', (3,)), ('vertices', '<f4', (3, 3)), ('attribute', '<u2'),
        ])
        triangles = np.frombuffer(data, dtype=dtype, offset=84, count=count)['vertices'].astype(float)
    else:
        lines = re.findall(r'^\s*vertex\s+([^\r\n]+)', data.decode('ascii'), re.M | re.I)
        triangles = np.asarray([[float(x) for x in line.split()] for line in lines]).reshape(-1, 3, 3)
    if len(triangles) == 0 or not np.isfinite(triangles).all():
        raise ValueError(f'Empty mesh or nonfinite coordinates: {path}')
    return triangles


def read_obj(path):
    """Read OBJ geometry as float64 triangles, triangulating polygon faces by a fan.

    Texture coordinates, normals, materials and object/group records are intentionally
    ignored because the SDF pipeline only needs geometry. Positive and negative OBJ
    vertex indices are supported.
    """
    vertices, faces = [], []
    with Path(path).open(encoding='utf-8', errors='replace') as handle:
        for line_number, line in enumerate(handle, start=1):
            fields = line.split()
            if not fields or fields[0].startswith('#'):
                continue
            if fields[0] == 'v':
                if len(fields) < 4:
                    raise ValueError(f'Invalid OBJ vertex at line {line_number}: {path}')
                vertices.append([float(value) for value in fields[1:4]])
            elif fields[0] == 'f':
                if len(fields) < 4:
                    raise ValueError(f'Invalid OBJ face at line {line_number}: {path}')
                indices = []
                for token in fields[1:]:
                    value = token.split('/', 1)[0]
                    if not value:
                        raise ValueError(f'Missing OBJ vertex index at line {line_number}: {path}')
                    index = int(value)
                    index = index - 1 if index > 0 else len(vertices) + index
                    if index < 0 or index >= len(vertices):
                        raise ValueError(f'OBJ vertex index out of range at line {line_number}: {path}')
                    indices.append(index)
                faces.extend((indices[0], indices[i], indices[i + 1]) for i in range(1, len(indices) - 1))
    vertices = np.asarray(vertices, dtype=float)
    if not len(vertices) or not faces or not np.isfinite(vertices).all():
        raise ValueError(f'Empty OBJ geometry or nonfinite coordinates: {path}')
    triangles = vertices[np.asarray(faces, dtype=np.int64)]
    if not np.isfinite(triangles).all():
        raise ValueError(f'Nonfinite OBJ triangles: {path}')
    return triangles


def read_binvox(path):
    """Convert a BINVOX solid occupancy grid to a watertight triangle surface.

    ShapeNetCore provides ``model_normalized.solid.binvox`` beside each OBJ. The
    voxel surface is a documented fallback for ShapeNet OBJs that fail the strict
    closed-manifold checks used by this project.
    """
    from skimage.measure import marching_cubes

    with Path(path).open('rb') as handle:
        if handle.readline().strip() != b'#binvox 1':
            raise ValueError(f'Unsupported BINVOX header: {path}')
        dimensions = None
        while True:
            line = handle.readline()
            if not line:
                raise ValueError(f'Truncated BINVOX header: {path}')
            fields = line.split()
            if not fields:
                continue
            if fields[0] == b'dim' and len(fields) == 4:
                dimensions = tuple(int(value) for value in fields[1:])
            elif fields[0] == b'data':
                break
        if dimensions is None or min(dimensions) <= 0:
            raise ValueError(f'Missing or invalid BINVOX dimensions: {path}')
        encoded = np.frombuffer(handle.read(), dtype=np.uint8)
    if len(encoded) % 2:
        raise ValueError(f'Malformed BINVOX run-length data: {path}')
    values, counts = encoded[0::2], encoded[1::2].astype(np.int64)
    total = int(np.prod(dimensions))
    if int(counts.sum()) != total or not np.isin(values, (0, 1)).all():
        raise ValueError(f'Invalid BINVOX occupancy data: {path}')
    occupancy = np.repeat(values, counts).reshape(dimensions).astype(np.float32)
    if not occupancy.any() or occupancy.all():
        raise ValueError(f'BINVOX needs both occupied and empty voxels: {path}')
    occupancy = np.pad(occupancy, 1)
    vertices, faces, _, _ = marching_cubes(occupancy, level=0.5, allow_degenerate=False)
    return vertices[np.asarray(faces, dtype=np.int64)].astype(float)


def read_mesh(path):
    """Read an STL, OBJ or BINVOX source into float64 triangles."""
    path = Path(path)
    readers = {'.stl': read_stl, '.obj': read_obj, '.binvox': read_binvox}
    try:
        reader = readers[path.suffix.lower()]
    except KeyError as error:
        raise ValueError(f'Unsupported mesh format {path.suffix!r}: {path}') from error
    return reader(path)


def inspect_triangles(triangles):
    """Check exact-coordinate connectivity; do not repair or modify the mesh."""
    vertices, inverse = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    unique_edges, edge_ids, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    signs = np.where(edges[:, 0] < edges[:, 1], 1, -1)
    orientation = np.bincount(edge_ids, weights=signs, minlength=len(unique_edges))
    area2 = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    parent = np.arange(len(vertices))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for a, b in unique_edges:
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[ra] = rb
    roots = np.array([root(i) for i in range(len(vertices))])
    _, components = np.unique(roots, return_inverse=True)
    face_components = components[faces[:, 0]]
    centered = triangles - vertices.mean(axis=0)
    volumes = np.einsum('ij,ij->i', centered[:, 0], np.cross(centered[:, 1], centered[:, 2])) / 6
    report = {
        'vertices': int(len(vertices)), 'triangles': int(len(faces)),
        'boundary_edges': int((counts == 1).sum()),
        'nonmanifold_edges': int((counts > 2).sum()),
        'inconsistent_shared_edges': int(((counts == 2) & (orientation != 0)).sum()),
        'zero_area_faces': int((area2 == 0).sum()),
        'duplicate_faces': int(len(faces) - len(np.unique(np.sort(faces, axis=1), axis=0))),
        'vertex_connected_components': int(len(np.unique(components))),
        'signed_volume': float(volumes.sum()),
        'component_signed_volumes': [float(volumes[face_components == i].sum()) for i in range(components.max() + 1)],
        'bbox_extents': np.ptp(vertices, axis=0).tolist(),
        'self_intersections_checked': False,
    }
    report['passes_basic_checks'] = all(report[k] == 0 for k in [
        'boundary_edges', 'nonmanifold_edges', 'inconsistent_shared_edges',
        'zero_area_faces', 'duplicate_faces',
    ])
    return report, face_components


def normalize_triangles(triangles, half_extent=0.8):
    """Center the bounding box and scale its longest side to 2*half_extent."""
    low, high = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
    center = (low + high) / 2
    longest_side = float((high - low).max())
    if half_extent <= 0 or longest_side <= 0:
        raise ValueError('Normalization needs positive extent and a nontrivial mesh.')
    scale = 2 * half_extent / longest_side
    return (triangles - center) * scale, {'center': center.tolist(), 'scale': scale}


def sample_surface(triangles, count, seed):
    """Area-weighted surface points with face normals; orientation is not repaired."""
    rng = np.random.default_rng(seed)
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area2 = np.linalg.norm(cross, axis=1)
    if count <= 0 or area2.sum() <= 0:
        raise ValueError('Need a positive sample count and nonzero surface area.')
    ids = rng.choice(len(triangles), count, p=area2 / area2.sum())
    u = np.sqrt(rng.random((count, 1)))
    v = rng.random((count, 1))
    chosen = triangles[ids]
    points = (1 - u) * chosen[:, 0] + u * (1 - v) * chosen[:, 1] + u * v * chosen[:, 2]
    normals = cross[ids] / area2[ids, None]
    return points.astype('float32'), normals.astype('float32')


def sphere_dataset(seed=42, radius=0.6, counts=(4096, 1024, 2048), surface_count=1024):
    """Analytic smoke-test data. Independent train/validation/test RNG streams."""
    if not 0 < radius < 1 or len(counts) != 3 or min(counts) <= 0 or surface_count <= 0:
        raise ValueError('Invalid sphere radius or sample counts.')
    streams = np.random.SeedSequence(seed).spawn(4)
    output = {}
    for name, count, stream in zip(('train', 'val', 'test'), counts, streams[:3]):
        rng = np.random.default_rng(stream)
        near_count = count // 2
        directions = rng.normal(size=(near_count, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        near = radius * directions + rng.normal(scale=0.03, size=(near_count, 3))
        uniform = rng.uniform(-1, 1, size=(count - near_count, 3))
        x = np.concatenate([near, uniform]).astype('float32')
        rng.shuffle(x)
        output[f'x_{name}'] = x
        output[f'sdf_{name}'] = (np.linalg.norm(x, axis=1, keepdims=True) - radius).astype('float32')
    rng = np.random.default_rng(streams[3])
    normals = rng.normal(size=(surface_count, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    output['surface_points'] = (radius * normals).astype('float32')
    output['surface_normals'] = normals.astype('float32')
    return output
