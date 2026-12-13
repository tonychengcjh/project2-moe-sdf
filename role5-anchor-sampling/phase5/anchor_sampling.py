"""Select paired expert positions and normals on the fixed candidate surface."""
from operator import index

import numpy as np

from samplers import select_indices
from guide_audit import extra_samplers


def sample(surface_pts, normals, K, *, method="fps", seed=42):
    """Return two (K, 3) arrays, preserving the selected input rows, order and dtypes.

    method is one of "fps", "random", "poisson" (Poisson-disk sampling), or "d2"
    (k-means++ seeding), or "kmedoids", "curvature", or "dpp" (spatial block projection).
    The default uses the team's seeded farthest-point traversal.
    Surface normals must use the same row ordering as surface_pts.
    """
    points = np.asarray(surface_pts)
    directions = np.asarray(normals)
    if points.ndim != 2 or points.shape[1] != 3 or directions.shape != points.shape:
        raise ValueError("surface_pts and normals must have the same (L, 3) shape")
    for values in (points, directions):
        if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
            raise ValueError("surface_pts and normals must contain finite real coordinates")
    if isinstance(K, (bool, np.bool_)):
        raise ValueError("K must be an integer from 1 to the candidate count")
    try:
        count = index(K)
    except TypeError as exc:
        raise ValueError("K must be an integer from 1 to the candidate count") from exc
    if method in extra_samplers.METHODS:
        rows = extra_samplers.select_indices(points, directions, count, method, seed)
    else:
        rows = select_indices(points, count, method, seed)
    return points[rows], directions[rows]
