"""Fixed-count anchor selectors on the same finite 3D surface candidate set."""
import numpy as np
from scipy.spatial import cKDTree


def _poisson_order(points, k, rng):
    """Greedy dart throwing with a fixed random priority and a tuned exclusion radius."""
    order = rng.permutation(len(points))
    tree = cKDTree(points)

    def take(radius):
        blocked = np.zeros(len(points), dtype=bool)
        accepted = []
        for index in order:
            if not blocked[index]:
                accepted.append(index)
                if len(accepted) == k:
                    break
                blocked[tree.query_ball_point(points[index], radius)] = True
        return np.asarray(accepted, dtype=np.int64)

    # Radius zero is feasible even if candidate coordinates repeat (distinct indices).
    best = order[:k]
    low = 0.0
    high = np.linalg.norm(np.ptp(points, axis=0))
    for _ in range(12):
        radius = (low + high) / 2
        selected = take(radius)
        if len(selected) == k:
            low = radius
            best = selected
        else:
            high = radius
    return best


def _d2(points, k, rng):
    """Vanilla k-means++ seeds without Lloyd refinement or multiple trial centers."""
    ids = np.empty(k, dtype=np.int64)
    ids[0] = rng.integers(len(points))
    closest_sq = np.full(len(points), np.inf)
    used = np.zeros(len(points), dtype=bool)
    for position in range(1, k):
        previous = ids[position-1]
        used[previous] = True
        delta = points - points[previous]
        np.minimum(closest_sq, np.einsum("ij,ij->i", delta, delta), out=closest_sq)
        closest_sq[used] = 0
        cdf = np.cumsum(closest_sq)
        if cdf[-1] == 0:
            ids[position] = rng.choice(np.flatnonzero(~used))
        else:
            # Clip below the endpoint to account for floating-point rounding.
            draw = min(rng.random()*cdf[-1], np.nextafter(cdf[-1], 0.0))
            ids[position] = np.searchsorted(cdf, draw, side="right")
    return ids


def select_indices(points, k, method, seed):
    """Return exactly k distinct indices; import src.models from the team code root."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected a finite array of shape (N, 3)")
    if not 1 <= k <= len(points):
        raise ValueError("Require 1 <= k <= number of candidate points")
    rng = np.random.default_rng(seed)
    if method == "random":
        return rng.choice(len(points), k, replace=False)
    if method == "fps":
        from src.models import farthest_point_sampling
        return farthest_point_sampling(points, k, seed)
    if method == "d2":
        return _d2(points, k, rng)
    if method == "poisson":
        return _poisson_order(points, k, rng)
    raise ValueError(f"Unknown selector {method!r}")
