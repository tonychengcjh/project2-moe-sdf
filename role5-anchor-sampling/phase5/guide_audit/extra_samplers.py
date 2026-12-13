"""Three fixed, seed-reproducible surface selectors for the role 5 guide extension."""
from functools import partial
from operator import index

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


METHODS = ("kmedoids", "curvature", "dpp")
MEDOID_UPDATES = 6
NEIGHBORS = 16
UNIFORM_MASS = 0.2


def _cluster_medoid(points, members, previous):
    if len(members) <= 2:
        return previous   # For a pair either point has the same distance sum.
    local = points[members]
    costs = np.empty(len(members))
    for start in range(0, len(members), 128):
        stop = min(len(members), start+128)
        costs[start:stop] = cdist(local[start:stop], local, metric="euclidean").sum(axis=1)
    best = int(np.argmin(costs))
    old = int(np.flatnonzero(members == previous)[0])
    return members[best] if costs[best] < costs[old] else previous


def _medoids(points, k, seed):
    rng = np.random.default_rng(seed)
    centers = rng.choice(len(points), k, replace=False)
    for _ in range(MEDOID_UPDATES):
        _, labels = cKDTree(points[centers]).query(points, k=1)
        # Coincident medoids can tie. Each owns its own row at zero cost.
        labels[centers] = np.arange(k)
        order = np.argsort(labels, kind="stable")
        groups = np.split(order, np.cumsum(np.bincount(labels, minlength=k))[:-1])
        updated = np.array([_cluster_medoid(points, group, old)
                            for group, old in zip(groups, centers)], dtype=np.int64)
        if np.array_equal(centers, updated):
            break
        centers = updated
    return centers


def _curvature_probabilities(points, normals):
    size = len(points)
    lengths = np.linalg.norm(normals, axis=1)
    if (lengths == 0).any():
        raise ValueError("Curvature sampling requires nonzero surface normals")
    if size == 1:
        return np.ones(1)
    unit = normals / lengths[:, None]
    count = min(NEIGHBORS, size-1)
    dist, ids = cKDTree(points).query(points, k=count+1)
    # With coincident positions, this row may not be the first neighbor, or may be absent.
    keep = np.argsort(ids == np.arange(size)[:, None], axis=1, kind="stable")[:, :count]
    ids = np.take_along_axis(ids, keep, axis=1)
    dist = np.take_along_axis(dist, keep, axis=1)
    cosine = np.einsum("ij,ikj->ik", unit, unit[ids])
    sine_sq = np.maximum(0., 1.-np.clip(cosine,-1.,1.)**2)
    sine_sq[sine_sq < 1e-12] = 0.
    distance_sq = np.einsum("ij,ij->i",dist,dist)
    score = np.sqrt(np.divide(sine_sq.sum(axis=1),distance_sq,
                              out=np.zeros(size),where=distance_sq>0))
    if score.sum() == 0:
        return np.full(size, 1./size)
    return UNIFORM_MASS/size + (1.-UNIFORM_MASS)*score/score.sum()


def _weighted(probabilities, k, seed):
    return np.random.default_rng(seed).choice(len(probabilities),k,replace=False,p=probabilities)


def _blocks(points, k):
    """Split the widest coordinate until each leaf has an anchor quota of one or two."""
    pending = [(np.arange(len(points)), k)]
    result = []
    while pending:
        rows, quota = pending.pop()
        local = points[rows]
        axis = int(np.argmax(np.ptp(local, axis=0)))
        if quota > 2:
            ordered = rows[np.argsort(local[:,axis],kind="stable")]
            left = quota//2
            split = len(rows)*left//quota
            pending.extend([(ordered[split:],quota-left), (ordered[:split],left)])
            continue
        if quota == 1:
            result.append((rows,None,None))
            continue
        # span{1,t}: an orthonormal two-column basis generates a rank-two projection.
        t = local[:,axis]-local[0,axis]
        spread = np.ptp(t)
        if spread == 0:  # All positions coincide. Use the deterministic row order.
            t = np.arange(len(rows),dtype=float)/max(1,len(rows)-1)
        else:
            t = t/spread
        t = t-t.mean()
        t /= np.linalg.norm(t)
        leverage = 1./len(rows)+t*t
        result.append((rows,t,leverage/leverage.sum()))
    return result


def _projection_draw(blocks, seed):
    rng = np.random.default_rng(seed)
    selected = []
    for rows,t,first_prob in blocks:
        if t is None:
            selected.append(rows[rng.integers(len(rows))])
            continue
        first = rng.choice(len(rows),p=first_prob)
        squared_difference = (t-t[first])**2
        second = rng.choice(len(rows),p=squared_difference/squared_difference.sum())
        selected.extend((rows[first],rows[second]))
    return np.array(selected,dtype=np.int64)


def prepare(points,normals,k,method):
    """Prepare one shape and budget. Call the returned function once per independent seed."""
    pts = np.asarray(points,dtype=np.float64)
    ns = np.asarray(normals,dtype=np.float64)
    if pts.ndim!=2 or pts.shape[1]!=3 or ns.shape!=pts.shape or not np.isfinite(pts).all() or not np.isfinite(ns).all():
        raise ValueError("Expected finite positions and corresponding normals shaped (N,3)")
    if isinstance(k,(bool,np.bool_)):
        raise ValueError("k must be an integer between 1 and the candidate count")
    count = index(k)
    if not 1 <= count <= len(pts):
        raise ValueError("k must be between 1 and the candidate count")
    if method=="kmedoids":
        return partial(_medoids,pts,count)
    if method=="curvature":
        return partial(_weighted,_curvature_probabilities(pts,ns),count)
    if method=="dpp":
        return partial(_projection_draw,_blocks(pts,count))
    raise ValueError(f"Unknown extension sampler: {method!r}")


def select_indices(points,normals,k,method,seed):
    """Return exactly k distinct input row indices, with the corresponding normals at those rows."""
    return prepare(points,normals,k,method)(seed)
