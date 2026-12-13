"""Independently replay seed 100 on all new shape × sampler × K configurations."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from run_geometry import BASE, AUDIT, BUDGETS, EXTRA, METRICS, PROBE_SEED, digest, require, write_json


def distances(points, anchors, align_ties=False):
    blocks = []
    idxs = []
    ties = 0
    tree = cKDTree(anchors) if align_ties else None
    for start in range(0, len(points), 384):
        pts = points[start:start + 384]
        squared = cdist(pts, anchors, metric="sqeuclidean")
        idx = np.argmin(squared, axis=1)
        minimum = squared[np.arange(len(pts)), idx]
        if align_ties:
            equal = np.sum(squared == minimum[:, None], axis=1) > 1
            if equal.any():
                idx[equal] = tree.query(pts[equal])[1]
                require(np.all(squared[equal, idx[equal]] == minimum[equal]), "Invalid tie handling")
                ties += int(equal.sum())
        blocks.append(np.sqrt(minimum))
        idxs.append(idx)
    return np.concatenate(blocks), np.concatenate(idxs), ties


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=BASE)
    args = parser.parse_args()
    sys.path[:0] = [str(AUDIT), str(args.repo.resolve())]
    from extra_samplers import select_indices
    from src.data_utils import sample_surface
    out = args.out
    rows = pd.read_csv(out / "observations.csv")
    rows = rows[(rows.seed == 100) & rows.method.isin(EXTRA)]
    require(len(rows) == 195 and rows.groupby(["shape", "method", "k"]).size().eq(1).all(), "Expected 195 distinct records")
    max_delta = dict.fromkeys(METRICS, 0.)
    total_ties = 0
    for shape, group in rows.groupby("shape"):
        folder = args.processed / shape
        with np.load(folder/"samples.npz", allow_pickle=False) as d:
            points, normals = d["surface_points"], d["surface_normals"]
            query, target, near = d["x_test"], d["sdf_test"].ravel(), d["region_test"]>0
        with np.load(folder/"normalized_mesh.npz", allow_pickle=False) as d:
            probe,_ = sample_surface(d["triangles"].astype(np.float64),16384,PROBE_SEED)
        for r in group.itertuples(index=False):
            idx = select_indices(points,normals,r.k,r.method,100)
            require(sha256(idx.astype("<i8").tobytes()).hexdigest()==r.candidate_indices_sha256,
                    f"Anchor indices changed: {shape}, {r.method}, {r.k}")
            anchors = points[idx]
            gap,_,_ = distances(probe,anchors)
            cand_dist,_,_ = distances(points,anchors)
            _,nearest,ties = distances(query,anchors,align_ties=True)
            total_ties += ties
            residual = np.abs(np.sum((query-anchors[nearest])*normals[idx[nearest]],axis=1)-target)
            recomputed = [gap.max(),gap.mean(),np.quantile(gap,.95),cand_dist.max(),residual.mean(),residual[near].mean()]
            for name, value in zip(METRICS, recomputed):
                published = getattr(r, name)
                if name.startswith("plane_"):
                    published = np.float32(published)
                max_delta[name] = max(max_delta[name], abs(float(value)-float(published)))
    require(max(max_delta.values()) <= 1e-12, f"Independent seed replay failed: {max_delta}")
    write_json(dict(replayed_seed=100,cell_count=len(rows),shapes=13,budgets=BUDGETS,methods=EXTRA,
                    independent_metric="Brute-force pairwise squared Euclidean distances on all probes, candidates and test queries",
                    tied_test_queries_using_original_convention=total_ties,max_abs_differences=max_delta,
                    input_observations_sha256=digest(out/"observations.csv")),out/"independent_replay.json")
    print("195 independent seed-100 replays verified.",max_delta,flush=True)


if __name__=="__main__":
    main()
