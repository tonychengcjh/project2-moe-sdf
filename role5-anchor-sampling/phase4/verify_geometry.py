"""Cross-check stored radii by exhaustive distances and verify a strict finite example."""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


def radius(queries, anchors):
    return cdist(queries, anchors).min(axis=1).max()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    from src.data_utils import sample_surface
    from src.models import select_anchors
    rows = pd.read_csv(args.out/"observations.csv")
    cols = ["shape", "k", "seed", "method"]
    assert not rows.duplicated(cols).any()
    index = rows.set_index(cols)
    errors=[]
    for name in rows["shape"].unique():
        folder=args.processed/name
        with np.load(folder/"samples.npz") as archive:
            data={k:archive[k] for k in ("surface_points", "surface_normals")}
        with np.load(folder/"normalized_mesh.npz") as archive:
            q,_=sample_surface(archive["triangles"].astype(np.float64), 16384, 20261201)
        for method in ("random","fps"):
            a,_=select_anchors(data, 128, method, 100)
            saved=index.loc[(name,128,100,method)]
            errors.extend([abs(saved.probe_max-radius(q,a)),
                           abs(saved.candidate_max-radius(data["surface_points"],a))])
    assert max(errors)<1e-12
    # Resampling entire seed blocks preserves the common seeds used across shapes and methods.
    primary=rows[rows.k==128].pivot_table(index="seed",columns="method",values="probe_max")
    rng=np.random.default_rng(20261213)
    samples=rng.integers(0,len(primary),(10000,len(primary)))
    r=primary["random"].to_numpy()[samples].mean(axis=1)
    f=primary["fps"].to_numpy()[samples].mean(axis=1)
    lo,hi=np.quantile(100*(1-f/r),[.025,.975])
    points=np.array([[0.],[1.],[10.],[11.]])
    random_radii=[radius(points,points[list(ids)]) for ids in itertools.combinations(range(4),2)]
    fps_radii=[]
    for first in range(4):
        second=int(np.argmax(abs(points[:,0]-points[first,0])))
        fps_radii.append(radius(points,points[[first,second]]))
    assert max(fps_radii)==1 and np.mean(random_radii)==4
    summary=dict(exhaustive_endpoint_checks=len(errors), max_absolute_disagreement=max(errors),
                 conditional_seed_bootstrap_reduction_pct_95=[lo,hi], bootstrap_seed=20261213,
                 draws=10000, random_two_anchor_radii=random_radii, fps_two_anchor_radii=fps_radii)
    (args.out/"geometry_checks.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary))


if __name__=="__main__":
    main()
