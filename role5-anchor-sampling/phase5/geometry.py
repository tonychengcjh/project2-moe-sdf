"""Evaluate and aggregate fixed-budget anchor sampling, one output file per shape."""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from samplers import select_indices

K = 128
SEEDS = tuple(range(100, 130))
METHODS = ("random", "fps", "poisson", "d2")
METRICS = ("probe_max", "candidate_max", "probe_p95", "probe_mean",
           "plane_test_mae", "plane_near_mae")
KEYS = ["shape", "k", "seed", "method"]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def evaluate(folder, sample_surface):
    with np.load(folder / "samples.npz", allow_pickle=False) as data:
        points, normals = data["surface_points"], data["surface_normals"]
        queries, targets = data["x_test"], data["sdf_test"].ravel()
        near = data["region_test"] > 0
    assert len(points)==4096 and points.shape==normals.shape and near.any()
    with np.load(folder / "normalized_mesh.npz", allow_pickle=False) as mesh:
        probes, _ = sample_surface(mesh["triangles"].astype(np.float64), 16384, 20261201)
    for seed in SEEDS:
        for method in METHODS:
            ids = select_indices(points, K, method, seed)
            assert len(np.unique(ids)) == len(ids) == K and min(ids)>=0 and max(ids)<len(points)
            anchors, n = points[ids], normals[ids]
            tree = cKDTree(anchors)
            d = tree.query(probes)[0]
            candidate_max = tree.query(points)[0].max()
            nearest = tree.query(queries)[1]
            error = np.abs(np.sum((queries - anchors[nearest])*n[nearest], axis=1) - targets)
            if seed == SEEDS[0]:
                for cloud, value in ((probes,d.max()),(points,candidate_max)):
                    assert np.isclose(value,cdist(cloud,anchors).min(axis=1).max(),rtol=0,atol=1e-12)
            yield dict(shape=folder.name,k=K,seed=seed,method=method,
                       probe_max=d.max(),candidate_max=candidate_max,
                       probe_p95=np.quantile(d,.95),probe_mean=d.mean(),
                       plane_test_mae=error.mean(),plane_near_mae=error[near].mean(),
                       min_anchor_distance=tree.query(anchors,k=2)[0][:,1].min(),
                       candidate_indices_sha256=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest())


def validate_rows(df, count):
    assert len(df)==count*len(METHODS)*len(SEEDS) and not df.duplicated(KEYS).any()
    assert set(df["k"])=={K} and set(df.method)==set(METHODS) and set(df.seed)==set(SEEDS)
    assert np.isfinite(df[list(METRICS)]).all().all()


def cohort(shape):
    if shape.startswith("thingi10k_"):
        return "Thingi10K"
    if shape.lower().startswith("shapenet"):
        return "ShapeNet"
    raise ValueError(f"Unrecognized dataset folder {shape}")


def summarize(result, previous):
    files=sorted((result/"geometry_runs").glob("*/observations.csv"))
    if not files:
        raise ValueError("No per-shape geometry records found")
    raw=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    validate_rows(raw,len(files))
    raw["cohort"]=raw["shape"].map(cohort)
    raw.to_csv(result/"geometry_observations.csv",index=False)
    cols=["cohort","shape","method"]
    means=raw.groupby(cols,as_index=False)[list(METRICS)].mean()
    means.to_csv(result/"geometry_shape_means.csv",index=False)
    comparisons=[]
    for (dataset,name),group in raw.groupby(["cohort","shape"],sort=True):
        for metric in METRICS:
            pivot=group.pivot(index="seed",columns="method",values=metric)
            for method in METHODS:
                if method=="fps":
                    continue
                diff=pivot[method]-pivot.fps
                ref=pivot[method].mean()
                fps=pivot.fps.mean()
                comparisons.append(dict(cohort=dataset,shape=name,metric=metric,
                       comparator=method,baseline_mean=ref,fps_mean=fps,
                       reduction_pct=100*(1-fps/ref),seed_wins=int((diff>1.e-12).sum()),
                       seed_ties=int((diff.abs()<=1.e-12).sum()),pairs=len(diff)))
    paired=pd.DataFrame(comparisons)
    paired.to_csv(result/"geometry_shape_pairs.csv",index=False)
    summary=[]
    for label,group in [("all",paired),*list(paired.groupby("cohort"))]:
        for (metric,method),sub in group.groupby(["metric","comparator"]):
            delta=sub.baseline_mean-sub.fps_mean
            r,f=sub.baseline_mean.mean(),sub.fps_mean.mean()
            summary.append(dict(cohort=label,metric=metric,comparator=method,
                      baseline_mean=r,fps_mean=f,reduction_pct=100*(1-f/r),
                      shapes=len(sub),shape_wins=int((delta>1.e-12).sum()),
                      shape_ties=int((delta.abs()<=1.e-12).sum()),seed_wins=int(sub.seed_wins.sum()),
                      seed_ties=int(sub.seed_ties.sum()),pairs=int(sub.pairs.sum())))
    summary=pd.DataFrame(summary)
    summary.to_csv(result/"geometry_summary.csv",index=False)
    old=pd.read_csv(previous)
    # Require every Thingi10K seed/method key, never silently accept missing overlap.
    original=raw[(raw.cohort=="Thingi10K") & raw.method.isin(["fps","random"])]
    old=old[(old.k==K)&old["shape"].isin(original["shape"])]
    left=original.set_index(KEYS)[list(METRICS)].sort_index()
    right=old.set_index(KEYS)[list(METRICS)].sort_index()
    assert left.index.equals(right.index)
    maxerr=(left-right).abs().to_numpy().max() if len(left) else 0.
    assert maxerr<1.e-12
    checks=dict(shape_count=raw["shape"].nunique(),row_count=len(raw),
          phase4_rows=len(left),phase4_scalar_checks=len(left)*len(METRICS),
          max_phase4_abs_error=float(maxerr), independent_brute_force_radii=len(files)*len(METHODS)*2,
          method_names=list(METHODS),python=platform.python_version(),numpy=np.__version__,
          scipy=scipy.__version__,pandas=pd.__version__)
    (result/"geometry_checks.json").write_text(json.dumps(checks,indent=2)+"\n")
    print(json.dumps(checks),flush=True)
    print(summary.query("cohort=='all' and metric=='probe_max'").to_string(index=False),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--repo",type=Path,required=True)
    parser.add_argument("--processed",type=Path,action="append",default=[])
    parser.add_argument("--folder",type=Path,action="append",default=[])
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--phase4",type=Path,required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(args.repo.resolve()))
    from src.data_utils import sample_surface
    folders=list(args.folder)
    for root in args.processed:
        candidates=sorted(p.parent for p in root.glob("*/samples.npz"))
        if not candidates:
            raise ValueError(f"No prepared meshes at {root}")
        folders.extend(candidates)
    for folder in folders:
        out=args.out/"geometry_runs"/folder.name
        out.mkdir(parents=True,exist_ok=True)
        fingerprints={n:sha(folder/n) for n in ("samples.npz","normalized_mesh.npz")}
        fingerprints.update({n:sha(args.repo/n) for n in ("src/models.py","src/data_utils.py")})
        for name in ("samplers.py","geometry.py"):
            fingerprints[name]=sha(Path(__file__).with_name(name))
        marker=out/"input_hashes.json"
        if marker.exists() and (out/"observations.csv").exists() and json.loads(marker.read_text())==fingerprints:
            validate_rows(pd.read_csv(out/"observations.csv"),1)
            print(f"{folder.name}: verified existing results",flush=True)
            continue
        records=pd.DataFrame(evaluate(folder,sample_surface))
        validate_rows(records,1)
        temp=out/"observations.tmp"
        records.to_csv(temp,index=False)
        temp.replace(out/"observations.csv")
        marker.write_text(json.dumps(fingerprints,indent=2)+"\n")
        print(f"{folder.name}: {len(records)} runs; seed-100 radii verified by exhaustive distances",flush=True)
    summarize(args.out,args.phase4)


if __name__=="__main__":
    main()
