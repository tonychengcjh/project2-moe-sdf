"""Paired candidate selection and pre-training tangent-plane errors over five budgets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import platform
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import scipy
from scipy.spatial import cKDTree

PHASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE))
from samplers import select_indices

BUDGETS = (32, 64, 128, 256, 512)
METHODS = ("random", "fps", "poisson", "d2")
SEEDS = range(100, 130)
PROBE_SEED = 20261201
METRICS = ("probe_max", "probe_mean", "probe_p95", "candidate_max", "plane_test_mae", "plane_near_mae")
KEY = ["shape", "k", "seed", "method"]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def measure(args):
    folder, repo = args
    sys.path.insert(0, str(repo))
    from src.data_utils import sample_surface

    previous = json.loads((PHASE/"geometry_runs"/folder.name/"input_hashes.json").read_text())
    for name, file in (("samples.npz", folder/"samples.npz"), ("normalized_mesh.npz", folder/"normalized_mesh.npz"),
                       ("samplers.py", PHASE/"samplers.py"), ("src/models.py", repo/"src/models.py"),
                       ("src/data_utils.py", repo/"src/data_utils.py")):
        if digest(file) != previous[name]:
            raise ValueError(f"Input or code differs from K=128: {folder.name}/{name}")
    with np.load(folder/"samples.npz", allow_pickle=False) as data:
        points, normals = data["surface_points"], data["surface_normals"]
        query, sdf = data["x_test"], data["sdf_test"].ravel()
        near = data["region_test"] > 0
    with np.load(folder/"normalized_mesh.npz", allow_pickle=False) as mesh:
        probe, _ = sample_surface(mesh["triangles"].astype(np.float64), 16384, PROBE_SEED)

    # FPS and D² generate sequential prefixes. Uniform choice and Poisson disk
    # are rerun independently for each K using the same implementation and seed.
    records = []
    for seed in SEEDS:
        for method in METHODS:
            full = None
            if method in ("fps", "d2"):
                full = select_indices(points, max(BUDGETS), method, seed)
            for k in BUDGETS:
                ids = select_indices(points, k, method, seed) if full is None else full[:k]
                if len(np.unique(ids)) != k:
                    raise ValueError(f"Repeated index: {folder.name} {method} {seed} {k}")
                selected = points[ids]
                tree = cKDTree(selected)
                distances = tree.query(probe)[0]
                nearest = tree.query(query)[1]
                pred = np.sum((query-selected[nearest]) * normals[ids[nearest]], axis=1)
                err = np.abs(pred-sdf)
                records.append({
                    "shape":folder.name, "k":k, "seed":seed, "method":method,
                    "probe_max":distances.max(), "probe_mean":distances.mean(),
                    "probe_p95":np.quantile(distances, .95), "candidate_max":tree.query(points)[0].max(),
                    "plane_test_mae":err.mean(), "plane_near_mae":err[near].mean(),
                    "candidate_indices_sha256":hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
                })
    return folder.name, records


def regression(raw, source, metrics, check_ids=False):
    earlier = pd.read_csv(source)
    common = raw.merge(earlier, on=KEY, suffixes=("", "_earlier"), validate="one_to_one")
    if len(common) != len(earlier):
        raise ValueError(f"Missing former observations from {source.name}")
    if check_ids and not (common.candidate_indices_sha256 == common.candidate_indices_sha256_earlier).all():
        raise ValueError("K=128 anchor identities differ from prior run")
    # The legacy CSV stores tangent-plane averages as shortest decimal strings
    # of float32. Compare these in the original dtype; all distances are float64.
    errors = {}
    for m in metrics:
        dtype = np.float32 if m.startswith("plane_") else np.float64
        current = common[m].to_numpy(dtype=dtype)
        legacy = common[m+"_earlier"].to_numpy(dtype=dtype)
        errors[m]=float(np.max(np.abs(current-legacy)))
    if max(errors.values()) > 1e-12:
        raise ValueError(f"Regression failed at {source.name}: {errors}")
    return {"rows":len(common), "scalar_comparisons":len(common)*len(metrics), "max_abs_difference":max(errors.values())}


def summarize(raw, out):
    raw.to_csv(out/"observations.csv", index=False)
    shape = raw.groupby(["shape", "k", "method"], as_index=False)[list(METRICS)].mean()
    shape.to_csv(out/"shape_means.csv", index=False)
    totals = shape.groupby(["k", "method"], as_index=False)[list(METRICS)].mean()
    totals.to_csv(out/"summary.csv", index=False)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--processed", required=True, type=Path)
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--out", type=Path, default=Path(__file__).parent)
    p.add_argument("--workers", type=int, default=3)
    args=p.parse_args()
    audit=json.loads((PHASE/"input_audit.json").read_text())
    folders=[args.processed.resolve()/row["data_version"] for row in audit]
    if len(folders)!=13 or not all(row["available"] and row["team_mesh_digest_verified"] for row in audit):
        raise ValueError("The full 13-shape manifest is required")
    records=[]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for name, group in executor.map(measure, [(f,args.repo.resolve()) for f in folders]):
            records.extend(group)
            print(name, len(group), "records", flush=True)
    raw=pd.DataFrame(records)
    if len(raw)!=7800 or raw.duplicated(KEY).any() or not np.isfinite(raw[list(METRICS)]).all().all():
        raise ValueError("Invalid sweep")
    old = regression(raw,PHASE/"geometry_observations.csv",METRICS,check_ids=True)
    budget = regression(raw,PHASE/"half_budget_observations.csv",("probe_max","probe_mean","probe_p95"))
    args.out.mkdir(parents=True,exist_ok=True)
    summarize(raw,args.out)
    result={"rows":len(raw), "shapes":13, "budgets":BUDGETS, "methods":METHODS, "seeds":list(SEEDS),
            "probe_seed":PROBE_SEED, "probes":16384, "k128_regression":old, "half_budget_regression":budget,
            "python":platform.python_version(), "numpy":np.__version__, "scipy":scipy.__version__,
            "pandas":pd.__version__, "script_sha256":digest(Path(__file__))}
    (args.out/"checks.json").write_text(json.dumps(result,indent=2)+"\n")
    print("K=128 regression:", old, "Prior budget regression:",budget,flush=True)


if __name__=="__main__":
    main()
