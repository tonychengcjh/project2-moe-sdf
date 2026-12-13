"""Paired surface coverage and nearest tangent-plane expert comparison."""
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

METRICS = ["probe_max", "candidate_max", "probe_p95", "probe_mean",
           "plane_test_mae", "plane_near_mae"]


def measure(folder, select_anchors, sample_surface):
    with np.load(folder / "samples.npz", allow_pickle=False) as data:
        pool = {key: data[key] for key in ("surface_points", "surface_normals")}
        query = data["x_test"]
        target = data["sdf_test"].ravel()
        near = data["region_test"] > 0
    with np.load(folder / "normalized_mesh.npz", allow_pickle=False) as mesh:
        probes, _ = sample_surface(mesh["triangles"].astype(np.float64), 16384, 20261201)
    for k in (64, 128, 256):
        for seed in range(100, 130):
            for method in ("random", "fps"):
                anchors, normals = select_anchors(pool, k, method, seed)
                tree = cKDTree(anchors)
                distances = tree.query(probes)[0]
                ids = tree.query(query)[1]
                plane = np.sum((query - anchors[ids]) * normals[ids], axis=1)
                error = np.abs(plane - target)
                yield dict(shape=folder.name, k=k, seed=seed, method=method,
                           probe_max=distances.max(),
                           candidate_max=tree.query(pool["surface_points"])[0].max(),
                           probe_p95=np.quantile(distances, .95), probe_mean=distances.mean(),
                           plane_test_mae=error.mean(), plane_near_mae=error[near].mean())


def summarize(raw, output):
    pairs = raw.pivot(index=["shape", "k", "seed"], columns="method", values=METRICS)
    rows = []
    for (shape, k), scores in pairs.groupby(level=["shape", "k"]):
        for metric in METRICS:
            random, fps = scores[metric]["random"], scores[metric]["fps"]
            rows.append(dict(shape=shape, k=k, metric=metric, random=random.mean(),
                             fps=fps.mean(), paired_sd=(fps-random).std(),
                             reduction_pct=100*(1-fps.mean()/random.mean()),
                             fps_wins=int((fps < random).sum()), seeds=len(fps)))
    shapes = pd.DataFrame(rows)
    shapes.to_csv(output / "by_shape.csv", index=False)
    overall = shapes.groupby(["k", "metric"]).agg(
        random=("random", "mean"), fps=("fps", "mean"), shapes=("shape", "size"),
        shape_wins=("reduction_pct", lambda x: int((x > 0).sum())),
        seed_wins=("fps_wins", "sum"), pairs=("seeds", "sum")).reset_index()
    overall["reduction_pct"] = 100*(1-overall.fps/overall.random)
    overall.to_csv(output / "overall.csv", index=False)
    print(overall.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    from src.data_utils import sample_surface
    from src.models import select_anchors
    folders = sorted(p.parent for p in args.processed.glob("*/samples.npz"))
    if not folders:
        raise ValueError("No processed samples found")
    args.out.mkdir(parents=True, exist_ok=True)
    digests = {}
    raw = []
    for folder in folders:
        for name in ("samples.npz", "normalized_mesh.npz"):
            digests[f"{folder.name}/{name}"] = hashlib.sha256((folder/name).read_bytes()).hexdigest()
        raw.extend(measure(folder, select_anchors, sample_surface))
        print(f"{folder.name}: completed 180 observations", flush=True)
    for name in ("src/models.py", "src/data_utils.py"):
        digests[name] = hashlib.sha256((args.repo/name).read_bytes()).hexdigest()
    metadata = dict(python=platform.python_version(), numpy=np.__version__,
                    scipy=scipy.__version__, pandas=pd.__version__, sha256=digests)
    (args.out/"inputs.json").write_text(json.dumps(metadata, indent=2)+"\n")
    records = pd.DataFrame(raw)
    keys = ["shape", "k", "seed", "method"]
    assert len(records) == len(folders)*180 and not records.duplicated(keys).any()
    assert np.isfinite(records[METRICS]).all().all()
    records.to_csv(args.out/"observations.csv", index=False)
    summarize(records, args.out)


if __name__ == "__main__":
    main()
