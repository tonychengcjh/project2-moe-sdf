"""Extend the original four-method geometry sweep using the same probes and test split."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import file_digest, sha256
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

BASE = Path(__file__).resolve().parent
AUDIT = BASE.parent
PHASE = AUDIT.parent
BUDGETS = (32, 64, 128, 256, 512)
SEEDS = range(100, 130)
EXTRA = ("kmedoids", "curvature", "dpp")
OLD = ("random", "d2", "poisson", "fps")
KEY = ["shape", "k", "seed", "method"]
METRICS = ["probe_max", "probe_mean", "probe_p95", "candidate_max", "plane_test_mae", "plane_near_mae"]
ANCHOR_HASH = "candidate_indices_sha256"
PROBE_SEED = 20261201


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(data, path):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(frame, path):
    temporary = path.with_suffix(".csv.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def sampler_state(points, normals, method):
    import extra_samplers as sampler
    draws = {k: sampler.prepare(points, normals, k, method) for k in BUDGETS}
    return lambda k, seed: draws[k](seed)


def evaluate(tree, ids, points, normals, queries, sdf, near, probes):
    gap = tree.query(probes)[0]
    hit = ids[tree.query(queries)[1]]
    error = np.abs(np.sum((queries - points[hit]) * normals[hit], axis=1) - sdf)
    return dict(probe_max=float(gap.max()), probe_mean=float(gap.mean()), probe_p95=float(np.quantile(gap, .95)),
                candidate_max=float(tree.query(points)[0].max()), plane_test_mae=float(error.mean()),
                plane_near_mae=float(error[near].mean()))


def run_group(job):
    folder, repo, out, method = job
    sys.path[:0] = [str(AUDIT), str(PHASE), str(repo)]
    import extra_samplers
    from src.data_utils import sample_surface
    model = json.loads((PHASE / "geometry_runs" / folder.name / "input_hashes.json").read_text())
    for key, file in (("samples.npz", folder / "samples.npz"), ("normalized_mesh.npz", folder / "normalized_mesh.npz"),
                      ("src/data_utils.py", repo / "src/data_utils.py")):
        require(digest(file) == model[key], f"Input changed: {file}")
    group = out / "by_shape" / folder.name
    group.mkdir(exist_ok=True, parents=True)
    table, receipt = group / (method + ".csv"), group / (method + ".json")
    signature = {"shape": folder.name, "method": method, "budgets": list(BUDGETS), "seeds": list(SEEDS),
                 "probe_seed": PROBE_SEED, "samples_sha256": model["samples.npz"],
                 "mesh_sha256": model["normalized_mesh.npz"], "mesh_sampler_sha256": model["src/data_utils.py"],
                 "sampler_sha256": digest(Path(extra_samplers.__file__)), "measurement_sha256": digest(Path(__file__))}
    if receipt.exists():
        old = json.loads(receipt.read_text())
        require(old["inputs"] == signature and old["observations_sha256"] == digest(table), f"Changed completed group: {receipt}")
        return str(table), "verified"
    with np.load(folder / "samples.npz", allow_pickle=False) as sample:
        points, normals = sample["surface_points"], sample["surface_normals"]
        queries, sdf, near = sample["x_test"], sample["sdf_test"].ravel(), sample["region_test"] > 0
    with np.load(folder / "normalized_mesh.npz", allow_pickle=False) as mesh:
        probes, _ = sample_surface(mesh["triangles"].astype(np.float64), 16384, PROBE_SEED)
    require(points.shape == normals.shape == (4096, 3) and len(queries) == len(sdf) == 8192,
            "Inconsistent candidate or query counts")
    pick = sampler_state(points, normals, method)
    rows = []
    for seed in SEEDS:
        for k in BUDGETS:
            ids = np.asarray(pick(k, seed))
            require(np.issubdtype(ids.dtype, np.integer) and ids.shape == (k,) and len(np.unique(ids)) == k
                    and int(ids.min()) >= 0 and int(ids.max()) < len(points), f"Invalid {method} indices")
            if seed == SEEDS.start and k in (32, 512):
                direct = extra_samplers.select_indices(points, normals, k, method, seed)
                require(np.array_equal(ids, direct), "Prepared and direct selection differ")
            result = evaluate(cKDTree(points[ids]), ids, points, normals, queries, sdf, near, probes)
            rows.append(dict(shape=folder.name, k=k, seed=seed, method=method, **result,
                             candidate_indices_sha256=sha256(ids.astype("<i8").tobytes()).hexdigest()))
    frame = pd.DataFrame(rows)
    require(len(frame) == 150 and np.isfinite(frame[METRICS]).all().all(), "Missing/nonfinite geometric metric")
    write_csv(frame, table)
    write_json(dict(rows=len(frame), inputs=signature, observations_sha256=digest(table)), receipt)
    return str(table), "measured"


def combine(old_csv, groups, shapes, out):
    old = pd.read_csv(old_csv)
    new = pd.concat([pd.read_csv(path) for path in sorted(groups)], ignore_index=True)
    require(len(old)==7800 and len(new)==5850 and set(old.method)==set(OLD) and set(new.method)==set(EXTRA),
            "Incomplete historic or additional geometry sweep")
    frame = pd.concat([old, new], ignore_index=True)
    expected = set(itertools.product(shapes, BUDGETS, SEEDS, OLD + EXTRA))
    require(len(frame) == 13650 and set(frame[KEY].itertuples(index=False, name=None)) == expected,
            "Seven-method coverage matrix contains missing or duplicate observations")
    require(np.isfinite(frame[METRICS]).all().all() and frame[ANCHOR_HASH].str.fullmatch(r"[0-9a-f]{64}").all(),
            "Invalid geometric measurements or anchor hashes")
    frame = frame.sort_values(KEY)
    plane_metrics = ["plane_test_mae", "plane_near_mae"]
    # Earlier runs computed and stored the plane errors with NumPy float32.
    frame[plane_metrics] = frame[plane_metrics].astype("float32")
    means = frame.groupby(["shape","k","method"], as_index=False)[METRICS].mean()
    totals = means.groupby(["k","method"], as_index=False)[METRICS].mean()
    former = pd.read_csv(PHASE/"budget_sweep/summary.csv").set_index(["k","method"])
    former[plane_metrics] = former[plane_metrics].astype("float32")
    new_totals = totals.set_index(["k","method"]).loc[former.index, METRICS]
    delta = np.abs(new_totals.to_numpy() - former[METRICS].to_numpy()).max()
    require(delta <= 1e-12, f"The original geometric averages changed: {delta}")
    relative = []
    for k in BUDGETS:
        subset = means[means.k == k]
        for metric in METRICS:
            wide = subset.pivot(index="shape", columns="method", values=metric)
            for ref in (*OLD, *EXTRA):
                if ref != "fps":
                    change = wide.fps / wide[ref] - 1
                    relative.append(dict(k=k, metric=metric, reference=ref, shapes=len(wide),
                                         fps_smaller_shapes=int((change < 0).sum()),
                                         mean_shape_pct_change=100*float(change.mean()),
                                         ratio_of_shape_means_pct_change=100*(wide.fps.mean()/wide[ref].mean()-1)))
    write_csv(frame, out/"observations.csv")
    write_csv(means, out/"shape_means.csv")
    write_csv(totals, out/"summary.csv")
    write_csv(pd.DataFrame(relative), out/"paired_changes.csv")
    write_json(dict(total_rows=len(frame), original_rows=len(old),new_rows=len(new), shapes=len(shapes),
                    budgets=list(BUDGETS), methods=list(OLD+EXTRA), seeds=list(SEEDS),probe_count=16384,
                    probe_seed=PROBE_SEED, original_sha256=digest(old_csv), max_original_mean_delta=float(delta),
                    merged_observations_sha256=digest(out/"observations.csv")),out/"checks.json")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,required=True)
    parser.add_argument("--processed",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--out",type=Path,default=BASE)
    args=parser.parse_args()
    import fcntl
    out=args.out.resolve()
    out.mkdir(exist_ok=True,parents=True)
    with (out/".geometry.lock").open("a") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous=json.loads((PHASE/"input_audit.json").read_text())
        shapes=[s["data_version"] for s in previous]
        require(len(set(shapes))==13,"Expected 13 input shapes")
        jobs=[(args.processed.resolve()/s,args.repo.resolve(),out,m) for s in shapes for m in EXTRA]
        groups=[]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            submitted=[pool.submit(run_group,job) for job in jobs]
            for done in as_completed(submitted):
                path,state=done.result()
                groups.append(path)
                print(f"{len(groups)}/39 {Path(path).parent.name}/{Path(path).name} {state}",flush=True)
        combine(PHASE/"budget_sweep/observations.csv",groups,shapes,out)
        print("Verified 13,650 geometric observations.",flush=True)


if __name__ == "__main__":
    main()
