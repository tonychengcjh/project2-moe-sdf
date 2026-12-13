"""Compare archived FPS covering radii with area-uniform IID sampling on the mesh."""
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

BUDGETS = (32, 64, 128, 256, 512)
SEEDS = tuple(range(100, 130))
PROBE_SEED = 20261201
PROBE_COUNT = 16384


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def point_sha(points):
    return hashlib.sha256(np.ascontiguousarray(points, dtype="<f4").tobytes()).hexdigest()


def brute_radius(probes, points):
    blocks = np.array_split(probes, 16)
    return max(float(cdist(block, points).min(axis=1).max()) for block in blocks)


def summarize(raw):
    grouped = raw.groupby(["shape","k"], as_index=False)
    shape = grouped.agg(seeds=("seed","size"), fps_probe_max=("fps_probe_max","mean"),
                        mesh_iid_probe_max=("mesh_iid_probe_max","mean"),
                        fps_lower_seeds=("fps_lower","sum"))
    shape["fps_reduction_pct"] = 100 * (1 - shape.fps_probe_max / shape.mesh_iid_probe_max)
    shape["fps_lower_shape_mean"] = shape.fps_probe_max < shape.mesh_iid_probe_max
    width = shape.groupby("k", as_index=False).agg(
        shapes=("shape","size"),fps_lower_shapes=("fps_lower_shape_mean","sum"),
        fps_lower_pairs=("fps_lower_seeds","sum"),pairs=("seeds","sum"),
        fps_mean_probe_max=("fps_probe_max","mean"),mesh_iid_mean_probe_max=("mesh_iid_probe_max","mean"),
        mean_within_shape_reduction_pct=("fps_reduction_pct","mean"),
        min_within_shape_reduction_pct=("fps_reduction_pct","min"),
        max_within_shape_reduction_pct=("fps_reduction_pct","max"))
    return shape, width


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,required=True,help="Historical team code containing src/data_utils.py")
    parser.add_argument("--processed",type=Path,required=True,help="Prepared data with normalized_mesh.npz and samples.npz")
    parser.add_argument("--phase",type=Path,default=Path(__file__).resolve().parents[1],
                        help="Phase 5 directory containing budget_sweep and geometry_runs")
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    phase=args.phase.resolve()
    repo=args.repo.resolve()
    sys.path[:0]=[str(phase),str(repo)]
    from src.data_utils import sample_surface
    from samplers import select_indices

    ref_path=phase/"budget_sweep/observations.csv"
    ref=pd.read_csv(ref_path,dtype={"shape":str},float_precision="round_trip")
    ref=ref[ref.method=="fps"].set_index(["shape","k","seed"]).sort_index()
    shapes=sorted(ref.index.get_level_values("shape").unique())
    expected=pd.MultiIndex.from_product([shapes,BUDGETS,SEEDS],names=ref.index.names)
    if len(shapes)!=13 or not ref.index.equals(expected):
        raise ValueError("FPS results do not contain exactly 13 × 5 × 30 unique observations")
    rows=[]
    inputs={}
    worst_replay=0.0
    worst_brute=0.0
    for shape_name in shapes:
        folder=args.processed/shape_name
        prior=json.loads((phase/"geometry_runs"/shape_name/"input_hashes.json").read_text())
        hashes={name:sha(path) for name,path in (
            ("samples.npz",folder/"samples.npz"),("normalized_mesh.npz",folder/"normalized_mesh.npz"),
            ("src/data_utils.py",repo/"src/data_utils.py"),("src/models.py",repo/"src/models.py"),
            ("samplers.py",phase/"samplers.py"))}
        if any(prior[name]!=value for name,value in hashes.items()):
            raise ValueError(f"Input changed since the FPS geometry sweep: {shape_name}")
        with np.load(folder/"normalized_mesh.npz",allow_pickle=False) as mesh:
            triangles=mesh["triangles"].astype(np.float64)
        with np.load(folder/"samples.npz",allow_pickle=False) as data:
            candidates=data["surface_points"]
        probes,_=sample_surface(triangles,PROBE_COUNT,PROBE_SEED)
        inputs[shape_name]={**hashes,"probe_points_sha256":point_sha(probes),"triangles":len(triangles)}
        fps_ids=select_indices(candidates,max(BUDGETS),"fps",SEEDS[0])
        for k in BUDGETS:
            pts=candidates[fps_ids[:k]]
            stored=ref.loc[(shape_name,k,SEEDS[0])]
            new_fps=float(cKDTree(pts).query(probes)[0].max())
            fps_diff=abs(new_fps-float(stored.probe_max))
            worst_replay=max(worst_replay,fps_diff)
            if fps_diff>1e-12 or hashlib.sha256(fps_ids[:k].astype("<i8").tobytes()).hexdigest()!=stored.candidate_indices_sha256:
                raise ValueError(f"Archived FPS radius or anchors could not be reproduced: {shape_name}, K={k}")
            for seed in SEEDS:
                # With-replacement area-proportional face selection, followed by fresh
                # uniform barycentric points. The probe uses a separate fixed seed.
                iid,_=sample_surface(triangles,k,seed)
                if iid.shape!=(k,3) or not np.isfinite(iid).all():
                    raise ValueError(f"Invalid mesh draw: {shape_name}, {k}, {seed}")
                iid_r=float(cKDTree(iid).query(probes)[0].max())
                if seed==SEEDS[0]:
                    brute_diff=abs(iid_r-brute_radius(probes,iid))
                    worst_brute=max(worst_brute,brute_diff)
                    if brute_diff>1e-12:
                        raise ValueError(f"IID nearest-neighbour check failed: {shape_name}, K={k}")
                f=float(ref.loc[(shape_name,k,seed),"probe_max"])
                rows.append(dict(shape=shape_name,k=k,seed=seed,fps_probe_max=f,mesh_iid_probe_max=iid_r,
                                 fps_lower=f<iid_r,mesh_iid_anchors_sha256=point_sha(iid)))
    raw=pd.DataFrame(rows)
    shape_summary,k_summary=summarize(raw)
    if len(raw)!=1950 or len(shape_summary)!=65 or not (shape_summary.seeds==30).all():
        raise ValueError("Incomplete output")
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    files={}
    for name,table in (("observations",raw),("shape_means",shape_summary),("summary",k_summary)):
        path=out/f"uniform_iid_{name}.csv"
        tmp=path.with_suffix(".tmp")
        table.to_csv(tmp,index=False)
        tmp.replace(path)
        files[path.name]=sha(path)
    checks=dict(shapes=len(shapes),budgets=list(BUDGETS),anchor_seeds=list(SEEDS),observations=len(raw),
                probe_count=PROBE_COUNT,probe_seed=PROBE_SEED,archived_fps_table_sha256=sha(ref_path),
                replayed_fps_radii_and_anchor_hashes=65,max_fps_replay_abs_difference=worst_replay,
                independently_checked_iid_radii=65,max_kdtree_vs_brute_abs_difference=worst_brute,
                script_sha256=sha(Path(__file__)),outputs_sha256=files,python=platform.python_version(),
                numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,inputs=inputs)
    check_path=out/"uniform_iid_checks.json"
    tmp=check_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(checks,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(check_path)
    print(k_summary.to_string(index=False))


if __name__=="__main__":
    main()
