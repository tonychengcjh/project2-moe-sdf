"""Check whether geometry rankings persist under four new independent probe draws."""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from geometry import METHODS, K, SEEDS, cohort, sha
from samplers import select_indices

PROBE_SEEDS=(20261214,20261215,20261216,20261217)


def evaluate(folder, output, sample_surface):
    original=pd.read_csv(output/"geometry_runs"/folder.name/"observations.csv").set_index(["seed","method"])
    with np.load(folder/"normalized_mesh.npz") as mesh:
        t=mesh["triangles"].astype(np.float64)
        probes=np.vstack([sample_surface(t,16384,s)[0] for s in PROBE_SEEDS])
    with np.load(folder/"samples.npz") as data:
        points=data["surface_points"]
    rows=[]
    for seed in SEEDS:
        for method in METHODS:
            ids=select_indices(points,K,method,seed)
            digest=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()
            assert digest==original.loc[(seed,method),"candidate_indices_sha256"]
            distances=cKDTree(points[ids]).query(probes)[0].reshape(len(PROBE_SEEDS),16384)
            maxima=distances.max(axis=1)
            for probe_seed,radius in zip((*PROBE_SEEDS,"union"),(*maxima,maxima.max())):
                rows.append(dict(shape=folder.name,cohort=cohort(folder.name),k=K,seed=seed,
                                 method=method,probe_set=str(probe_seed),radius=radius))
    return pd.DataFrame(rows)


def summarize(output):
    df=pd.concat([pd.read_csv(f,dtype={"probe_set":str}) for f in sorted(
                (output/"geometry_runs").glob("*/probe_robustness.csv"))],ignore_index=True)
    expected=set(pd.read_csv(output/"geometry_shape_means.csv")["shape"])
    assert set(df["shape"])==expected and len(df)==600*len(expected)
    keys=["shape","k","seed","method","probe_set"]
    assert not df.duplicated(keys).any() and np.isfinite(df.radius).all()
    df.to_csv(output/"probe_robustness_observations.csv",index=False)
    agg=[]
    for (dataset,shape,probes),d in df.groupby(["cohort","shape","probe_set"],sort=True):
        values=d.pivot(index="seed",columns="method",values="radius")
        for method in (m for m in METHODS if m!="fps"):
            delta=values[method]-values.fps
            agg.append(dict(cohort=dataset,shape=shape,probe_set=probes,comparator=method,
                            baseline=values[method].mean(),fps=values.fps.mean(),
                            seed_wins=int((delta>1.e-12).sum()),seed_ties=int((delta.abs()<=1.e-12).sum()),
                            pairs=len(delta)))
    agg=pd.DataFrame(agg)
    agg.to_csv(output/"probe_robustness_by_shape.csv",index=False)
    results=[]
    for label,group in [("all",agg),*list(agg.groupby("cohort"))]:
        for (probes,method),g in group.groupby(["probe_set","comparator"]):
            delta=g.baseline-g.fps
            results.append(dict(cohort=label,probe_set=probes,comparator=method,shapes=len(delta),
                               baseline_mean=g.baseline.mean(),fps_mean=g.fps.mean(),
                               reduction_pct=100*(1-g.fps.mean()/g.baseline.mean()),
                               shape_wins=int((delta>1.e-12).sum()),shape_ties=int((delta.abs()<=1.e-12).sum()),
                               pairs=g.pairs.sum(),seed_wins=g.seed_wins.sum(),seed_ties=g.seed_ties.sum()))
    out=pd.DataFrame(results)
    out.to_csv(output/"probe_robustness_summary.csv",index=False)
    lines=["# 独立探针复核","","本项是在主试验之后增加的敏感性分析。原锚点索引逐次通过 SHA-256 检查；只更换独立评估表面点。4 次各自生成 16,384 个面积加权探针。并集统计先对每个固定锚点集合取 65,536 个探针距离的最大值，再平均种子，最后对形状等权。","",
            "|探针种子|比较方法|FPS 相对降幅|胜/平/负形状|胜/平/负种子配对|","|---|---|---:|---:|---:|"]
    for r in out[out.cohort=="all"].itertuples():
        lines.append(f"|{r.probe_set}|{r.comparator}|{r.reduction_pct:.2f}%|{r.shape_wins}/{r.shape_ties}/{r.shapes-r.shape_wins-r.shape_ties}|{r.seed_wins}/{r.seed_ties}/{r.pairs-r.seed_wins-r.seed_ties}|")
    lines+=["","[每次观测](probe_robustness_observations.csv) · [逐形状配对](probe_robustness_by_shape.csv) · [含各数据集的汇总](probe_robustness_summary.csv)",""]
    (output/"probe_robustness_report.md").write_text("\n".join(lines))
    print(out.query("cohort=='all' and comparator=='poisson'").to_string(index=False),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--processed",action="append",default=[],type=Path)
    p.add_argument("--folder",action="append",default=[],type=Path)
    a=p.parse_args()
    sys.path.insert(0,str(a.repo.resolve()))
    from src.data_utils import sample_surface
    folders=list(a.folder)
    for root in a.processed:
        folders.extend(sorted(f.parent for f in root.glob("*/samples.npz")))
    for folder in folders:
        out=a.out/"geometry_runs"/folder.name/"probe_robustness.csv"
        # Link to the exact meshes and samples used in the main analysis.
        import json
        hashes=json.loads(out.with_name("input_hashes.json").read_text())
        assert all(sha(folder/n)==hashes[n] for n in ("samples.npz","normalized_mesh.npz"))
        records=evaluate(folder,a.out,sample_surface)
        temp=out.with_suffix(".tmp")
        records.to_csv(temp,index=False)
        temp.replace(out)
        print(f"{folder.name}: {len(records)} radii",flush=True)
    summarize(a.out)


if __name__=="__main__":
    main()
