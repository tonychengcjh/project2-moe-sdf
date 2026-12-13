"""Compare FPS with double-budget random, D² and Poisson-disk thinning."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from geometry import METHODS, SEEDS, sha, cohort
from samplers import select_indices

METRICS=("probe_max","probe_mean","probe_p95")
BUDGETS=((64,"fps"),(256,"random"),(256,"poisson"),(256,"d2"))


def measure(folder, output, sample_surface):
    base=output/"geometry_runs"/folder.name
    digests=json.loads((base/"input_hashes.json").read_text())
    for name in ("samples.npz","normalized_mesh.npz"):
        assert sha(folder/name)==digests[name]
    assert sha(Path(__file__).with_name("samplers.py"))==digests["samplers.py"]
    with np.load(folder/"samples.npz") as data:
        points=data["surface_points"]
    with np.load(folder/"normalized_mesh.npz") as data:
        probes,_=sample_surface(data["triangles"].astype(np.float64),16384,20261201)
    result=[]
    for seed in SEEDS:
        for k,method in BUDGETS:
            ids=select_indices(points,k,method,seed)
            assert len(ids)==len(np.unique(ids))==k
            distance=cKDTree(points[ids]).query(probes)[0]
            result.append(dict(shape=folder.name,k=k,seed=seed,method=method,
                           probe_max=distance.max(),probe_mean=distance.mean(),
                           probe_p95=np.quantile(distance,.95)))
    return pd.DataFrame(result)


def main():
    p=argparse.ArgumentParser()
    for name in ("repo","processed","phase4","out"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    sys.path.insert(0,str(args.repo.resolve()))
    from src.data_utils import sample_surface
    initial=pd.read_csv(args.out/"geometry_observations.csv")
    names=sorted(initial["shape"].unique())
    extras=[]
    for name in names:
        extras.append(measure(args.processed/name,args.out,sample_surface))
        print(f"{name}: 120 additional observations",flush=True)
    key=["shape","k","seed","method"]
    data=pd.concat([initial[key+list(METRICS)],*extras],ignore_index=True)
    assert not data.duplicated(key).any() and len(data)==len(names)*len(SEEDS)*8
    data.to_csv(args.out/"half_budget_observations.csv",index=False)
    old=pd.read_csv(args.phase4)
    regression=old.merge(data,on=key,suffixes=("_old","_new"),validate="one_to_one")
    # Four records per seed: FPS 64, both Random/FPS 128, Random 256.
    expected=sum(cohort(n)=="Thingi10K" for n in names)*len(SEEDS)*4
    assert len(regression)==expected
    max_delta=max((regression[m+"_old"]-regression[m+"_new"]).abs().max() for m in METRICS)
    assert max_delta<1.e-12
    paired=[]
    for k in (64,128):
        left=data[(data.method=="fps") & (data.k==k)]
        for method in METHODS:
            if method=="fps":
                continue
            right=data[(data.method==method) & (data.k==2*k)]
            merged=left.merge(right,on=["shape","seed"],suffixes=("_fps","_ref"),validate="one_to_one")
            assert len(merged)==len(names)*len(SEEDS)
            for m in METRICS:
                part=merged[["shape","seed",m+"_fps",m+"_ref"]].copy()
                part.columns=["shape","seed","fps_radius_or_distance","ref_radius_or_distance"]
                part=part.assign(fps_k=k,reference_k=2*k,reference=method,metric=m)
                paired.append(part)
    paired=pd.concat(paired,ignore_index=True)
    paired["cohort"]=paired["shape"].map(cohort)
    paired.to_csv(args.out/"half_budget_pairs.csv",index=False)
    dims=["shape","cohort","fps_k","reference_k","reference","metric"]
    paired["gap"]=paired.ref_radius_or_distance-paired.fps_radius_or_distance
    paired["win"]=paired.gap>1.e-12
    paired["tie"]=paired.gap.abs()<=1.e-12
    shapes=paired.groupby(dims,as_index=False).agg(fps_mean=("fps_radius_or_distance","mean"),
                  ref_mean=("ref_radius_or_distance","mean"),seed_wins=("win","sum"),
                  seed_ties=("tie","sum"),pairs=("seed","size"))
    shapes["reduction_pct"]=100*(1-shapes.fps_mean/shapes.ref_mean)
    shapes.to_csv(args.out/"half_budget_shape_means.csv",index=False)
    rows=[]
    for label,group in [("all",shapes),*list(shapes.groupby("cohort"))]:
        for (kf,kr,meth,met),g in group.groupby(dims[2:]):
            delta=g.ref_mean-g.fps_mean
            ref=g.ref_mean.mean()
            fps=g.fps_mean.mean()
            rows.append(dict(cohort=label,fps_k=kf,reference_k=kr,reference=meth,metric=met,
                             fps_mean=fps,ref_mean=ref,reduction_pct=100*(1-fps/ref),
                             shape_wins=int((delta>1.e-12).sum()),shape_ties=int((delta.abs()<=1.e-12).sum()),
                             shapes=len(g),seed_wins=g.seed_wins.sum(),seed_ties=g.seed_ties.sum(),pairs=g.pairs.sum()))
    result=pd.DataFrame(rows)
    result.to_csv(args.out/"half_budget_summary.csv",index=False)
    lines=["# 半预算比较：FPS 64/128 个锚点对照其他方法 128/256 个锚点","",
           f"共 {len(names)} 个正式形状，每个形状 30 个配对种子，独立表面探针与等预算主试验相同。每格给出 FPS 相对对照方法的降幅及胜出的形状数，正值表示 FPS 距离较小。每个形状先平均种子，再对形状等权。","",
           "|FPS 锚点|对照锚点|对照方法|最大距离 降幅／胜出形状|平均距离 降幅／胜出形状|95 分位距离 降幅／胜出形状|","|---:|---:|---|---:|---:|---:|"]
    labels={"random":"随机","poisson":"离散泊松盘","d2":"k-means++ D²"}
    for (k,kr,m),grp in result[result.cohort=="all"].groupby(["fps_k","reference_k","reference"]):
        sub=grp.set_index("metric")
        cells="|".join(f"{sub.loc[met,'reduction_pct']:+.2f}% ／ {sub.loc[met,'shape_wins']}/{len(names)}" for met in METRICS)
        lines.append(f"|{k}|{kr}|{labels[m]}|{cells}|")
    lines+=["",f"K=128 数据来自等预算主试验，其他预算重新计算。和第四阶段 Thingi10K 对照重叠的 {len(regression)*len(METRICS):,} 项数值均已核验，最大绝对差 {max_delta:g}。本表衡量几何覆盖，没有比较半预算下的神经网络训练误差或推理速度。","",
            "[逐形状配对](half_budget_shape_means.csv) · [逐种子全记录](half_budget_pairs.csv) · [分数据集汇总](half_budget_summary.csv)",""]
    (args.out/"half_budget_report.md").write_text("\n".join(lines))
    print("\n".join(lines[:13]))


if __name__=="__main__":
    main()
