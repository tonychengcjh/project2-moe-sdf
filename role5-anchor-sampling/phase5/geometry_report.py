"""Build the geometry report and comparison plot from all evaluated cohorts."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

LABELS={"random":"均匀随机","fps":"FPS","poisson":"离散泊松盘","d2":"k-means++ D²"}
METRICS={"probe_max":"独立探针最大距离（主指标）","candidate_max":"候选集最大距离",
         "probe_p95":"探针距离第 95 百分位","probe_mean":"平均探针距离",
         "plane_test_mae":"最近切平面测试 MAE","plane_near_mae":"最近切平面近表面 MAE"}


def short_name(name):
    models={"shapenet_a1017765200c668c6ecd5ddc73f570a8":"ShapeNet airplane",
            "shapenet_f672eccfe1739e962dcf15e1dea29cf0":"ShapeNet lamp"}
    prefix=name.split("_seed")[0]
    if prefix in models:
        return models[prefix]
    return name.split("_seed")[0]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    out=p.parse_args().out
    df=pd.read_csv(out/"geometry_summary.csv")
    means=pd.read_csv(out/"geometry_shape_means.csv")
    pairs=pd.read_csv(out/"geometry_shape_pairs.csv")
    n=means["shape"].nunique()
    by_cohort=means.groupby("cohort")["shape"].nunique().to_dict()
    suite="、".join(f"{dataset} {count} 个" for dataset,count in by_cohort.items())
    lines=["# 固定 128 个锚点：四种采样器的表面覆盖比较","",
           f"实际测得 {n} 个形状（{suite}）。同形状的四种方法使用完全相同的 4,096 个候选点、16,384 个独立面积探针和 30 个种子。下列距离和误差均越低越好。","","## 主指标：独立探针最坏覆盖","",
           "|比较对象|对照半径|FPS 半径|FPS 相对降幅|FPS 形状胜/平/负|FPS 配对胜/平/负|",
           "|---|---:|---:|---:|---:|---:|"]
    for row in df.query("cohort=='all' and metric=='probe_max'").itertuples():
        lines.append(f"|{LABELS[row.comparator]}|{row.baseline_mean:.6f}|{row.fps_mean:.6f}|{row.reduction_pct:.2f}%|{row.shape_wins}/{row.shape_ties}/{row.shapes-row.shape_wins-row.shape_ties}|{row.seed_wins}/{row.seed_ties}/{row.pairs-row.seed_wins-row.seed_ties}|")
    lines+=["","每个形状先对种子取平均，再对形状等权。形状胜负按形状内均值判定，配对胜负按同形状同种子的两次观测判定，绝对差不超过 1e-12 计平。各形状和种子共享输入；配对数不等于独立形状数。","",
            "## 全部预设指标","",
            "|指标|FPS|均匀随机|离散泊松盘|k-means++ D²|最小等权均值|","|---|---:|---:|---:|---:|---|"]
    methods=("fps","random","poisson","d2")
    overall=means.groupby("method")[list(METRICS)].mean()
    for metric,label in METRICS.items():
        cells="|".join(f"{overall.loc[m,metric]:.6f}" for m in methods)
        lines.append(f"|{label}|{cells}|{LABELS[overall[metric].idxmin()]}|")
    table=means.pivot(index=["cohort","shape"],columns="method",values="probe_max")
    lines+=["","## 主指标逐形状结果","","|数据集与形状|FPS|均匀随机|离散泊松盘|k-means++ D²|最低者|","|---|---:|---:|---:|---:|---|"]
    for (dataset,name),row in table.iterrows():
        cells="|".join(f"{row[m]:.5f}" for m in methods)
        lines.append(f"|{short_name(name)}|{cells}|{LABELS[row.idxmin()]}|")
    lines+=["","此处的切平面误差是对独立 SDF 测试标签的无训练评估。训练后网络的排序应使用完整的端到端训练结果。方法和检查依据见[预设方案](geometry_protocol.md)、[逐种子观测](geometry_observations.csv)、[各指标配对汇总](geometry_summary.csv)和[核对记录](geometry_checks.json)。",""]
    (out/"geometry_report.md").write_text("\n".join(lines))
    fig,axes=plt.subplots(1,3,figsize=(10.5,4.8),sharey=True,constrained_layout=True)
    for ax,method,name in zip(axes,("random","poisson","d2"),("Uniform random","Poisson-disk thinning","k-means++ D²")):
        sub=pairs[(pairs.comparator==method)&(pairs.metric=="probe_max")].sort_values(["cohort","shape"])
        labels=[short_name(s).replace("thingi10k_","").replace("shapenet_","") for s in sub["shape"]]
        vals=sub.reduction_pct
        ax.barh(labels,vals,color=["#237486" if x>=0 else "#ba634d" for x in vals])
        ax.axvline(0,color="#4f5659",lw=.8)
        ax.set_title(name,fontsize=10)
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="x",alpha=.20)
        ax.set_axisbelow(True)
    fig.supylabel("Shape")
    fig.suptitle("Reduction in maximum surface-probe distance with FPS")
    fig.supxlabel("Relative to each comparator (%) · K=128 · 30 paired seeds per shape",fontsize=10)
    limit=max(5,5*(int(pairs[pairs.metric=="probe_max"].reduction_pct.abs().max()/5)+1))
    for ax in axes: ax.set_xlim((-limit if (pairs[pairs.metric=="probe_max"].reduction_pct<0).any() else 0),limit)
    fig.savefig(out/"geometry_comparison.pdf")
    plt.close(fig)


if __name__=="__main__":
    main()
