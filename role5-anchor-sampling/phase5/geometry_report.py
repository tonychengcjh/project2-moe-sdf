"""Build the geometry report from all evaluated cohorts."""
import argparse
from pathlib import Path

import pandas as pd

from plot_comparison import SHAPE_NAMES

LABELS={"random":"均匀随机","fps":"FPS","poisson":"Poisson-disk sampling","d2":"k-means++ D²"}
METRICS={"probe_max":"独立探针最大距离（主指标）","candidate_max":"候选集最大距离",
         "probe_p95":"探针距离第 95 百分位","probe_mean":"平均探针距离",
         "plane_test_mae":"最近切平面测试 MAE","plane_near_mae":"最近切平面近表面 MAE"}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    out=p.parse_args().out
    df=pd.read_csv(out/"geometry_summary.csv")
    means=pd.read_csv(out/"geometry_shape_means.csv")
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
            "|指标|FPS|均匀随机|Poisson-disk sampling|k-means++ D²|最小等权均值|","|---|---:|---:|---:|---:|---|"]
    methods=("fps","random","poisson","d2")
    overall=means.groupby("method")[list(METRICS)].mean()
    for metric,label in METRICS.items():
        cells="|".join(f"{overall.loc[m,metric]:.6f}" for m in methods)
        lines.append(f"|{label}|{cells}|{LABELS[overall[metric].idxmin()]}|")
    means["id"]=means["shape"].str.split("_").str[1]
    table=means.pivot(index="id",columns="method",values="probe_max")
    table=table.loc[[shape for shape in SHAPE_NAMES if shape in table.index]]
    lines+=["","## 主指标逐形状结果","","|数据集与形状|FPS|均匀随机|Poisson-disk sampling|k-means++ D²|最低者|","|---|---:|---:|---:|---:|---|"]
    for shape,row in table.iterrows():
        cells="|".join(f"{row[m]:.5f}" for m in methods)
        lines.append(f"|{SHAPE_NAMES[shape]}|{cells}|{LABELS[row.idxmin()]}|")
    lines+=["","此处的切平面误差是对独立 SDF 测试标签的无训练评估。报告插图见[13 个形状的独立探针覆盖半径对照](method_comparison.pdf)。方法和检查依据见[预设方案](geometry_protocol.md)、[逐种子观测](geometry_observations.csv)、[各指标配对汇总](geometry_summary.csv)和[核对记录](geometry_checks.json)。",""]
    (out/"geometry_report.md").write_text("\n".join(lines))


if __name__=="__main__":
    main()
