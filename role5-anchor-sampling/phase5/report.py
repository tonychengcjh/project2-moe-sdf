"""Build the Phase 5 report from the complete, balanced 13-shape result tables."""
import argparse
import json
from pathlib import Path

import pandas as pd

LABEL = {"fps":"FPS", "d2":"k-means++ D²", "random":"均匀随机", "poisson":"离散泊松盘式"}
ORDER = ("random", "d2", "poisson")
SHAPES = {"a1017765200c668c6ecd5ddc73f570a8":"ShapeNet 飞机",
          "f672eccfe1739e962dcf15e1dea29cf0":"ShapeNet 台灯"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results",type=Path,default=Path(__file__).parent)
    base=parser.parse_args().results
    audit=json.loads((base/"input_audit.json").read_text())
    if len(audit)!=13 or not all(r["available"] and r["team_mesh_digest_verified"] for r in audit):
        raise ValueError("Report requires all thirteen verified geometries")
    shape_means=pd.read_csv(base/"geometry_shape_means.csv")
    geom=pd.read_csv(base/"geometry_summary.csv").query("cohort=='all' and metric=='probe_max'").set_index("comparator")
    sensitivity=pd.read_csv(base/"probe_robustness_summary.csv").query("cohort=='all' and probe_set=='union'").set_index("comparator")
    train=pd.read_csv(base/"neural/runs.csv",dtype={"shape":str})
    neural=pd.read_csv(base/"neural/fps_comparisons.csv").query("cohort=='all' and metric=='mae'").set_index("baseline")
    if len(train)!=52 or train.duplicated(["shape","method"]).any() or not (train.groupby("shape").size()==4).all():
        raise ValueError("Incomplete end-to-end comparison")
    if set(train["shape"]) != {r["data_version"].split("_")[1] for r in audit}:
        raise ValueError("Shape mismatch")
    lines=["# 角色 5 · 13 个形状的四方法比较","",
           "**结论。** 当目标是用固定数量的锚点控制表面上最大的无覆盖空隙，四种候选方法中，FPS 表现最好。每个形状先对 30 个采样种子取均值，在 11 个 Thingi10K 形状、ShapeNet 飞机和台灯上，FPS 的最大探针距离均最低。",
           "", "## 固定 128 个锚点的最差覆盖","",
           "每个形状提供 4,096 个候选表面点及其法向量。每种方法选择 128 个锚点，用同一组独立面积加权表面探针计算到最近锚点的最大欧氏距离。每个形状先平均种子，再按形状等权。这里衡量的是探针集上的最坏距离，连续曲面仍可能出现更大的空隙。","",
           "|比较方法|对照半径|FPS 半径|FPS 降幅|FPS 形状胜数|FPS 单次配对胜数|换用 65,536 个探针后的降幅|",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for method in ORDER:
        v=geom.loc[method]
        lines.append(f"|{LABEL[method]}|{v.baseline_mean:.6f}|{v.fps_mean:.6f}|{v.reduction_pct:.2f}%|{int(v.shape_wins)}/13|{int(v.seed_wins)}/390|{sensitivity.loc[method,'reduction_pct']:.2f}%|")
    means=shape_means.groupby("method").mean(numeric_only=True)
    budget=pd.read_csv(base/"half_budget_summary.csv").query("cohort=='all' and fps_k==128 and metric=='probe_max'").set_index("reference")
    lines+=["","**锚点数减半时。** 用 128 个 FPS 锚点对比 256 个对照锚点，按所有形状等权汇总，最大空隙相对随机法、D²、泊松盘式的降幅依次为 "+ "、".join(f"{budget.loc[m,'reduction_pct']:+.2f}%" for m in ORDER)+"。在这个预算比较中，泊松盘式用更多锚点取得了更小的最大空隙。[所有预算和指标](half_budget_report.md)"]
    lines+=["",f"泊松盘式与 FPS 的差距最小。平均探针距离为泊松盘式 {means.loc['poisson','probe_mean']:.6f}、FPS {means.loc['fps','probe_mean']:.6f}，前者更低。因此可把 FPS 的优势具体表述为控制最差覆盖；均值、尾部和最大值是不同目标。",
            "", "## 完整模型的训练精度","",
            "每种方法与形状的组合使用同一训练、验证、测试划分，种子 42，100 轮，按验证 MAE 选定最佳权重。共比较 52 个 MoE，复用已复评的 22 个历史模型，新训 30 个。训练用了一个种子，下面的胜负按实测测试 MAE 大小判定。团队默认初始带宽随锚点间距变化，之后可学习。","",
            "|采样方法|13 形状平均测试 MAE|FPS 相对该方法的 MAE 降幅|FPS 胜 / 平 / 负|",
            "|---|---:|---:|---:|",f"|FPS|{neural.loc['random','mean_fps']:.6f}|—|—|"]
    for m in ORDER:
        v=neural.loc[m]
        lines.append(f"|{LABEL[m]}|{v.mean_baseline:.6f}|{v.fps_mean_reduction_pct:+.2f}%|{int(v.fps_wins)} / {int(v.ties)} / {int(v.fps_losses)}|")
    ranks=pd.read_csv(base/"neural/method_ranks.csv").query("cohort=='all' and metric=='mae'").set_index("method")
    winner=ranks.mean_error.idxmin()
    lines+=["",f"四种方法中，{LABEL[winner]} 的等权平均测试 MAE 最低（{ranks.loc[winner,'mean_error']:.6f}）。逐形状看，FPS 在 {int(ranks.loc['fps','best_or_tied_best'])}/13 个形状上取得四种方法中的最低误差（含并列）。"]
    region=pd.read_csv(base/"neural/fps_comparisons.csv").query("cohort=='all'").set_index(["metric","baseline"])
    lines+=["","**查询区域会改变排名。** 下表使用同一批权重，将保留测试集按已有区域标签拆分；正值表示 FPS 的平均 MAE 更低。","","|对照方法|均匀空间查询的 FPS 降幅|近表面查询的 FPS 降幅|","|---|---:|---:|"]
    for m in ORDER:
        lines.append(f"|{LABEL[m]}|{region.loc[('uniform_mae',m),'fps_mean_reduction_pct']:+.2f}%|{region.loc[('near_mae',m),'fps_mean_reduction_pct']:+.2f}%|")
    lines+=["","降幅为负时，说明对照方法的测试误差更低。两种 ShapeNet 模型也使用完整的 4,096 个候选锚点和测试集。","",
            "|正式 ShapeNet 模型|FPS MAE|随机 MAE|泊松盘式 MAE|D² MAE|","|---|---:|---:|---:|---:|"]
    held=train.pivot(index="shape", columns="method",values="mae")
    for shape,label in SHAPES.items():
        row=held.loc[shape]
        lines.append(f"|{label}|{row['fps']:.6f}|{row['random']:.6f}|{row['poisson']:.6f}|{row['d2']:.6f}|")
    lines+=["","## 组群可直接使用的表述","",
            f"角色 5 已完成全部 13 个形状的四方法对照。固定 128 个锚点，FPS 在每个形状上留下的最大覆盖空隙都最小，平均比随机法小 {geom.loc['random','reduction_pct']:.1f}%、比 D² 小 {geom.loc['d2','reduction_pct']:.1f}%、比泊松盘式小 {geom.loc['poisson','reduction_pct']:.1f}%。训练 100 轮、固定种子 42 时，FPS 的测试 MAE 在 {int(neural.loc['random','fps_wins'])}/13 个形状上低于随机法。报告最有把握的结论是 FPS 能减少覆盖盲区，训练精度需按实际对照和形状解读。",
            "", "## 文件与复现","",
            "- [本地复现步骤](复现步骤.md) · [数据核验](input_audit.json) · [几何方案](geometry_protocol.md) · [四种方法的选点实现](samplers.py) · [理论保证与四方法例子](理论比较.md)",
            "- [几何报告与逐形状表](geometry_report.md) · [探针敏感性复核](probe_robustness_report.md)",
            "- [13 形状的覆盖与训练误差图](method_comparison.pdf) · [训练方案与复现](neural/README.md) · [52 条训练结果](neural/runs.csv) · [逐对照汇总](neural/fps_comparisons.csv)"]
    idx=lines.index("## 文件与复现")
    r=neural.loc["random"]
    lines[idx:idx]=["## Paragraph for the final report","",
                    f"Across the 13 objects in the main benchmark, farthest-point sampling (FPS) achieved the lowest maximum surface-probe distance at 128 anchors on every object after averaging 30 sampling seeds. Relative to uniform random, k-means++ D² initialization and discrete Poisson-disk sampling, the reductions in the equally weighted mean radius were {geom.loc['random','reduction_pct']:.1f}%, {geom.loc['d2','reduction_pct']:.1f}% and {geom.loc['poisson','reduction_pct']:.1f}%, respectively. With half as many anchors, FPS also reduced the maximum probe distance by {budget.loc['random','reduction_pct']:.1f}% relative to 256 random anchors. In matched 100-epoch fits at training seed 42, FPS had lower test MAE than random sampling on {int(r.fps_wins)} of 13 objects (mean MAE {r.mean_fps:.6f} versus {r.mean_baseline:.6f}). The most consistent advantage of FPS was its control of the largest surface gaps.",""]
    (base/"README.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
