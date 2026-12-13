"""Write the fixed-K Role 5 handoff using Table 1's mean of shape-relative changes."""
from pathlib import Path
import argparse
import pandas as pd

BASELINES = {"random":"均匀随机", "d2":"k-means++ D²", "poisson":"Poisson-disk sampling"}


def comparisons(frame, metric):
    scores = frame.pivot(index="shape", columns="method", values=metric)
    if len(scores) != 13 or scores.isna().any().any():
        raise ValueError("The report requires complete paired observations on all 13 shapes.")
    return pd.DataFrame({m:100*(scores.fps/scores[m]-1) for m in BASELINES})


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--results",type=Path,default=Path(__file__).parent)
    base=cli.parse_args().results
    train=pd.read_csv(base/"neural/runs.csv",dtype={"shape":str})
    geo=pd.read_csv(base/"geometry_shape_means.csv")
    cover=pd.read_csv(base/"geometry_summary.csv").query("cohort=='all' and metric=='probe_max'").set_index("comparator")
    cost=pd.read_csv(base/"half_budget_summary.csv").query("cohort=='all' and fps_k==128 and metric=='probe_max'").set_index("reference")
    neural=comparisons(train,"mae")
    tangent=comparisons(geo,"plane_test_mae")
    three=neural.loc["100028"]
    rows=pd.DataFrame({"comparator":list(BASELINES)})
    rows["mean_shape_relative_test_mae_pct"]=rows.comparator.map(neural.mean())
    rows["mean_shape_relative_plane_mae_pct"]=rows.comparator.map(tangent.mean())
    rows["three_blocks_relative_test_mae_pct"]=rows.comparator.map(three)
    rows["coverage_reduction_ratio_of_means_pct"]=rows.comparator.map(cover.reduction_pct)
    rows.to_csv(base/"report_statistics.csv",index=False)
    text=["# 角色 5 · 13 个形状的锚点采样比较","",
          "最稳定的发现是最坏覆盖：在 128 个锚点、30 个采样种子下，FPS 在每个形状上的平均最大空隙都是四种方法中最小的。训练后的整体测试 MAE 只有一个训练种子，无法据此区分哪种采样方法总体更好。","",
          "## 固定预算结果","",
          "前三列为 FPS 相对各对照的变化。覆盖沿用几何实验口径，以两种方法跨形状的平均覆盖半径之比计算降幅。误差按团队表 1 口径，先在每个形状计算 (FPS − 对照) / 对照，再对 13 个形状等权平均；负值表示 FPS 误差较低。","",
          "|对照方法|最大空隙降幅|训练前切平面测试 MAE 变化|训练后测试 MAE 变化|Three blocks 训练后 MAE 变化|",
          "|---|---:|---:|---:|---:|"]
    for m,label in BASELINES.items():
        text.append(f"|{label}|{cover.loc[m,'reduction_pct']:.1f}%|{tangent[m].mean():+.1f}%|{neural[m].mean():+.1f}%|{three[m]:+.1f}%|")
    text+=["","最近切平面结果使用完整留出测试集和锚点处的定向法向量，未拟合注意力或残差。四种完整 MoE 在相同数据划分下训练 100 轮，以验证 MAE 最低的轮次评估测试集。种子 42 的平均误差差异不足以确定总体排序，也未做等效性检验。",
           "",f"**Three blocks 是有重复证据的例外。** 在 K=128 下，FPS 相对另外三种方法的单种子误差高 {three.min():.0f}%–{three.max():.0f}%。此前该形状的 FPS–随机配对覆盖 K=64、128、256 和种子 42–44，9 对均由随机法取得较低 MAE。几何覆盖改善不能保证学习到的距离场更准。",
           "",f"**锚点减半。** 128 个 FPS 对 256 个随机锚点，最大探针距离平均小 {cost.loc['random','reduction_pct']:.1f}%；对 256 个 D² 锚点小 {cost.loc['d2','reduction_pct']:.1f}%；对 256 个 Poisson-disk sampling 锚点则大 {-cost.loc['poisson','reduction_pct']:.1f}%。",
           "", "## 给 Alex 的材料","",
           "- [可直接用于第 6 节的英文段落、图注与附录补行](section6_for_alex.md) · [固定预算覆盖图](method_comparison.pdf)",
           "- [理论与适用条件](理论比较.md) · [表 1 口径计算底表](report_statistics.csv) · [52 项训练指标](neural/runs.csv)",
           "- [几何设定和逐形状数值](geometry_report.md) · [更换探针复核](probe_robustness_report.md) · [减半预算](half_budget_report.md) · [复现步骤](复现步骤.md)",
           "", "固定 K 和随 K 扫描的结果分别记录。团队的 13 形状 MoE–MLP 主表另有比较对象。"]
    (base/"README.md").write_text("\n".join(text)+"\n")


if __name__=="__main__":
    main()
