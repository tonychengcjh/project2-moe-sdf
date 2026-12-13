"""Build the complete-network SDF error versus budget figure and report table."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

BUDGETS = [32, 64, 128, 256, 512]
METHODS = {
    "random": ("Uniform random", "#545454", "o", "--"),
    "d2": ("k-means++ D²", "#995909", "s", "-."),
    "poisson": ("Poisson-disk sampling", "#6a4c93", "^", ":"),
    "fps": ("FPS", "#006676", "D", "-"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=Path(__file__).parent)
    folder = parser.parse_args().dir
    data = pd.read_csv(folder/"runs.csv", dtype={"shape":str})
    cols = ["shape","k","method"]
    assert not data.duplicated(cols).any() and len(data)==260
    assert set(data["k"])==set(BUDGETS) and set(data.method)==set(METHODS)
    assert data["shape"].nunique()==13 and (data.groupby(["k","method"]).size()==13).all()
    assert (data.epochs==100).all() and (data.seed==42).all()
    assert np.isfinite(data[["mae","near_mae","uniform_mae"]]).all().all()
    mean = data.groupby(["k","method"])[["mae","near_mae","uniform_mae"]].mean()
    mean.to_csv(folder/"shape_weighted_means.csv")
    relative=[]
    for k in BUDGETS:
        paired=data[data.k==k].pivot(index="shape",columns="method",values="mae")
        for name in METHODS:
            if name!="fps":
                relative.append(dict(k=k,comparator=name,mean_within_shape_pct=100*(paired.fps/paired[name]-1).mean()))
    pd.DataFrame(relative).to_csv(folder/"table1_relative_changes.csv",index=False)
    fig, ax=plt.subplots(figsize=(6.1,3.9), constrained_layout=True)
    for key,(name,color,marker,line) in METHODS.items():
        score=mean.xs(key,level="method").loc[BUDGETS,"mae"].to_numpy()
        ax.plot(BUDGETS,1000*score,label=name,color=color,marker=marker,linestyle=line,
                linewidth=2.1 if key=="fps" else 1.6,markersize=4.5)
    ax.set_xscale("log",base=2)
    ax.set_xticks(BUDGETS,[str(x) for x in BUDGETS])
    ax.set_xlabel("Number of anchors (K)")
    ax.set_ylabel("Mean test MAE (×10⁻³)")
    ax.set_title("Trained SDF error across 13 objects",loc="left",pad=9)
    ax.grid(axis="y",alpha=.22)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(frameon=False,ncol=2,fontsize=8.5)
    fig.savefig(folder/"trained_sdf_by_k.pdf")
    plt.close(fig)
    lines=["# 完整 MoE 的 SDF 测试误差与锚点预算","",
           "每个点是 13 个形状的等权平均测试 MAE；每个形状以种子 42 训练 100 轮，按最低验证 MAE 选择权重。五种预算和四种方法使用相同的数据划分与训练配置。曲线描述这次单种子实验的预算趋势；跨训练种子的变异未被估计。","",
           "|K|"+"|".join(v[0] for v in METHODS.values())+"|","|---:|---:|---:|---:|---:|"]
    for k in BUDGETS:
        lines.append("|"+str(k)+"|"+"|".join(f"{mean.loc[(k,m),'mae']:.6f}" for m in METHODS)+"|")
    lines+=["","[完整网络误差曲线](trained_sdf_by_k.pdf) · [260 项记录](runs.csv) · [分区误差](shape_weighted_means.csv) · [按表 1 口径的相对变化](table1_relative_changes.csv)","",
            "Suggested caption: “Held-out SDF MAE versus the number of anchors, averaged equally across the 13 objects in Table 1. Each of the four samplers uses the same candidates and training split. Each model was trained for 100 epochs at seed 42 and evaluated at its lowest-validation-MAE checkpoint.”"]
    (folder/"results.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
