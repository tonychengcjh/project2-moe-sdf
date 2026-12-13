"""Plot trained SDF error against K and prepare the accompanying report text."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from verify import BUDGETS, METHODS, SHAPE_NAMES, read_csv, summarize, validate


STYLE = {
    "random": ("Uniform random", "#686868", "o", "--"),
    "d2": ("k-means++ D²", "#A55E13", "^", "-."),
    "poisson": ("Poisson-disk sampling", "#3566A3", "s", ":"),
    "fps": ("FPS", "#15755D", "D", "-"),
}


def plot_means(means, folder):
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(5.75, 3.55))
    for method, (label, color, marker, line) in STYLE.items():
        score = means.xs(method, level="method").loc[list(BUDGETS), "mae"]
        ax.plot(BUDGETS, 1000 * score, label=label, color=color, marker=marker, linestyle=line,
                linewidth=1.85 if method == "fps" else 1.45, markersize=4.2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(BUDGETS, [str(k) for k in BUDGETS])
    ax.set_xlabel("Number of anchors (K)")
    ax.set_ylabel("Mean test MAE (×10⁻³)")
    ax.set_title("Trained SDF error across 13 shapes", loc="left", pad=8, fontweight="bold")
    ax.grid(axis="y", linewidth=.5, alpha=.32)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.3, loc="upper right", ncol=2, columnspacing=.9)
    ax.margins(x=.045, y=.12)
    fig.tight_layout()
    fig.savefig(folder / "trained_sdf_by_k.pdf", metadata={"Creator": "Role 5 anchor sampling study",
                                                          "CreationDate": None})
    fig.savefig(folder / "trained_sdf_by_k.png", dpi=180)
    plt.close(fig)


def coverage_pairs(shape_geometry, geometry):
    ids = shape_geometry["shape"].str.extract(r"^(?:thingi10k|shapenet)_([a-f0-9]+)_seed42_[a-f0-9]+$", expand=False)
    if ids.isna().any() or set(ids) != set(SHAPE_NAMES):
        raise ValueError("Geometric shape IDs do not match Table 1")
    pairs = (shape_geometry.assign(shape_id=ids)
             .pivot(index=["k", "shape_id"], columns="method", values="probe_max"))
    if (len(pairs) != len(SHAPE_NAMES) * len(BUDGETS) or pairs.isna().any().any() or
            set(pairs.columns) != set(METHODS) or set(pairs.index.get_level_values("k")) != set(BUDGETS)):
        raise ValueError("Incomplete shape-level covering radii")
    for k in BUDGETS:
        averaged = pairs.loc[k, list(METHODS)].mean()
        if not np.allclose(averaged, geometry.loc[k, list(METHODS)], rtol=0, atol=1e-12):
            raise ValueError(f"Coverage summary disagrees with shape means at K={k}")
    counts = (pairs["fps"] < pairs["random"]).groupby(level="k").sum()
    return counts


def report(data, means, relative, geometry, shape_geometry, receipt, out):
    rel = relative[relative.metric == "mae"].pivot(
        index="k", columns="baseline", values="mean_shape_relative_change_pct")
    references = METHODS[:-1]
    endpoint_change = [100 * (means.loc[(512, m), "mae"] / means.loc[(32, m), "mae"] - 1) for m in METHODS]
    monotone = all(np.all(np.diff(means.xs(m, level="method").loc[list(BUDGETS), "mae"]) < 0) for m in METHODS)
    trend = ("四种方法的平均测试 MAE 都随这五个 K 逐档下降。" if monotone else
             "各方法在五档预算上的均值见下表。")
    chip_mix = data.groupby(["shape", "k"]).training_machine.nunique()
    three = data[(data["shape"] == "100028") & (data.k == 128)].set_index("method")
    block = [100 * (three.loc["fps", "mae"] / three.loc[m, "mae"] - 1) for m in references]
    geom = geometry.pivot(index="k", columns="method", values="probe_max")
    # Published coverage changes are explicitly ratios of the reported average radii.
    geom_ratio = [100 * (1 - geom.loc[128, "fps"] / geom.loc[128, m]) for m in references]
    geo_range = [100 * (1 - geom.loc[k, "fps"] / geom.loc[k, "random"]) for k in BUDGETS]
    pair_counts = coverage_pairs(shape_geometry, geom)
    if not (pair_counts == len(SHAPE_NAMES)).all():
        raise ValueError("The shape-wise comparison against random changed; review the coverage text")
    nearest = geom.idxmin(axis=1)
    if list(nearest.loc[list(BUDGETS)]) != ["poisson", "fps", "fps", "fps", "fps"]:
        raise ValueError("Geometric rank in the source table changed; review the coverage text")
    stats = [f"{rel.loc[128, m]:+.1f}%" for m in references]
    lines = [
        "# 完整 MoE 的 SDF 测试误差随锚点数的变化", "",
        f"**{trend}** K 从 32 增至 512，按各方法自身的 13 个形状平均 MAE 计算，误差降幅为 "
        f"{-max(endpoint_change):.1f}%–{-min(endpoint_change):.1f}%。同一 K 下，单个训练种子不足以确定四种采样方法的总体精度排名。",
        "",
        "## 训练后的测试 MAE", "",
        "每个形状对均值的权重相同。表中单位为 $10^{-3}$，数值越小越好。"
        "每项固定种子 42、训练 100 轮，使用验证集 MAE 最低的检查点在独立测试查询上评估。", "",
        "|K|" + "|".join(STYLE[m][0] for m in METHODS) + "|",
        "|---:|---:|---:|---:|---:|",
    ]
    for k in BUDGETS:
        lines.append(f"|{k}|" + "|".join(f"{1000*means.loc[(k,m),'mae']:.4f}" for m in METHODS) + "|")
    lines += [
        "", "下表按报告表 1 的口径计算。先对每个形状计算 $100(\\mathrm{MAE}_{FPS}/\\mathrm{MAE}_{对照}-1)$，再对 13 个结果取等权均值。负数表示 FPS 误差较低。", "",
        "|K|相对随机|相对 D²|相对 Poisson-disk sampling|", "|---:|---:|---:|---:|",
    ]
    for k in BUDGETS:
        lines.append(f"|{k}|" + "|".join(f"{rel.loc[k,m]:+.1f}%" for m in references) + "|")
    lines += [
        "", f"K=128 时，Three blocks 上 FPS 的测试 MAE 相对随机、D² 和 Poisson-disk sampling 分别高 "
        f"{block[0]:.1f}%、{block[1]:.1f}% 和 {block[2]:.1f}%。团队以前在该形状上的 3 种子 × 3 档 K 对照中，9 组配对均由随机法取得更低的 MAE。",
        "", "## 几何覆盖", "",
        f"几何实验每个形状用 30 个采样种子，以 16,384 个独立表面探针到最近锚点的最大距离衡量最坏空隙。"
        f"每档 K 的 13 个形状，FPS 的种子平均半径都小于随机，共 {int(pair_counts.sum())}/65 个形状与预算配对。"
        f"在五档 K 上，FPS 相较均匀随机使这个半径的跨形状均值缩小 {min(geo_range):.1f}%–{max(geo_range):.1f}%。"
        f"K=64、128、256、512 时，FPS 的平均半径在四种方法中最低。K=32 时 Poisson-disk sampling 略低"
        f"（{geom.loc[32,'poisson']:.4f}，FPS 为 {geom.loc[32,'fps']:.4f}）。"
        f"在主比较 K=128，FPS 相对随机、D² 和 Poisson-disk sampling 的平均半径分别缩小 "
        f"{geom_ratio[0]:.1f}%、{geom_ratio[1]:.1f}% 和 {geom_ratio[2]:.1f}%。[几何曲线及统计](../README.md)",
        "", "## 设备与重复性", "",
        f"260 项正式配置中，Apple M4 训练 173 项，Apple M5 训练 87 项，测试误差统一在 M4 上核对。"
        f"65 组形状与 K 的组合中有 {int((chip_mix>1).sum())} 组的四种方法跨两台机器训练。"
        f"两台机器分别训练同一校准项（Three blocks、K=32、FPS），测试 MAE 为 "
        f"{receipt['local_calibration_mae']:.9f}（M4）与 {receipt['friend_calibration_mae']:.9f}（M5）。"
        f"校准记录单列。M5 返回权重的各项测试指标在 M4 上复算，最大绝对差为 {receipt['friend_max_same_weight_test_delta']:.3g}。"
        "一个校准配置只能检验该配置的复现。固定训练种子的曲线无法估计跨种子波动，运行时间也受设备和机器负载影响。",
        "", "## Report text", "",
        f"Across the 13 objects, increasing the anchor budget from 32 to 512 reduced mean held-out SDF MAE "
        f"by {-max(endpoint_change):.1f}%–{-min(endpoint_change):.1f}% across the four samplers. "
        f"At K=128 the mean within-object changes in trained test MAE for FPS were {stats[0]}, {stats[1]} and {stats[2]} "
        "relative to uniform random, D² and Poisson-disk sampling. A single training seed does not resolve an overall accuracy ranking. "
        f"On Three blocks, FPS increased test MAE by {min(block):.1f}%–{max(block):.1f}% at K=128. "
        "FPS produced a smaller seed-averaged maximum probe distance than uniform random on all 65 shape-budget pairs "
        "and had the smallest mean radius of the four methods at K=64, 128, 256 and 512. Poisson-disk sampling had the smallest mean radius at K=32.",
        "", "**Figure caption.** Held-out SDF MAE versus anchor count for four samplers. Each point is the unweighted mean over the 13 objects in Table 1. "
        "Models used seed 42, 100 training epochs and the lowest-validation-MAE checkpoint. The five budgets use the same train, validation and test splits per object.",
        "", "[报告用曲线（PDF）](trained_sdf_by_k.pdf) · [PNG 预览](trained_sdf_by_k.png) · "
        "[260 项训练记录](final_runs.csv) · [20 组整体与分区均值](method_means.csv) · [45 项按形状配对的变化](paired_relative_changes.csv) · "
        "[合并来源及校准核验](merge_receipt.json)", ""]
    (out / "results.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    data = read_csv(args.dir / "final_runs.csv")
    validate(data)
    means, relative = summarize(data)
    means = means.set_index(["k", "method"])
    receipt = json.loads((args.dir / "merge_receipt.json").read_text())
    geometry = read_csv(args.dir.parent / "summary.csv")
    plot_means(means, args.dir)
    shape_geometry = read_csv(args.dir.parent / "shape_means.csv")
    report(data, means, relative, geometry, shape_geometry, receipt, args.dir)


if __name__ == "__main__":
    main()
