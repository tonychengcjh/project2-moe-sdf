"""Independently recompute descriptive method rankings. Run beside release_checks.json."""
import csv
import itertools
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean


ROOT = Path(__file__).resolve().parent
KS = (32, 64, 128, 256, 512)
METHODS = ("fps", "random", "poisson", "d2", "kmedoids", "curvature", "dpp")
METRICS = ("probe_max", "plane_test_mae", "mae", "near_mae", "uniform_mae", "mse")
NAMES = {"fps": "FPS", "random":"均匀随机", "poisson":"泊松圆盘", "d2":"D²",
         "kmedoids":"k-medoids", "curvature":"曲率加权", "dpp":"空间分块投影 k-DPP"}

def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))

def cells(path, metrics, seeds, trained=False):
    values = defaultdict(dict)
    for row in read_rows(path):
        key = (row["shape"], int(row["k"]), row["method"])
        seed = int(row["seed"])
        if seed in values[key] or (trained and int(row["epochs"]) != 100):
            raise ValueError(f"Invalid protocol or duplicate {key} seed {seed}")
        observed = tuple(float(row[m]) for m in metrics)
        if not all(math.isfinite(value) and value > 0 for value in observed):
            raise ValueError(f"Invalid result for {key}")
        values[key][seed] = observed
    shapes = sorted({s for s, _, _ in values})
    if len(shapes) != 13 or set(values) != set(itertools.product(shapes, KS, METHODS)):
        raise ValueError("Incomplete comparison grid")
    means = {}
    for key, replicates in values.items():
        if set(replicates) != set(seeds):
            raise ValueError(f"Wrong seeds: {key}")
        means[key] = dict(zip(metrics, map(fmean, zip(*replicates.values()))))
    return shapes, means

def verified_average(path, shapes, grid, metrics):
    published = {(int(row["k"]), row["method"]):row for row in read_rows(path)}
    if set(published) != set(itertools.product(KS, METHODS)):
        raise ValueError("Published table is incomplete")
    result = {}
    for (k, method), source in published.items():
        for metric in metrics:
            mean = fmean(grid[(s,k,method)][metric] for s in shapes)
            # Published plane error includes float32 averages. Recompute in double
            # precision and allow one float32 relative rounding unit for this field.
            tolerance = 1.2e-7 if metric == "plane_test_mae" else 1e-12
            if not math.isclose(mean, float(source[metric]), abs_tol=1e-13, rel_tol=tolerance):
                raise ValueError(f"Source mismatch: {k} {method} {metric}")
            result[(k,method,metric)] = mean
    return result

def run():
    geometry = ROOT/"geometry/observations.csv"
    neural = ROOT/"neural/final_runs.csv"
    ids, geo = cells(geometry, METRICS[:2], range(100,130))
    shapes, fits = cells(neural, METRICS[2:], (42,), trained=True)
    means = verified_average(ROOT/"geometry/summary.csv", ids, geo, METRICS[:2])
    means.update(verified_average(ROOT/"neural/method_means.csv", shapes, fits, METRICS[2:]))
    rows = []
    for k, metric in itertools.product(KS, METRICS):
        scores = {m:means[(k,m,metric)] for m in METHODS}
        ordered = sorted(scores, key=scores.get)
        best = [m for m in ordered if scores[m] == scores[ordered[0]]]
        rows.append(dict(k=k,metric=metric,best="|".join(best),best_mean=min(scores.values()),
                         fps_mean=scores["fps"],fps_rank=1+sum(v<scores["fps"] for v in scores.values()),
                         random_mean=scores["random"],fps_gap_to_best_pct=100*(scores["fps"]/min(scores.values())-1)))
    report = ROOT/"fps_ranks.csv"
    with report.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lookup = {(row["k"],row["metric"]):row for row in rows}
    beats_random = sum(geo[(s,k,"fps")]["probe_max"] < geo[(s,k,"random")]["probe_max"] for s,k in itertools.product(ids,KS))
    doc = ["# FPS 的结论核验", "",
           f"比较七种采样方法，每个形状等权。FPS 在 {beats_random}/65 个形状与 K 的组合上取得比均匀随机更小的平均最大空隙。"
           "每格几何结果来自 30 个配对的采样种子。下表的训练精度是对 13 个形状的测试 MAE 取算术平均，五档 K 分别比较。", "",
           "| K | 平均最大空隙最小 | 学习前切平面 MAE 最小 | 平均训练后测试 MAE 最小 | FPS 的测试 MAE 名次 | FPS 测试 MAE | 最小测试 MAE |",
           "|---:|---|---|---|---:|---:|---:|"]
    for k in KS:
        cov, plane, trained = [lookup[(k,m)] for m in ("probe_max","plane_test_mae","mae")]
        def names(best):
            return "、".join(NAMES[m] for m in best.split("|"))
        doc.append(f'| {k} | {names(cov["best"])} | {names(plane["best"])} | {names(trained["best"])} | {trained["fps_rank"]} / 7 | {trained["fps_mean"]:.6f} | {trained["best_mean"]:.6f} |')
    doc += ["", "训练后每格只有种子 42。这些名次描述本次观测；它们不能证明训练随机性下存在稳定排序。最大空隙检验最差覆盖位置，测试 MAE 衡量留出查询点的平均距离误差，两者针对不同目标。",
            "", "其他指标见 [逐预算核验表](fps_ranks.csv)，含近表面、均匀区域与整体 MSE。这里的绝对均值排名与报告中对每个形状先计算相对变化、再等权平均的百分比分别计算。", ""]
    (ROOT/"fps_conclusion.md").write_text("\n".join(doc))
    print("Verified source and summary ranks for 30 method comparisons across five budgets.")

if __name__ == "__main__":
    run()
