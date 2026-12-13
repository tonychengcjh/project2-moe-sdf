"""Combine the audited phase-4 seed-42 fits with the additional methods by shape."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = ["fps", "random", "poisson", "d2"]
METRICS = ["mae", "near_mae", "uniform_mae"]


def load_runs(historical, fits):
    with historical.open() as handle:
        past = list(csv.DictReader(handle))
    rows = []
    for rec in past:
        if (
            int(rec["seed"]) != 42
            or int(rec["k"]) != 128
            or rec["method"] not in ("random", "fps")
        ):
            raise ValueError("Historical source does not match the paired protocol")
        rows.append(
            dict(
                shape=rec["shape"],
                method=rec["method"],
                cohort="Thingi10K",
                source="archived_seed42",
                seed=42,
                k=128,
                epochs=100,
                **{key: float(rec[key]) for key in METRICS},
                best_epoch=int(rec["best_epoch"]),
                val_mae=float(rec["val_mae"]),
                sigma_init=float(rec["sigma_init"]),
            )
        )
    if len(rows) != 22 or len({r["shape"] for r in rows}) != 11:
        raise ValueError(
            "Expected the 22 already-audited fits across the original eleven shapes"
        )
    for root in fits:
        for path in sorted(root.glob("*/metrics.json")):
            rec = json.loads(path.read_text())
            cfg = rec["config"]
            if (
                cfg["seed"],
                cfg["experts"],
                cfg["epochs"],
                cfg["distance_modulation"],
            ) != (42, 128, 100, True):
                raise ValueError(f"Fit differs from protocol: {path}")
            if rec["reload_max_abs_difference"] >= 1e-6:
                raise ValueError(f"Checkpoint verification failed: {path}")
            hist = json.loads(path.with_name("history.json").read_text())
            if len(hist["epoch"]) != 100 or hist["best_epoch"] != rec["best_epoch"]:
                raise ValueError(f"Missing epochs or different selected epoch: {path}")
            cohort = (
                "Thingi10K"
                if rec["dataset_version"].startswith("thingi10k_")
                else "ShapeNet"
            )
            rows.append(
                dict(
                    shape=rec["shape_id"],
                    method=cfg["anchor_sampling"],
                    cohort=cohort,
                    source="new_fit",
                    seed=42,
                    k=128,
                    epochs=100,
                    mae=rec["test"]["mae"],
                    near_mae=rec["test"]["mae_near"],
                    uniform_mae=rec["test"]["mae_uniform"],
                    best_epoch=rec["best_epoch"],
                    val_mae=rec["val_mae"],
                    sigma_init=rec["sigma_init"],
                )
            )
    frame = pd.DataFrame(rows).sort_values(["cohort", "shape", "method"])
    if (
        frame.duplicated(["shape", "method"]).any()
        or not np.isfinite(frame[METRICS]).all().all()
    ):
        raise ValueError("Duplicated observations or nonfinite metrics")
    counts = frame.groupby("shape")["method"].agg(set)
    if not all(s == set(METHODS) for s in counts):
        raise ValueError(f"Incomplete four-method groups: {counts.to_dict()}")
    return frame


def summarize(frame, out):
    frame.to_csv(out / "runs.csv", index=False)
    comparisons, ranks = [], []
    cohorts = [("all", frame)]
    if frame.cohort.nunique() > 1:
        cohorts.extend(frame.groupby("cohort"))
    for cohort, part in cohorts:
        for metric in METRICS:
            scores = part.pivot(index="shape", columns="method", values=metric)[METHODS]
            minima = scores.min(axis=1)
            for method in METHODS:
                ranks.append(
                    dict(
                        cohort=cohort,
                        metric=metric,
                        method=method,
                        shape_count=len(scores),
                        mean_error=scores[method].mean(),
                        best_or_tied_best=int((scores[method] == minima).sum()),
                        mean_rank=scores.rank(axis=1, method="average")[method].mean(),
                    )
                )
            fps = scores.fps
            for baseline in METHODS[1:]:
                other = scores[baseline]
                comparisons.append(
                    dict(
                        cohort=cohort,
                        metric=metric,
                        baseline=baseline,
                        shapes=len(fps),
                        mean_fps=fps.mean(),
                        mean_baseline=other.mean(),
                        fps_mean_reduction_pct=100 * (1 - fps.mean() / other.mean()),
                        relative_reduction_median_pct=100 * (1 - fps / other).median(),
                        fps_wins=int((fps < other).sum()),
                        ties=int((fps == other).sum()),
                        fps_losses=int((fps > other).sum()),
                    )
                )
    summary = pd.DataFrame(comparisons)
    summary.to_csv(out / "fps_comparisons.csv", index=False)
    pd.DataFrame(ranks).to_csv(out / "method_ranks.csv", index=False)
    print(summary[summary.metric == "mae"].to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--fits", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frame = load_runs(args.historical, args.fits)
    args.out.mkdir(parents=True, exist_ok=True)
    summarize(frame, args.out)


if __name__ == "__main__":
    main()
