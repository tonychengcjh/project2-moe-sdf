"""Verify the complete held-out SDF ledger and export equally weighted summaries."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from plot_comparison import SHAPE_NAMES

BUDGETS = (32, 64, 128, 256, 512)
METHODS = ("random", "d2", "poisson", "fps")
KEY = ["shape", "k", "method", "seed"]
METRICS = ["mae", "near_mae", "uniform_mae"]
ASSIGNMENTS = {"before_split": 72, "assigned_local": 94,
               "returned_friend": 87, "taken_over_locally": 7}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    return pd.read_csv(path, dtype={"shape": str}, float_precision="round_trip")


def cells(frame):
    require(not frame.duplicated(KEY).any(), "Duplicate model configuration")
    return set(frame[KEY].itertuples(index=False, name=None))


def write_csv(frame, path):
    temp = path.with_suffix(".csv.tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def write_json(obj, path):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def validate(frame):
    expected = set(itertools.product(SHAPE_NAMES, BUDGETS, METHODS, [42]))
    actual = cells(frame)
    require(actual == expected, f"Missing {len(expected-actual)} cells, unexpected {len(actual-expected)}")
    require((frame.epochs == 100).all(), "Inconsistent epoch budget")
    require(np.isfinite(frame[METRICS]).all().all() and (frame[METRICS] > 0).all().all(),
            "Nonpositive or nonfinite test MAE")
    require(frame.assignment.value_counts().to_dict() == ASSIGNMENTS, "Incomplete assignment accounting")
    require(frame.shape_name.equals(frame["shape"].map(SHAPE_NAMES)), "Shape name mismatch")
    require((frame.training_backend == "mps").all(), "Unexpected training backend")
    require((frame.evaluation_machine == "Apple M4").all(), "Unexpected evaluation hardware")
    expected_chip = np.where(frame.assignment == "returned_friend", "Apple M5", "Apple M4")
    require((frame.training_machine == expected_chip).all(), "Training chip disagrees with assignment")
    expected_sources = np.select(
        [frame.k == 128,
         (frame["shape"] == "100028") & frame.k.isin([64, 256]) & frame.method.isin(["random", "fps"]),
         frame.assignment == "returned_friend"],
        ["phase5", "phase1_reverified", "friend_mps_reverified"], default="budget_sweep")
    require((frame.source == expected_sources).all(), "Training source disagrees with configuration")


def summarize(frame):
    mean = frame.groupby(["k", "method"], as_index=False, sort=False).agg(
        shapes=("shape", "nunique"), **{m: (m, "mean") for m in METRICS})
    order = pd.MultiIndex.from_product([BUDGETS, METHODS], names=["k", "method"])
    mean = mean.set_index(["k", "method"]).loc[order].reset_index()
    rel = []
    for k in BUDGETS:
        budget = frame[frame.k == k]
        for metric in METRICS:
            by_shape = budget.pivot(index="shape", columns="method", values=metric)
            for other in METHODS[:-1]:
                ratio = 100 * (by_shape["fps"] / by_shape[other] - 1)
                rel.append(dict(k=k, metric=metric, baseline=other, shapes=len(by_shape),
                                mean_shape_relative_change_pct=ratio.mean()))
    return mean, pd.DataFrame(rel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.directory
    ledger = root / "final_runs.csv"
    data = read_csv(ledger)
    validate(data)
    means, paired = summarize(data)
    write_csv(means, root / "method_means.csv")
    write_csv(paired, root / "paired_relative_changes.csv")
    result = dict(cells=len(data), shapes=len(SHAPE_NAMES), budgets=BUDGETS, methods=METHODS,
                  seed=42, epochs_per_fit=100,
                  source_counts=data.source.value_counts().to_dict(),
                  assignment_counts=data.assignment.value_counts().to_dict(),
                  training_machine_counts=data.training_machine.value_counts().to_dict(),
                  evaluation_machine_counts=data.evaluation_machine.value_counts().to_dict(),
                  ledger_sha256=hashlib.sha256(ledger.read_bytes()).hexdigest(),
                  averaging="One observation per shape, method, and K. Relative changes average within-shape ratios.")
    write_json(result, root / "checks.json")
    print(f"Verified {len(data)} configurations, {len(means)} method-budget means, {len(paired)} paired changes.")


if __name__ == "__main__":
    main()
