"""Rebuild the 260-fit ledger from the original split and independently accepted results."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from verify import KEY, METRICS, METHODS, SHAPE_NAMES, cells, read_csv, require, validate, write_csv, write_json


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_local_fits(frame, root):
    """Check the new local fits against the saved best checkpoint, history and test values."""
    for item in frame[frame.source == "budget_sweep"].itertuples(index=False):
        folder = root / "fits" / f"{item.shape}_K{item.k}_s{item.seed}_{item.method}"
        rec = json.loads((folder / "metrics.json").read_text())
        hist = json.loads((folder / "history.json").read_text())
        cfg = rec["config"]
        expected = (item.shape, item.k, item.seed, item.method, item.epochs, "mps")
        actual = (rec["shape_id"], cfg["experts"], cfg["seed"], cfg["anchor_sampling"], cfg["epochs"], cfg["device"])
        require(actual == expected and hist["epoch"] == list(range(1, 101)), f"Incorrect protocol in {folder}")
        require(min(hist["val_mae"]) == rec["val_mae"] and hist["best_epoch"] == rec["best_epoch"],
                f"Incorrect best epoch in {folder}")
        require(0 <= rec["reload_max_abs_difference"] < 1e-6, f"Invalid reload comparison in {folder}")
        require(rec["checkpoint_sha256"] == digest(folder / "best.pt"), f"Checkpoint mismatch in {folder}")
        recorded = [rec["test"][key] for key in ("mae", "mae_near", "mae_uniform")]
        observed = [getattr(item, key) for key in METRICS]
        require(np.allclose(recorded, observed, rtol=0, atol=1e-12), f"Metric mismatch in {folder}")


def match_values(reference, actual, message):
    left = reference.set_index(KEY)[METRICS].sort_index()
    right = actual.set_index(KEY).loc[left.index, METRICS]
    require(np.allclose(left, right, rtol=0, atol=1e-12), message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, required=True, help="166-row M4 runs.csv")
    parser.add_argument("--takeover", type=Path, required=True, help="Takeover runs.csv (also lists reused fits)")
    parser.add_argument("--split", type=Path, required=True, help="Directory with the two assignments and frozen snapshot")
    parser.add_argument("--accepted", type=Path, required=True, help="Accepted partial return with verified_formal.csv")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    frozen = read_csv(args.split / "已完成快照.csv")
    local_assignment = read_csv(args.split / "assigned_local.csv")
    friend_assignment = read_csv(args.split / "assigned_friend.csv")
    frozen_keys, local_keys, friend_keys = map(cells, (frozen, local_assignment, friend_assignment))
    require((len(frozen_keys), len(local_keys), len(friend_keys)) == (72, 94, 94) and
            len(frozen_keys | local_keys | friend_keys) == 260, "Original split is not a disjoint 260-fit partition")

    local = read_csv(args.local)
    require(cells(local) == frozen_keys | local_keys, "Original M4 assignment incomplete")
    match_values(frozen, local, "Frozen snapshot changed")
    check_local_fits(local, args.local.parent)
    local["assignment"] = ["before_split" if key in frozen_keys else "assigned_local"
                           for key in local[KEY].itertuples(index=False, name=None)]

    receipt_path = args.accepted / "acceptance.json"
    receipt = json.loads(receipt_path.read_text())
    friend_path = args.accepted / "verified_formal.csv"
    calibration_path = args.accepted / "verified_calibration.csv"
    for path in (friend_path, calibration_path):
        require(digest(path) == receipt["verified_tables_sha256"][path.name], f"Receipt mismatch: {path.name}")
    friend = read_csv(friend_path)
    calibration = read_csv(calibration_path)
    verified = cells(friend)
    require(verified <= friend_keys and len(verified) == receipt["verified_formal"] == 87, "Missing accepted fits")
    require(cells(calibration) == cells(read_csv(args.split / "calibration.csv")) and
            len(calibration) == receipt["verified_calibration"] == 1 and
            (calibration["mode"] == "calibration").all(), "Unexpected calibration data")
    require((friend["mode"] == "formal").all(), "Calibration mixed with formal results")
    for column in ("max_test_delta", "validation_delta"):
        require(np.isfinite(friend[column]).all() and (friend[column].abs() <= 1e-6).all(), "Re-evaluation mismatch")
    friend["assignment"] = "returned_friend"

    take_ledger = read_csv(args.takeover)
    take_reuse = take_ledger[take_ledger.source != "budget_sweep"]
    local_reuse = local[local.source != "budget_sweep"]
    require(cells(take_reuse) == cells(local_reuse), "Unexpected historical rows in takeover ledger")
    match_values(take_reuse, local, "Historical metrics changed between local batches")
    take = take_ledger[take_ledger.source == "budget_sweep"].copy()
    require(cells(take) == friend_keys - verified and len(take) == 7, "Takeover does not cover remaining assignments")
    check_local_fits(take, args.takeover.parent)
    take["assignment"] = "taken_over_locally"

    for frame in (local, take):
        frame["training_machine"] = "Apple M4"
        frame["training_backend"] = "mps"
        frame["evaluation_machine"] = "Apple M4"
    fields = KEY + ["epochs", "source", "assignment", "training_machine",
                    "training_backend", "evaluation_machine"] + METRICS
    data = pd.concat([frame[fields] for frame in (local, friend, take)], ignore_index=True)
    data.insert(1, "shape_name", data["shape"].map(SHAPE_NAMES))
    validate(data)
    shape_order = {shape: rank for rank, shape in enumerate(SHAPE_NAMES)}
    method_order = {m: rank for rank, m in enumerate(METHODS)}
    data = (data.assign(shape_rank=data["shape"].map(shape_order), method_rank=data.method.map(method_order))
            .sort_values(["shape_rank", "k", "method_rank"]).drop(columns=["shape_rank", "method_rank"]))
    write_csv(data, args.out / "final_runs.csv")
    write_json(dict(formal_fits=len(data), calibration_rows_excluded=len(calibration),
                    local_ledger_sha256=digest(args.local), takeover_ledger_sha256=digest(args.takeover),
                    accepted_formal_sha256=digest(friend_path), accepted_calibration_sha256=digest(calibration_path),
                    acceptance_receipt_sha256=digest(receipt_path),
                    local_calibration_mae=calibration.iloc[0]["local_training_reference_mae"],
                    friend_calibration_mae=calibration.iloc[0]["mae"],
                    independent_training_relative_change_pct=calibration.iloc[0]["independent_training_relative_change_pct"],
                    friend_max_same_weight_test_delta=float(friend.max_test_delta.max()),
                    friend_max_same_weight_val_delta=float(friend.validation_delta.abs().max())),
               args.out / "merge_receipt.json")
    print("Merged 166 original local fits, 87 accepted fits and 7 local takeovers; calibration is separate.")


if __name__ == "__main__":
    main()
