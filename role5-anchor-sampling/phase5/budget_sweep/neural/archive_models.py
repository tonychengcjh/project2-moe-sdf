"""Package or verify a complete published MoE-SDF sampler sweep using its run ledger."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import re
import tempfile
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import torch


BUDGETS = (32, 64, 128, 256, 512)
STUDIES = {
    "original": ("fps", "random", "d2", "poisson"),
    "extension": ("kmedoids", "curvature", "dpp"),
}
FILES = {"best.pt": "checkpoint_sha256", "history.json": "history_sha256", "metrics.json": "metrics_sha256"}
METRICS = {"mae": "mae", "near_mae": "mae_near", "uniform_mae": "mae_uniform"}
TOL = 1e-6


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_ledger(path, methods):
    rows = csv_rows(path)
    shapes = {row["shape"] for row in rows}
    require(len(shapes) == 13 and all(re.fullmatch(r"[a-z0-9]+", shape) for shape in shapes), "Expected 13 shape identifiers")
    ledger = {}
    for row in rows:
        key = (row["shape"], int(row["k"]), row["method"])
        require(key not in ledger and (int(row["seed"]), int(row["epochs"])) == (42, 100), f"Invalid or duplicate {key}")
        ledger[key] = row
    require(set(ledger) == set(itertools.product(shapes, BUDGETS, methods)), "Incomplete shape, budget and method grid")
    return ledger


def paths(key):
    shape, k, method = key
    return f"models_K{k}.zip", f"{shape}_K{k}_s42_{method}"


def verify_fit(key, row, files):
    shape, k, method = key
    state = torch.load(io.BytesIO(files["best.pt"]), weights_only=True, map_location="cpu")
    rec = json.loads(files["metrics.json"])
    hist = json.loads(files["history.json"])
    cfg = rec["config"]
    require((str(rec["shape_id"]), cfg["experts"], cfg["anchor_sampling"]) == key, f"Different fit: {key}")
    require((cfg["seed"], cfg["epochs"], cfg["device"], cfg["distance_modulation"]) == (42, 100, "mps", True), f"Config: {key}")
    require(state["dataset_version"] == rec["dataset_version"] and state["config"] == cfg, f"Checkpoint metadata: {key}")
    require(hist["epoch"] == list(range(1, 101)), f"Missing epochs: {key}")
    for name in ("train_loss", "val_mae", "val_mse", "seconds"):
        series = hist[name]
        require(len(series) == 100 and all(math.isfinite(x) and x >= 0 for x in series), f"History {key} {name}")
    score = min(hist["val_mae"])
    epoch = hist["val_mae"].index(score) + 1
    require(epoch == rec["best_epoch"] == hist["best_epoch"] == state["epoch"], f"Best epoch: {key}")
    require(score == rec["val_mae"] == hist["best_val_mae"] == state["val_mae"], f"Validation score: {key}")
    weights = state["model_state"]
    require(weights["anchors"].shape == weights["normals"].shape == (k, 3), f"Anchor count: {key}")
    require(all(torch.isfinite(tensor).all().item() for tensor in weights.values()), f"Nonfinite weights: {key}")
    for column, field in METRICS.items():
        require(abs(float(row[column]) - rec["test"][field]) <= TOL, f"Ledger discrepancy: {key}, {column}")
    sums = {column: digest(files[name]) for name, column in FILES.items()}
    for column in ("checkpoint_sha256", "history_sha256"):
        if rec.get(column):
            require(rec[column] == sums[column], f"Recorded hash mismatch: {key}, {column}")
    if row.get("checkpoint_sha256"):
        require(row["checkpoint_sha256"] == sums["checkpoint_sha256"], f"Ledger weight hash: {key}")
    archive, folder = paths(key)
    return dict(shape=shape, k=k, method=method, seed=42, epochs=100, archive=archive,
                member_prefix=folder, best_epoch=epoch, **sums)


def put(z, name, data):
    info = ZipInfo(name, date_time=(2000, 1, 1, 0, 0, 0))
    info.compress_type = ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    z.writestr(info, data)


def verify(folder, ledger):
    sums = json.loads((folder / "checksums.json").read_text())
    filenames = {"index.csv"} | {f"models_K{k}.zip" for k in BUDGETS}
    require(set(sums) == filenames, "Archive checksum list differs")
    require(all(digest((folder / name).read_bytes()) == hexdigest for name, hexdigest in sums.items()), "Archive checksum mismatch")
    index = csv_rows(folder / "index.csv")
    indexed = {(r["shape"], int(r["k"]), r["method"]): r for r in index}
    require(len(index) == len(indexed) == len(ledger) and indexed.keys() == ledger.keys(), "Archive index differs")
    for k in BUDGETS:
        keys = sorted(key for key in ledger if key[1] == k)
        expected = {paths(key)[1] + "/" + name for key in keys for name in FILES}
        with ZipFile(folder / f"models_K{k}.zip") as z:
            require(len(z.namelist()) == len(expected) and set(z.namelist()) == expected, f"Unexpected members in K={k}")
            for key in keys:
                prefix = paths(key)[1]
                contents = {name: z.read(prefix + "/" + name) for name in FILES}
                fresh = verify_fit(key, ledger[key], contents)
                require(indexed[key] == {c: str(v) for c, v in fresh.items()}, f"Index differs for {key}")
        print(f"K={k}: verified {len(keys)} complete fits", flush=True)


def pack(folder, ledger, fit_roots):
    require(bool(fit_roots), "Supply --fits directories containing the source fit folders")
    require(not folder.exists() or not any(folder.iterdir()), f"Destination already contains a model release: {folder}")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp) / "models"
        stage.mkdir()
        records = []
        with ExitStack() as stack:
            zips = {k: stack.enter_context(ZipFile(stage / f"models_K{k}.zip", "w")) for k in BUDGETS}
            for key in sorted(ledger):
                prefix = paths(key)[1]
                candidates = [root / prefix for root in fit_roots if (root / prefix / "metrics.json").is_file()]
                require(len(candidates) == 1, f"Expected exactly one authoritative fit for {key}, found {candidates}")
                contents = {name: (candidates[0] / name).read_bytes() for name in FILES}
                records.append(verify_fit(key, ledger[key], contents))
                for name, data in contents.items():
                    put(zips[key[1]], prefix + "/" + name, data)
        with (stage / "index.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        checks = {f.name: digest(f.read_bytes()) for f in sorted(stage.iterdir())}
        (stage / "checksums.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
        verify(stage, ledger)
        stage.replace(folder)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("pack", "verify"))
    p.add_argument("--runs", type=Path, default=Path(__file__).with_name("final_runs.csv"))
    p.add_argument("--models", type=Path, default=Path(__file__).with_name("models"))
    p.add_argument("--fits", type=Path, nargs="+", help="Training roots for pack; never include calibration fits")
    p.add_argument("--study", choices=STUDIES, default="original", help="Required method set in the run ledger")
    args = p.parse_args()
    ledger = load_ledger(args.runs, STUDIES[args.study])
    if args.command == "verify":
        verify(args.models, ledger)
    else:
        pack(args.models, ledger, args.fits)


if __name__ == "__main__":
    main()
