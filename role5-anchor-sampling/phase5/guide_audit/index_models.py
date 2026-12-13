"""Verify both checkpoint releases and map every report cell to its three archived files."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "budget_sweep/neural"))
from archive_models import BUDGETS, STUDIES, csv_rows, load_ledger, verify


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(row):
    return row["shape"], int(row["k"]), row["method"]


def check_table(name, source_rows, merged):
    if len(set(source_rows)) != len(source_rows):
        raise ValueError(f"Duplicate keys in {name}")
    for key, source in source_rows.items():
        target = merged[key]
        for metric in ("mae", "near_mae", "uniform_mae"):
            if abs(float(source[metric])-float(target[metric])) > 1e-6:
                raise ValueError(f"{name}: {key} differs from the merged ledger on {metric}")


def atomic_csv(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=HERE)
    args = p.parse_args()
    directory = args.directory.resolve()
    methods = STUDIES["original"] + STUDIES["extension"]
    merged_path = directory / "neural/final_runs.csv"
    merged = load_ledger(merged_path, methods)
    catalog = {}
    by_study = {}
    model_hashes = {}
    for name, relative, ledger_file in (
        ("original", Path("../budget_sweep/neural"), "final_runs.csv"),
        ("extension", Path("extension_training"), "verified_runs.csv"),
    ):
        experiment = directory / relative
        model_dir = experiment / "models"
        rows = load_ledger(experiment / ledger_file, STUDIES[name])
        verify(model_dir, rows)
        check_table(name, rows, merged)
        by_study[name] = len(rows)
        model_hashes[name] = json.loads((model_dir / "checksums.json").read_text())
        for row in csv_rows(model_dir / "index.csv"):
            key = identity(row)
            if key in catalog:
                raise ValueError(f"Duplicate archived configuration {key}")
            catalog[key] = {**row, "archive": (relative / "models" / row["archive"]).as_posix()}
    if catalog.keys() != merged.keys() or len(merged) != 455:
        raise ValueError("Both archives must cover exactly the 455 report cells")
    index = directory / "model_index.csv"
    atomic_csv(index, [catalog[key] for key in sorted(catalog)])
    checks = dict(shapes=len({x[0] for x in merged}), budgets=BUDGETS, methods=methods, seed=42,
                  epochs_per_fit=100, formal_cells=len(merged), counts=by_study,
                  additional_calibration_excluded=1, ledger_sha256=sha(merged_path),
                  index_sha256=sha(index), models_sha256=model_hashes)
    out = directory / "release_checks.json"
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(checks, indent=2)+"\n", encoding="utf-8")
    tmp.replace(out)
    print(f"Verified {len(merged)} matched formal models in ten archives.")


if __name__ == "__main__":
    main()
