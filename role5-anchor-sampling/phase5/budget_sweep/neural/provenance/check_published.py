"""Replay the released checkpoints on Apple MPS, using the appropriate verifier for each source."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import torch
from verify_local import SAMPLER, SOURCE, key, verify_cell
from verify_return import LIMIT, TOL, load_input, require, rows, sha, write_csv


def local_replay(root, processed, models, out):
    receipt = json.loads((root/"receipts/local_validation.json").read_text())
    ledger = root/"receipts/verified_local.csv"
    require(sha(ledger) == receipt["table_sha256"] and sha(root/"verify_local.py") == receipt["verification_script_sha256"],
            "Local reference table or verification source differs")
    original = root/"source/team_source"
    require(all(sha(original/name) == expected for name, expected in SOURCE.items()) and
            sha(root/"source/phase5/samplers.py") == SAMPLER, "Original training source differs")
    sys.path[:0] = [str(original), str(root/"source/phase5")]
    from src import train
    from src.models import MoESDF
    from src.run_sweep import MOE_BASE
    from samplers import select_indices

    torch.set_num_threads(4)
    dependencies = train, MOE_BASE, MoESDF, select_indices, train.predict
    records = rows(ledger)
    assigned = [key(r) for f in ("completed_at_split.csv", "assigned_local.csv", "assigned_takeover.csv")
                for r in rows(root/"assignments"/f)]
    keys = {key(r) for r in records}
    friend = {key(r) for r in rows(root/"receipts/verified_formal.csv")}
    require(len(assigned) == len(records) == len(keys) == 173 and keys == set(assigned), "Wrong M4 formal set")
    require(len(friend) == 87 and len(keys | friend) == 260, "Wrong full-grid membership")
    results = []
    with tempfile.TemporaryDirectory(prefix="role5-local-replay-") as name, ExitStack() as stack:
        temp = Path(name)
        (temp/"data").mkdir()
        (temp/"data/processed").symlink_to(processed, target_is_directory=True)
        archives = {}
        last_shape = None
        for row in sorted(records, key=key):
            shape, k, method, seed, _ = key(row)
            if k not in archives:
                archive = stack.enter_context(zipfile.ZipFile(models/f"models_K{k}.zip"))
                require(len(archive.namelist()) == len(set(archive.namelist())), "Duplicate model archive members")
                archives[k] = archive
            if shape != last_shape:
                data, hashes, version = load_input(temp, shape)
                last_shape = shape
            prefix = f"{shape}_K{k}_s{seed}_{method}"
            folder = temp/prefix
            folder.mkdir()
            for part, field in (("best.pt","checkpoint_sha256"),("metrics.json","metrics_sha256"),("history.json","history_sha256")):
                member = archives[k].getinfo(f"{prefix}/{part}")
                require(0 < member.file_size <= LIMIT and not member.is_dir(), f"Unexpected published artifact size: {prefix}")
                target = folder/part
                target.write_bytes(archives[k].read(member))
                require(sha(target) == row[field], f"Checksum mismatch: {prefix}/{part}")
            result = verify_cell(folder, row, data, hashes, version, dependencies)
            require(abs(result["validation_mae"] - float(row["validation_mae"])) <= TOL, f"Wrong validation MAE: {prefix}")
            results.append(result)
    if out:
        out.mkdir(parents=True, exist_ok=True)
        write_csv(out/"m4_replayed.csv", results)
    print(f"Verified {len(results)} published M4 formal fits. "
          f"Maximum validation delta {max(r['validation_delta'] for r in results):.3g}, "
          f"maximum test delta {max(r['max_test_delta'] for r in results):.3g}.", flush=True)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, required=True, help="Team data/processed directory")
    parser.add_argument("--scope", choices=("all", "m4", "m5"), default="all")
    parser.add_argument("--models", type=Path, default=root.parent/"models", help="Directory of the five model archives")
    parser.add_argument("--out", type=Path, help="Optional directory for re-evaluated tables and M5 receipt")
    args = parser.parse_args()
    require(torch.backends.mps.is_available(), "Apple MPS is required")
    processed = args.processed.resolve(strict=True)
    if args.scope in ("m4", "all"):
        local_replay(root, processed, args.models, args.out)
    if args.scope in ("m5", "all"):
        command = [sys.executable, "-B", str(root/"check_published_friend.py"), "--processed", str(processed),
                   "--models", str(args.models)]
        if args.out:
            command += ["--out", str(args.out/"m5")]
        subprocess.run(command, check=True)
    if args.scope == "all":
        print("Verified 260 formal fits and one separate calibration.", flush=True)


if __name__ == "__main__":
    main()
