"""Independently evaluate the 87 published M5 models and separate calibration on Apple MPS."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from verify_partial import ARTIFACTS, pack
from verify_return import LIMIT, assignments, fit_path, require, sha


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", required=True, type=Path, help="Team data/processed directory")
    parser.add_argument("--models", type=Path, default=root.parent/"models", help="Directory of models_K*.zip")
    parser.add_argument("--out", type=Path, help="Optional persistent validation receipts and extracted M5 fits")
    args = parser.parse_args()
    formal_keys = assignments(root/"assignments/verified_subset.csv")
    cal_keys = assignments(root/"assignments/calibration.csv")
    manifest = json.loads((root/"receipts/return_manifest.json").read_text())
    with tempfile.TemporaryDirectory(prefix="role5-replay-") as temp, ExitStack() as stack:
        work = Path(temp)
        authority = work/"authority"
        authority.mkdir()
        for name in ("team_source", "phase5", "friend_run.py"):
            (authority/name).symlink_to(root/"source"/name)
        (authority/"assigned_friend.csv").symlink_to(root/"assignments/verified_subset.csv")
        (authority/"calibration.csv").symlink_to(root/"assignments/calibration.csv")
        (authority/"data").mkdir()
        (authority/"data/processed").symlink_to(args.processed.resolve(strict=True), target_is_directory=True)
        files = {
            "assigned_friend.csv": authority/"assigned_friend.csv",
            "calibration.csv": authority/"calibration.csv",
            "training.log": root/"logs/m5_formal.log",
            "calibration/training.log": root/"logs/m5_calibration.log",
        }
        for cell in cal_keys:
            for part in ARTIFACTS:
                key = f"{fit_path(cell, True)}/{part}"
                files[key] = root/key
        archives = {}
        for cell in list(formal_keys) + list(cal_keys):
            _, k, _, _ = cell
            if k not in archives:
                archive = stack.enter_context(zipfile.ZipFile(args.models/f"models_K{k}.zip"))
                require(len(archive.namelist()) == len(set(archive.namelist())), "Duplicate published member")
                archives[k] = archive
            is_reference = cell in cal_keys
            folder = fit_path(cell, False)
            prefix = Path(folder).name
            for part in ARTIFACTS:
                name = f"{prefix}/{part}"
                member = archives[k].getinfo(name)
                require(0 < member.file_size <= LIMIT and not member.is_dir(), f"Unexpected size {name}")
                target = work/("reference" if is_reference else "m5")/name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archives[k].read(member))
                if not is_reference:
                    files[f"{folder}/{part}"] = target
        require(files.keys() == manifest["files"].keys(), "Published M5 batch differs from the accepted subset")
        for name, source in files.items():
            require(sha(source) == manifest["files"][name], f"Accepted digest differs for {name}")
        subset = work/"normalized.zip"
        pack(subset, files, len(formal_keys), len(cal_keys))
        output = args.out.resolve() if args.out else work/"verification"
        subprocess.run([sys.executable, "-B", str(root/"verify_return.py"), str(subset), "--bundle", str(authority),
                        "--local-runs", str(root/"assignments/completed_at_split.csv"),
                        "--local-calibration-fits", str(work/"reference"), "--out", str(output)], check=True)
        dest = output/f"accepted_{sha(subset)}"
        receipt = json.loads((dest/"acceptance.json").read_text())
        print(f"Verified {receipt['verified_formal']} published formal fits and {receipt['verified_calibration']} calibration.")
        if args.out:
            print(f"Receipt: {dest/'acceptance.json'}")


if __name__ == "__main__":
    main()
