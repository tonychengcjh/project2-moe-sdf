"""Verify a partial friend batch using the original bundle, the full whitelist and verify_return.py."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from verify_return import assignments, fit_path, require, sha, write, write_csv


ARTIFACTS = ("metrics.json", "history.json", "best.pt")


def safe_file(root, name):
    path = root / name
    require(path.is_file() and path.resolve() == path, f"Missing or linked: {name}")
    return path


def inspect_inputs(bundle, returned):
    manifest = safe_file(bundle, "SHA256SUMS")
    require(sha(safe_file(returned, "SHA256SUMS")) == sha(manifest), "Original input manifest differs")
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        require(sha(safe_file(bundle, name)) == digest == sha(safe_file(returned, name)),
                f"Returned inputs or code differ from original: {name}")
    return sha(manifest)


def collect(returned, requested, calibration):
    files = {}
    completed = {}
    missing = {}
    prefix = "calibration" if calibration else "results"
    fits = returned / prefix / "fits"
    folder_names = {Path(fit_path(cell, calibration)).name for cell in requested}
    unknown = {p.name for p in fits.iterdir() if not p.name.startswith(".")} - folder_names
    require(not unknown, f"Undeclared model folders: {sorted(unknown)}")
    for cell, row in requested.items():
        target = fit_path(cell, calibration)
        name = Path(target).name
        folder = fits / name
        require(not folder.is_symlink(), f"Linked fit folder: {name}")
        present = [part for part in ARTIFACTS if (folder / part).is_file()]
        if len(present) != len(ARTIFACTS):
            missing[cell] = row
            continue
        completed[cell] = row
        for part in ARTIFACTS:
            files[f"{target}/{part}"] = safe_file(returned, f"{prefix}/fits/{name}/{part}")
    files[("calibration/" if calibration else "") + "training.log"] = safe_file(returned, f"{prefix}/training.log")
    return files, completed, missing


def pack(path, files, n_fits, n_control):
    manifest = {"schema_version": 1, "fit_count": n_fits, "calibration_count": n_control, "files": {}}
    with zipfile.ZipFile(path, "w") as archive:
        for name, source in sorted(files.items()):
            content = source.read_bytes()
            manifest["files"][name] = hashlib.sha256(content).hexdigest()
            archive.writestr(zipfile.ZipInfo(name), content, compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr(zipfile.ZipInfo("return_manifest.json"), json.dumps(manifest, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("bundle", "returned", "local-runs", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    bundle, returned, local_runs, out = [p.resolve() for p in (args.bundle, args.returned, args.local_runs, args.out)]
    require(out not in (bundle, returned) and bundle not in out.parents and returned not in out.parents,
            "Keep acceptance separate from both the original and the returned bundle")
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest_digest = inspect_inputs(bundle, returned)
    original = assignments(bundle/"assigned_friend.csv")
    control = assignments(bundle/"calibration.csv")
    formal_files, complete, missing = collect(returned, original, False)
    calibration_files, calibrated, missing_control = collect(returned, control, True)
    require(complete and not missing_control, "A nonempty batch and full calibration are required")
    require(set(original).isdisjoint(calibrated), "Formal and calibration assignments overlap")
    print(f"Original {len(original)}: {len(complete)} complete, {len(missing)} missing; {len(calibrated)} calibration",
          flush=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".partial-verify-") as work:
        temp = Path(work)
        authority = temp/"subset-authority"
        authority.mkdir()
        for name in ("team_source","phase5","data","friend_run.py","calibration.csv"):
            (authority/name).symlink_to(bundle/name)
        write_csv(authority/"assigned_friend.csv", list(complete.values()))
        files = {**formal_files, **calibration_files, "assigned_friend.csv": authority/"assigned_friend.csv",
                 "calibration.csv": bundle/"calibration.csv"}
        subset_zip = temp/"normalized_partial.zip"
        pack(subset_zip, files, len(complete), len(calibrated))
        archive_hash = sha(subset_zip)
        if out.exists():
            old = json.loads((out/"partial_receipt.json").read_text())
            require(old["normalized_archive_sha256"] == archive_hash and
                    old["original_assignment_sha256"] == sha(bundle/"assigned_friend.csv"),
                    "Existing partial receipt belongs to another batch")
        destination = out if out.is_dir() else temp/"accepted_partial"
        verify = Path(__file__).resolve().with_name("verify_return.py")
        subprocess.run([sys.executable, "-B", str(verify), str(subset_zip), "--bundle", str(authority),
                        "--local-runs", str(local_runs), "--out", str(destination)], check=True)
        validated = destination/f"accepted_{archive_hash}"
        table_sha = json.loads((validated/"acceptance.json").read_text())["verified_tables_sha256"]
        if out.is_dir():
            require(old["missing_cells"] == [list(cell) for cell in missing], "Existing missing list differs")
            require(sha(out/"missing.csv") == old["missing_csv_sha256"], "Existing missing CSV changed")
            return
        if missing:
            write_csv(destination/"missing.csv", list(missing.values()))
        else:
            (destination/"missing.csv").write_text(",".join(next(iter(original.values())).keys())+"\n")
        write(destination/"partial_receipt.json", {
            "source": "Returned unpacked friend directory; trusted code created a deterministic ZIP of complete assigned cells for verification.",
            "original_assignment_sha256": sha(bundle/"assigned_friend.csv"),
            "original_inputs_manifest_sha256": manifest_digest,
            "original_count": len(original), "completed_and_verified": len(complete), "verified_calibration": len(calibrated),
            "missing_count": len(missing), "missing_cells": list(missing), "missing_csv_sha256": sha(destination/"missing.csv"),
            "normalized_archive_sha256": archive_hash, "verified_tables_sha256": table_sha,
            "validation": "Each returned checkpoint was evaluated by the original verify_return.py on local MPS.",
        })
        os.rename(destination, out)
    print(f"Accepted and recorded in {out}", flush=True)


if __name__ == "__main__":
    main()
