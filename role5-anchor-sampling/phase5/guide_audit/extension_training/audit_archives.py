"""Pack the three extra methods and replay the exact archive bytes on Apple MPS."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parents[1] / "budget_sweep/neural"
sys.path.insert(0, str(ORIGINAL))
from archive_models import FILES, STUDIES, csv_rows, load_ledger, pack, verify


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=ORIGINAL / "provenance/source/team_source")
    parser.add_argument("--out", type=Path, required=True, help="Folder for the independent replay receipt")
    parser.add_argument("--pack", action="store_true", help="Package evaluated source fits if models/ is absent")
    args = parser.parse_args()
    root = HERE / "models"
    ledger = load_ledger(HERE / "verified_runs.csv", STUDIES["extension"])
    if args.pack and not root.exists():
        pack(root, ledger, [HERE / "fits"])
    else:
        verify(root, ledger)
    if args.out.resolve() in {HERE, root, HERE / "fits"}:
        parser.error("The receipt output must differ from the original records")
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        fits = stage / "fits"
        replay = stage / "replay"
        rows = csv_rows(root / "index.csv")
        for name in sorted({r["archive"] for r in rows}):
            with ZipFile(root / name) as z:
                for row in (r for r in rows if r["archive"] == name):
                    prefix = row["member_prefix"]
                    target = fits / prefix
                    target.mkdir(parents=True)
                    for file, hash_column in FILES.items():
                        content = z.read(prefix + "/" + file)
                        if hashlib.sha256(content).hexdigest() != row[hash_column]:
                            raise ValueError(f"Invalid {prefix}/{file}")
                        (target / file).write_bytes(content)
        subprocess.run([sys.executable, "-B", str(HERE / "replay_extension.py"),
                        "--repo", str(args.repo.resolve()), "--processed", str(args.processed.resolve()),
                        "--fit-root", str(fits), "--training-protocol", str(HERE / "protocol.json"),
                        "--training-checks", str(HERE / "checks.json"), "--out", str(replay)], check=True)
        receipt = json.loads((replay / "checks.json").read_text())
        if receipt["verified_cells"] != 195 or receipt["table_sha256"] != sha(replay / "verified_runs.csv"):
            raise ValueError("Incomplete archive replay")
        receipt["archive_manifest_sha256"] = sha(root / "checksums.json")
        receipt["archive_files"] = json.loads((root / "checksums.json").read_text())
        for name, data in (("verified_runs.csv", (replay / "verified_runs.csv").read_bytes()),
                           ("checks.json", (json.dumps(receipt, indent=2)+"\n").encode())):
            tmpfile = args.out / (name + ".tmp")
            tmpfile.write_bytes(data)
            tmpfile.replace(args.out / name)


if __name__ == "__main__":
    main()
