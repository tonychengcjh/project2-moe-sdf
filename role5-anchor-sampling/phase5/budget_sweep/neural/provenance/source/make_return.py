"""Verify the assignment and create one return ZIP containing only approved fit artifacts."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZIP_DEFLATED

from friend_run import ROOTS, SOURCE, SAMPLER, check_artifacts, lock, sha, tasks


def allowed_file(path, root):
    resolved=path.resolve(strict=True)
    if not path.is_file() or resolved!=path.absolute() or root not in resolved.parents:
        raise ValueError(f"Refusing non-regular or linked result file: {path}")
    return path


def collect(root, mode, assignment, entries):
    csv_path=allowed_file(root/assignment,root)
    rows=tasks(csv_path)
    entries[assignment]=csv_path
    dest=root/ROOTS[mode]
    fits=dest/"fits"
    found={f.name for f in fits.iterdir() if f.is_dir()}
    if found!={row.name for row in rows}:
        raise ValueError(f"{mode} folder does not exactly match assigned cells: "
                         f"missing={sorted({row.name for row in rows}-found)} extra={sorted(found-{row.name for row in rows})}")
    prefix="" if mode=="formal" else "calibration/"
    for cell in rows:
        folder=fits/cell.name
        for name in ("metrics.json", "history.json", "best.pt"):
            entries[f"{prefix}fits/{cell.name}/{name}"]=allowed_file(folder/name,root)
        m=check_artifacts(folder,cell,mode)
        if not (m["source_sha256"] == SOURCE and m["sampler_sha256"] == SAMPLER
                and m["device_info"]["backend"]=="mps" and all(math.isfinite(v) for v in m["test"].values())):
            raise ValueError(f"Unexpected source, device or test values: {cell.name}")
    entries[prefix+"training.log"]=allowed_file(dest/"training.log",root)
    return len(rows)


def check_zip(path, manifest, serialized):
    with ZipFile(path) as z:
        names=z.namelist()
        if len(set(names))!=len(names) or set(names)!=set(manifest["files"])|{"return_manifest.json"}:
            raise ValueError("Archive member list differs from manifest")
        if z.read("return_manifest.json")!=serialized:
            raise ValueError("Archive manifest differs from verified results")
        for name, expected in manifest["files"].items():
            h=sha256()
            with z.open(name) as f:
                for part in iter(lambda:f.read(1024*1024), b""):
                    h.update(part)
            if h.hexdigest()!=expected:
                raise ValueError(f"Archive SHA-256 mismatch: {name}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parent)
    args=p.parse_args()
    root=args.root.resolve()
    entries={}
    if not (root/"calibration.csv").is_file():
        raise FileNotFoundError("The handoff requires a separate calibration.csv")
    with ExitStack() as stack:
        for key in ("formal","calibration"):
            stack.enter_context(lock(root/ROOTS[key]/".run.lock"))
        total=collect(root,"formal","assigned_friend.csv",entries)
        calibration_count=collect(root,"calibration","calibration.csv",entries)
        manifest=dict(schema_version=1,fit_count=total,calibration_count=calibration_count,
                      files={name:sha(path) for name,path in sorted(entries.items())})
        content=(json.dumps(manifest,ensure_ascii=True,sort_keys=True,indent=2)+"\n").encode()
        # The assignment fixes the filename even when a later retry appends to the logs.
        task_id = sha256((manifest["files"]["assigned_friend.csv"] +
                          manifest["files"]["calibration.csv"]).encode()).hexdigest()[:16]
        archive=root/("friend_return_"+task_id+".zip")
        unchanged=False
        if archive.is_file():
            with ZipFile(archive) as existing:
                unchanged=existing.read("return_manifest.json")==content
        if unchanged:
            check_zip(archive,manifest,content)
        else:
            with NamedTemporaryFile(dir=root,prefix=".return_",suffix=".tmp",delete=False) as tmp:
                staged=Path(tmp.name)
            try:
                with ZipFile(staged,"w",compression=ZIP_DEFLATED,compresslevel=3) as z:
                    for name,path in sorted(entries.items()):
                        z.write(path,name)
                    z.writestr("return_manifest.json",content)
                check_zip(staged,manifest,content)
                staged.replace(archive)
            finally:
                staged.unlink(missing_ok=True)
    print(f"{archive.name}  ({total} assigned, {calibration_count} calibration)")
    print("SHA-256:",sha(archive))


if __name__=="__main__":
    main()
