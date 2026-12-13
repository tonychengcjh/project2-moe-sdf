"""Audit the exact 13 report models and the availability of their experimental inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SHAPENET = {
    "shapenet_a1017765200c668c6ecd5ddc73f570a8_seed42_c3be98d46d": ("airplane","02691156"),
    "shapenet_f672eccfe1739e962dcf15e1dea29cf0_seed42_c67e8f5414": ("lamp","03636649"),
}
FILES = ("samples.npz","normalized_mesh.npz","metadata.json")


def inspect(folder, historical):
    meta = json.loads((folder/"metadata.json").read_text())
    shape = folder.name.split("_")[1]
    assert str(meta["shape_id"]) == shape and meta["config"]["seed"] == 42
    if folder.name in SHAPENET:
        assert str(meta["shapenet_synset_id"]) == SHAPENET[folder.name][1]
        assert meta["geometry_representation"] == "solid-binvox"
    checks = {name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in FILES}
    for name, digest in checks.items():
        key = f"{folder.name}/{name}"
        if key in historical and historical[key] != digest:
            raise ValueError(f"Input changed since phase 4: {key}")
    with np.load(folder/"samples.npz", allow_pickle=False) as data:
        assert data["surface_points"].shape == data["surface_normals"].shape == (4096,3)
        for split,n in (("train",32768),("val",8192),("test",8192)):
            assert data["x_"+split].shape == (n,3) and data["sdf_"+split].shape == (n,1)
        for key,digest in meta["array_sha256"].items():
            assert hashlib.sha256(np.ascontiguousarray(data[key]).tobytes()).hexdigest() == digest
    with np.load(folder/"normalized_mesh.npz", allow_pickle=False) as mesh:
        t = mesh["triangles"]
        assert t.shape[1:] == (3,3) and len(t) and np.isfinite(t).all()
    return checks


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--processed", type=Path, nargs="+", required=True)
    p.add_argument("--phase4-inputs", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True, help="Team final data/manifest.json")
    p.add_argument("--out", type=Path, required=True)
    opt=p.parse_args()
    historical=json.loads(opt.phase4_inputs.read_text())["sha256"]
    versions=sorted({k.split("/")[0] for k in historical if k.endswith("/samples.npz")} | set(SHAPENET))
    assert len(versions)==13
    team = {v["data_version"]:v for v in json.loads(opt.manifest.read_text())}
    if set(versions) != set(team):
        raise ValueError("The team manifest and target versions disagree")
    results=[]
    for ver in versions:
        dirs=[root/ver for root in opt.processed if all((root/ver/n).is_file() for n in FILES)]
        item=dict(data_version=ver, available=bool(dirs))
        if dirs:
            item["sha256"]=inspect(dirs[0],historical)
            assert item["sha256"]["normalized_mesh.npz"] == team[ver]["mesh_sha256"]
            item["team_mesh_digest_verified"] = True
        else:
            existing={n for r in opt.processed for n in FILES if (r/ver/n).is_file()}
            item["missing_files"]=[n for n in FILES if n not in existing]
        results.append(item)
    opt.out.write_text(json.dumps(results,indent=2)+"\n")
    print(f"{sum(r['available'] for r in results)}/{len(versions)} verified data bundles available")
    for row in results:
        if not row["available"]:
            print(row["data_version"], "missing", ", ".join(row["missing_files"]))


if __name__=="__main__":
    main()
