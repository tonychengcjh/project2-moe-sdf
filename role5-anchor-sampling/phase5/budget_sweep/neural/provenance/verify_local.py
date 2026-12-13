"""Recompute local seed-42 checkpoints on Apple MPS and compare to records and ledgers."""
import argparse
import csv
import hashlib
import json
import math
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch

TOL = 1e-6
SOURCE = {
    "src/models.py": "fcd63e8ed687409c60b965d0c61fdaa701e28601b17c8d60c4645d4da31ac838",
    "src/train.py": "579b49268592cd7d999a04e65f6b0b277c89543f157fb8aed62a1e9481c59765",
    "src/run_sweep.py": "29809233a1bc7c6de652b4ec8a843561be2f05d7b82bbcb4f9a5ae363a5ff82b",
}
SAMPLER = "1fa4bfaf8020c5544017e3e76ba1db65f8bc242e91bb29110061e7357c517661"
OLD_COMMIT = "c8d6e9ed0253ce537087714d6c7163b1978822dc"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def key(row):
    return row["shape"], int(row["k"]), row["method"], int(row["seed"]), int(row["epochs"])


def verify_cell(path, row, data, hashes, version, dependencies):
    train, moe_base, model_cls, sampler, original_predict = dependencies
    shape, k, method, seed, epochs = key(row)
    m = read(path/"metrics.json")
    h = read(path/"history.json")
    cfg = dict(moe_base, experts=k, anchor_sampling=method, seed=seed, epochs=epochs,
               device="mps", distance_modulation=True)
    require(str(m["shape_id"]) == shape and m["config"] == cfg and m["dataset_version"] == version, "Wrong config or data")
    recorded = m.get("input_sha256", m.get("input_hashes", m.get("sample_sha256")))
    require(recorded == hashes, "Input array hashes differ")
    for field in ("source_sha256", "source_hashes"):
        if field in m:
            require(m[field] == SOURCE, "Different team source")
    if "source_commit" in m:
        require(m["source_commit"] == OLD_COMMIT, "Unexpected historical commit")
    if "sampler_sha256" in m:
        require(m["sampler_sha256"] == SAMPLER, "Different sampler code")
    require(h["epoch"] == list(range(1, 101)) and epochs == 100 and seed == 42, "Incomplete history")
    for name in ("train_loss", "val_mae", "val_mse", "seconds"):
        require(len(h[name]) == 100 and np.isfinite(h[name]).all(), f"Invalid trajectory: {name}")
    best = np.argmin(h["val_mae"]).item() + 1
    require(best == h["best_epoch"] == m["best_epoch"] and h["val_mae"][best-1] == h["best_val_mae"] == m["val_mae"],
            "Inconsistent selection of best epoch")
    state = torch.load(path/"best.pt", map_location="cpu", weights_only=True)
    require(state["epoch"] == best and state["config"] == cfg and state["val_mae"] == m["val_mae"],
            "Wrong checkpoint or epoch")
    weight_sha = digest(path/"best.pt")
    require(m.get("checkpoint_sha256", weight_sha) == weight_sha, "Checkpoint hash mismatch")
    ids = sampler(data["surface_points"], k, method, seed)
    if "anchor_indices" in m:
        require(np.array_equal(ids, m["anchor_indices"]), "Anchor indices differ")
    require(len(ids) == k and len(set(ids)) == k, "Invalid anchors")
    model = model_cls(cfg, data["surface_points"][ids], data["surface_normals"][ids])
    weights = state["model_state"]
    require(torch.equal(model.anchors, weights["anchors"]) and torch.equal(model.normals, weights["normals"]),
            "Saved anchor coordinates or normals differ")
    require(all(torch.isfinite(tensor).all() for tensor in weights.values()), "Nonfinite model weights")
    model.load_state_dict(weights, strict=True)
    model.to("mps")
    train.predict = partial(original_predict, batch_size=1024) if k == 512 else original_predict
    test = train.evaluate(model, data["x_test"], data["sdf_test"], "mps", data["region_test"])
    val = train.evaluate(model, data["x_val"], data["sdf_val"], "mps")["mae"]
    require(set(test) == set(m["test"]) and all(map(math.isfinite,test.values())), "Wrong test metrics")
    test_delta = max(abs(test[name]-m["test"][name]) for name in test)
    val_delta = abs(val - m["val_mae"])
    for column, name in (("mae","mae"),("near_mae","mae_near"),("uniform_mae","mae_uniform")):
        require(abs(test[name]-float(row[column])) <= TOL, f"Ledger {column} differs")
    require(max(test_delta, val_delta) <= TOL, f"Re-evaluation differs: {test_delta}, {val_delta}")
    return dict(shape=shape,k=k,method=method,seed=seed,epochs=epochs,source=row["source"],
                checkpoint_sha256=weight_sha,history_sha256=digest(path/"history.json"),
                metrics_sha256=digest(path/"metrics.json"),best_epoch=best,
                mae=test["mae"],near_mae=test["mae_near"],uniform_mae=test["mae_uniform"],
                validation_mae=val,max_test_delta=test_delta,validation_delta=val_delta,
                evaluation_backend="mps",evaluation_torch=str(torch.__version__))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace",type=Path,default=Path.cwd())
    p.add_argument("--preview",type=Path,help="Inspect available cells before completion, writing this temporary CSV")
    args=p.parse_args()
    root=args.workspace.resolve()
    hand=root/"分布式训练交接"
    phase=root/"第五阶段_多方法对照"
    takeover=hand/"本机接管"
    local=phase/"budget_sweep/neural"
    repo=root/"project2-moe-sdf"
    require(torch.backends.mps.is_available(),"MPS not available")
    require(all(digest(repo/n)==v for n,v in SOURCE.items()) and digest(phase/"samplers.py")==SAMPLER, "Source mismatch")
    sys.path[:0]=[str(repo),str(phase)]
    from src import train
    from src.models import MoESDF
    from src.run_sweep import MOE_BASE
    from samplers import select_indices
    torch.set_num_threads(4)
    expected = {key(r) for name in ("已完成快照.csv","assigned_local.csv","本机接管/assigned_takeover.csv")
                for r in records(hand/name)}
    require(len(expected)==173, "Local assignments overlap or are incomplete")
    ledger = records(local/"runs.csv")
    if (takeover/"runs.csv").is_file():
        ledger += [r for r in records(takeover/"runs.csv") if r["source"]=="budget_sweep"]
    actual = {key(r) for r in ledger}
    require(len(actual)==len(ledger) and actual<=expected,"Invalid keys in local result ledgers")
    if not args.preview:
        require(actual==expected,"Some local assignments are still incomplete")
    sources = [root/"锚点采样对照实验/运行记录/训练",root/"锚点采样对照实验/第二阶段/运行记录/auto",
               root/"第四阶段_FPS复核/fits",phase/"neural/fits", local/"fits",takeover/"fits"]
    datasets = {str(r["shape_id"]):r["samples_path"] for r in train.discover_datasets(repo,[root.parent/"data/processed"])}
    original_predict=train.predict
    deps=(train,MOE_BASE,MoESDF,select_indices,original_predict)
    result=[]
    previous=None
    for row in sorted(ledger,key=key):
        shape,k,method,seed,epochs=key(row)
        name=f"{shape}_K{k}_s{seed}_{method}"
        matches=[d/name for d in sources if (d/name/"metrics.json").is_file()]
        require(len(matches)==1,f"Missing or ambiguous checkpoint: {name}")
        if shape!=previous:
            data,meta,version=train.load_dataset(repo,datasets[shape])
            hashes={n:hashlib.sha256(a.tobytes()).hexdigest() for n,a in data.items()}
            require(hashes==meta["array_sha256"],"Dataset checksum mismatch")
            previous=shape
        try:
            record=verify_cell(matches[0],row,data,hashes,version,deps)
        except Exception as exc:
            raise ValueError(f"{name}: {exc}") from exc
        record["fit_path"]=matches[0].relative_to(root).as_posix()
        result.append(record)
    out=args.preview or takeover/"verified_local.csv"
    tmp=out.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=result[0])
        writer.writeheader()
        writer.writerows(result)
    tmp.replace(out)
    max_test=max(r["max_test_delta"] for r in result)
    max_val=max(r["validation_delta"] for r in result)
    if not args.preview:
        receipt=dict(actual_local_cells=len(result),testing_tolerance_abs=TOL,
                     max_test_difference=max_test,max_validation_difference=max_val,
                     held_out_test_queries_per_shape=8192,validation_queries_per_shape=8192,
                     epochs_per_cell=100,training_seed=42,evaluation_backend="mps",
                     evaluation_torch=str(torch.__version__),table_sha256=digest(out),
                     completion_sha256=digest(takeover/"local_completion.json"),
                     verification_script_sha256=digest(Path(__file__)),source_sha256=SOURCE,
                     sampler_sha256=SAMPLER)
        receipt_path=takeover/"local_validation.json"
        tmp=receipt_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n",encoding="utf-8")
        tmp.replace(receipt_path)
    print(f"Re-evaluated {len(result)} cells; max test delta {max_test:.3g}; "
          f"max validation delta {max_val:.3g}; SHA256 {digest(out)}")


if __name__=="__main__":
    main()
