"""Complete the fixed-seed four-sampler, five-budget MoE test on all 13 report shapes."""
import argparse
import csv
import fcntl
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch


METHODS = ("random", "fps", "poisson", "d2")
BUDGETS = (32, 64, 128, 256, 512)
PHASE = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("phase5_training", PHASE/"neural/train.py")
phase5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(phase5)


def load_json(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def row(shape, k, method, source, metrics):
    return dict(shape=shape, k=k, method=method, seed=42, epochs=100, source=source,
                mae=float(metrics["mae"]), near_mae=float(metrics["mae_near"]),
                uniform_mae=float(metrics["mae_uniform"]))


def read_assignment(path, samples):
    jobs=set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for rec in csv.DictReader(f):
            shape=rec.get("shape") or rec.get("shape_id")
            k=int(rec.get("k") or rec["K"])
            method=rec["method"]
            job=(shape,k,method)
            if shape not in samples or k not in BUDGETS or method not in METHODS or job in jobs:
                raise ValueError(f"Invalid or duplicated assignment row: {job}")
            if "seed" in rec and int(rec["seed"])!=42:
                raise ValueError(f"Unexpected seed for {job}")
            if "epochs" in rec and int(rec["epochs"])!=100:
                raise ValueError(f"Unexpected epoch budget for {job}")
            jobs.add(job)
    if not jobs:
        raise ValueError("Empty assignment")
    return jobs


def main():
    p=argparse.ArgumentParser()
    for arg in ("repo", "processed", "out", "phase1_fits"):
        p.add_argument("--"+arg, type=Path, required=True)
    p.add_argument("--phase5-runs", type=Path, default=PHASE/"neural/runs.csv")
    p.add_argument("--assignment", type=Path, required=True,
                   help="Only these (shape, k, method) cells may be newly trained")
    args=p.parse_args()
    repo=args.repo.resolve()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    (out/"fits").mkdir(exist_ok=True)
    lock=(out/".sweep.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    print(f"PID {os.getpid()}, started {time.strftime('%Y-%m-%d %H:%M:%S %z')}", flush=True)
    for name,digest in phase5.SOURCE_HASHES.items():
        assert phase5.sha(repo/name)==digest, name
    assert torch.backends.mps.is_available()
    torch.set_num_threads(4)
    sys.path[:0]=[str(repo), str(PHASE)]
    from src import train
    from src.models import build_model
    from src.run_sweep import MOE_BASE
    samples={}
    for src in train.discover_datasets(repo,[args.processed.resolve()]):
        data, meta, version=train.load_dataset(repo,src["samples_path"])
        shape=str(src["shape_id"])
        assert shape not in samples and all(hashlib.sha256(data[key].tobytes()).hexdigest()==v for key,v in meta["array_sha256"].items())
        samples[shape]=(data,meta["array_sha256"],version)
    assert len(samples)==13
    assigned=read_assignment(args.assignment,samples)
    binding=out/"assigned_cells.json"
    signature=dict(sha256=phase5.sha(args.assignment),cells=[list(x) for x in sorted(assigned)])
    if binding.exists() and load_json(binding)!=signature:
        raise ValueError("Assignment differs from the persisted list in this output directory")
    phase5.write(binding,signature)
    rows={}
    with args.phase5_runs.open() as f:
        for r in csv.DictReader(f):
            assert (r["shape"] in samples and r["method"] in METHODS and int(r["seed"])==42 and int(r["epochs"])==100 and int(r["k"])==128)
            key=(r["shape"],128,r["method"])
            assert key not in rows
            rows[key]=row(*key,"phase5",dict(mae=r["mae"],mae_near=r["near_mae"],mae_uniform=r["uniform_mae"]))
    assert len(rows)==52
    for k in (64,256):
        for method in ("fps","random"):
            key=("100028",k,method)
            fit=args.phase1_fits/f"100028_K{k}_s42_{method}"
            info=load_json(fit/"metrics.json")
            cfg=dict(MOE_BASE,experts=k,anchor_sampling=method,distance_modulation=True,device="mps",seed=42,epochs=100)
            data,hashes,version=samples["100028"]
            assert cfg==info["config"] and info["sample_sha256"]==hashes and version==info["dataset_version"]
            hist=load_json(fit/"history.json")
            assert len(hist["epoch"])==100 and min(hist["val_mae"])==info["val_mae"]
            state=torch.load(fit/"best.pt",map_location="cpu",weights_only=True)
            net=build_model(cfg,data).to("mps")
            net.load_state_dict(state["model_state"])
            measured=train.evaluate(net,data["x_test"],data["sdf_test"],"mps",data["region_test"])
            assert max(abs(v-info["test"][name]) for name,v in measured.items())<1.e-6
            rows[key]=row(*key,"phase1_reverified",measured)
            del state,net
    def persist():
        write_csv(out/"runs.csv",[rows[k] for k in sorted(rows)])
        phase5.write(out/"progress.json",dict(completed=len(rows),target=260,reused=56,
                    new_completed=len(rows)-56,remaining=260-len(rows),pid=os.getpid(),
                    assigned_target=len(assigned),assigned_completed=len(assigned.intersection(rows)),
                    assigned_remaining=len(assigned.difference(rows)),assignment_sha256=signature["sha256"],
                    updated_local=time.strftime("%Y-%m-%d %H:%M:%S %z")))
    # Prior completed fits survive interruptions. Verify their files through run_one.
    predict=train.predict
    for k in (32,64,256,512):
        train.predict=predict if k<512 else lambda model,x,device: predict(model,x,device,batch_size=1024)
        for shape,(data,hashes,version) in samples.items():
            for method in METHODS:
                key=(shape,k,method)
                if key in rows:
                    continue
                fit=out/"fits"/f"{shape}_K{k}_s42_{method}"
                if (fit/"metrics.json").exists():
                    phase5.run_one(out/"fits",data,version,shape,method,hashes,k)
                    rows[key]=row(*key,"budget_sweep",load_json(fit/"metrics.json")["test"])
    persist()
    print(f"Preflight OK; {len(rows)}/260 complete", flush=True)
    # Prioritize one small and one large fit to detect resource or evaluation issues early.
    order=[(next(iter(samples)),k,"fps") for k in (32,512)]
    order.extend((shape,k,m) for k in (32,64,256,512) for shape in samples for m in METHODS)
    for shape,k,method in order:
        key=(shape,k,method)
        if key in rows or key not in assigned:
            continue
        data,hashes,version=samples[shape]
        train.predict=predict if k<512 else lambda model,x,device: predict(model,x,device,batch_size=1024)
        phase5.run_one(out/"fits",data,version,shape,method,hashes,k)
        fit=out/"fits"/f"{shape}_K{k}_s42_{method}"
        metrics=load_json(fit/"metrics.json")
        if k==512 and not (out/"eval_batch_check.json").exists():
            state=torch.load(fit/"best.pt",map_location="cpu",weights_only=True)
            from src.models import MoESDF
            idx=metrics["anchor_indices"]
            net=MoESDF(metrics["config"],data["surface_points"][idx],data["surface_normals"][idx]).to("mps")
            net.load_state_dict(state["model_state"])
            x=data["x_val"][:2048]
            err=float(np.abs(predict(net,x,"mps",batch_size=2048)-predict(net,x,"mps",batch_size=1024)).max())
            assert err < 1.e-6
            phase5.write(out/"eval_batch_check.json",dict(shape=shape,method=method,k=k,points=len(x),
                         max_prediction_diff=err,batch_sizes=[2048,1024]))
            del state,net
        rows[key]=row(*key,"budget_sweep",metrics["test"])
        persist()
        print(f"Verified {len(rows)}/260", flush=True)
    assert assigned.issubset(rows)
    print(f"Local assignment complete: {len(assigned)}/{len(assigned)}; "
          f"{len(rows)}/260 cells available on this machine", flush=True)


if __name__=="__main__":
    main()
