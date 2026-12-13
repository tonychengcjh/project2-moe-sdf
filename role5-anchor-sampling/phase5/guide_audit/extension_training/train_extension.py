"""Train and independently re-evaluate the three additional anchor selectors on Apple MPS."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
import torch

METHODS=("kmedoids","curvature","dpp")
BUDGETS=(32,64,128,256,512)
SEED=42
EPOCHS=100
TOL=1e-6
HISTORICAL_SHA={
    "src/models.py":"fcd63e8ed687409c60b965d0c61fdaa701e28601b17c8d60c4645d4da31ac838",
    "src/train.py":"579b49268592cd7d999a04e65f6b0b277c89543f157fb8aed62a1e9481c59765",
    "src/run_sweep.py":"29809233a1bc7c6de652b4ec8a843561be2f05d7b82bbcb4f9a5ae363a5ff82b",
}


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path,record):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(record,allow_nan=False,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    temp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path,records):
    temp=path.with_suffix(".tmp")
    with temp.open("w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temp.replace(path)


def machine():
    return dict(chip=subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),
                backend="mps",os=platform.platform(),architecture=platform.machine(),torch=str(torch.__version__),
                python=platform.python_version(),numpy=np.__version__)


def cell_name(cell):
    s,k,m=cell
    return f"{s}_K{k}_s{SEED}_{m}"


class Sweep:
    def __init__(self,args):
        self.out=args.out.resolve()
        self.fits=(args.fit_root.resolve() if args.fit_root else self.out/"fits")
        self.audit=Path(__file__).resolve().parents[1]
        self.phase=self.audit.parent
        repo=args.repo.resolve()
        sys.path[:0]=[str(self.audit),str(repo)]
        import extra_samplers
        from src import train
        from src.models import MoESDF
        from src.run_sweep import MOE_BASE
        self.selector=extra_samplers.select_indices
        self.model_cls=MoESDF
        self.train=train
        self.predict=train.predict
        self.base=MOE_BASE
        self.sources={n:digest(repo/n) for n in HISTORICAL_SHA}
        require(self.sources==HISTORICAL_SHA,"Historical model, optimizer or config changed")
        self.sampler_sha=digest(Path(extra_samplers.__file__))
        if args.sampler_sha256:
            require(self.sampler_sha==args.sampler_sha256,"Frozen sampler file hash differs")
        self.machine=machine()
        require(torch.backends.mps.is_available() and self.machine["architecture"]=="arm64","Apple MPS required")
        torch.set_num_threads(4)
        self.datasets={}
        for record in train.discover_datasets(repo,[args.processed.resolve()]):
            data,meta,version=train.load_dataset(repo,record["samples_path"])
            hashes={name:hashlib.sha256(arr.tobytes()).hexdigest() for name,arr in data.items()}
            require(hashes==meta["array_sha256"],f"Input hashes differ: {version}")
            shape=str(record["shape_id"])
            require(shape not in self.datasets,f"Duplicate dataset for {shape}")
            require(all(len(data["x_"+key])==n for key,n in (("train",32768),("val",8192),("test",8192)))
                    and data["surface_points"].shape==data["surface_normals"].shape==(4096,3),
                    f"Unexpected input dimensions: {version}")
            historical=read(self.phase/"geometry_runs"/version/"input_hashes.json")
            require(digest(Path(record["samples_path"]))==historical["samples.npz"],"Data differ from original sweep")
            self.datasets[shape]=data,version,hashes
        require(len(self.datasets)==13 and "100028" in self.datasets,"Missing report shapes")
        self.cells=sorted(product(self.datasets,BUDGETS,METHODS),key=lambda c:(c[1],c[0],METHODS.index(c[2])))
        self.pilot=[("100028",32,m) for m in METHODS]
        self.anchors={}
        self.completed={}
        protocol=dict(epochs=EPOCHS,seed=SEED,anchor_counts=BUDGETS,methods=METHODS,source_sha256=self.sources,
                      sampler_sha256=self.sampler_sha,shapes=sorted(self.datasets),
                      environment=self.machine,input_versions={s:v for s,(_,v,_) in self.datasets.items()})
        # JSON normalizes tuples to lists. Require identity before resuming.
        protocol=json.loads(json.dumps(protocol))
        protocol_path=self.out/"protocol.json"
        if protocol_path.exists():
            require(protocol==read(protocol_path),"Protocol differs from existing sweep; inspect instead of overwriting")
        else:
            write_json(protocol_path,protocol)

    def setup(self,cell,reselect=False):
        shape,k,method=cell
        data,version,hashes=self.datasets[shape]
        cfg=dict(self.base,experts=k,anchor_sampling=method,seed=SEED,epochs=EPOCHS,
                 distance_modulation=True,device="mps")
        if reselect or cell not in self.anchors:
            chosen=np.asarray(self.selector(data["surface_points"],data["surface_normals"],k,method,SEED))
            require(np.issubdtype(chosen.dtype,np.integer) and chosen.shape==(k,) and
                    len(np.unique(chosen))==k and chosen.min()>=0 and chosen.max()<4096,"Invalid anchor indices")
            self.anchors[cell]=np.asarray(chosen,dtype="<i8")
        ids=self.anchors[cell]
        identity=dict(shape_id=shape,config=cfg,dataset_version=version,input_sha256=hashes,
                      source_sha256=self.sources,sampler_sha256=self.sampler_sha,anchor_indices=ids.tolist(),
                      anchor_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),device_info=self.machine)
        self.train.predict=self.predict if k<512 else partial(self.predict,batch_size=1024)
        return data,cfg,ids,identity

    def check_fit(self,cell,data,cfg,ids,identity,folder):
        metrics=read(folder/"metrics.json")
        history=read(folder/"history.json")
        require(all(metrics[key]==val for key,val in identity.items()),"Training identity differs from requested cell")
        require(history["epoch"]==list(range(1,EPOCHS+1)) and all(
            len(history[n])==EPOCHS and np.isfinite(history[n]).all() for n in ("train_loss","val_mae","val_mse","seconds")),
            "Incomplete or nonfinite training history")
        best=np.argmin(history["val_mae"]).item()+1
        require(best==history["best_epoch"]==metrics["best_epoch"] and
                history["best_val_mae"]==history["val_mae"][best-1]==metrics["val_mae"],"Best epoch mismatch")
        for file,name in (("best.pt","checkpoint_sha256"),("history.json","history_sha256")):
            require(metrics[name]==digest(folder/file),f"Hash mismatch: {file}")
        state=torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
        require(state["config"]==cfg and state["epoch"]==best and state["val_mae"]==metrics["val_mae"]
                and state["dataset_version"]==identity["dataset_version"],"Stored checkpoint disagrees with history")
        net=self.model_cls(cfg,data["surface_points"][ids],data["surface_normals"][ids])
        weights=state["model_state"]
        require(torch.equal(net.anchors,weights["anchors"]) and torch.equal(net.normals,weights["normals"])
                and all(bool(torch.isfinite(w).all()) for w in weights.values()),"Invalid anchor, normal or weight")
        net.load_state_dict(weights,strict=True)
        net.to("mps")
        measure=self.train.evaluate(net,data["x_test"],data["sdf_test"],"mps",data["region_test"])
        val=self.train.evaluate(net,data["x_val"],data["sdf_val"],"mps")["mae"]
        require(measure.keys()==metrics["test"].keys() and all(map(math.isfinite,measure.values())) and math.isfinite(val),
                "Invalid measured scores")
        delta=max(abs(measure[n]-metrics["test"][n]) for n in measure)
        val_delta=abs(val-metrics["val_mae"])
        require(max(delta,val_delta)<=TOL,"Re-evaluation differs")
        shape,k,method=cell
        return dict(shape=shape,k=k,method=method,seed=SEED,epochs=EPOCHS,mae=measure["mae"],
                    near_mae=measure["mae_near"],uniform_mae=measure["mae_uniform"],source="extension_training",
                    training_device=self.machine["chip"],training_backend="mps",best_epoch=best,val_mae=val,
                    checkpoint_sha256=metrics["checkpoint_sha256"],history_sha256=metrics["history_sha256"],
                    anchor_sha256=identity["anchor_sha256"],fit_path="fits/"+folder.name,
                    max_test_delta=delta,validation_delta=val_delta)

    def progress(self,stage,cell=None,epoch=None):
        write_json(self.out/"progress.json",dict(completed=len(self.completed),remaining=195-len(self.completed),
                   target=195,stage=stage,current_cell=cell_name(cell) if cell else None,last_epoch=epoch,
                   pid=os.getpid(),updated_local=now()))

    def run_cell(self,cell):
        folder=self.fits/cell_name(cell)
        folder.mkdir(parents=True,exist_ok=True)
        self.progress("selecting",cell)
        data,cfg,ids,identity=self.setup(cell)
        if not (folder/"metrics.json").is_file():
            print(now(),"START",folder.name,flush=True)
            self.train.set_seed(SEED)
            model=self.model_cls(cfg,data["surface_points"][ids],data["surface_normals"][ids]).to("mps")
            sigma=float(model.sigma().detach().mean().cpu())
            def update(epoch, _model):
                if epoch%10==0:
                    self.progress("training",cell,epoch)
                    print(now(),"EPOCH",folder.name,epoch,flush=True)
            self.progress("training",cell,0)
            part=folder/"best.inprogress.pt"
            hist,_,seconds=self.train.train_model(model,data,cfg,"mps",part,
                                     {"dataset_version":identity["dataset_version"]},verbose=False,epoch_callback=update)
            test=self.train.evaluate(model,data["x_test"],data["sdf_test"],"mps",data["region_test"])
            part.replace(folder/"best.pt")
            write_json(folder/"history.json",hist)
            write_json(folder/"metrics.json",dict(**identity,sigma_init=sigma,best_epoch=hist["best_epoch"],
                       val_mae=hist["best_val_mae"],test=test,train_seconds=seconds,torch_version=self.machine["torch"],
                       checkpoint_sha256=digest(folder/"best.pt"),history_sha256=digest(folder/"history.json")))
            del model
        result=self.check_fit(cell,data,cfg,ids,identity,folder)
        if "reload_max_abs_difference" not in (metrics:=read(folder/"metrics.json")):
            metrics.update(reload_max_abs_difference=result["max_test_delta"],
                           validation_reload_abs_difference=result["validation_delta"])
            write_json(folder/"metrics.json",metrics)
        self.completed[cell]=result
        write_csv(self.out/"runs.csv",[self.completed[k] for k in sorted(self.completed)])
        self.progress("verified",cell,EPOCHS)
        print(now(),"VERIFIED",folder.name,f"{len(self.completed)}/195",flush=True)
        torch.mps.empty_cache()

    def final_audit(self):
        verified=[]
        self.anchors.clear()
        for cell in self.cells:
            folder=self.fits/cell_name(cell)
            data,cfg,ids,identity=self.setup(cell,reselect=True)
            row=self.check_fit(cell,data,cfg,ids,identity,folder)
            verified.append(row)
            self.completed[cell]=row
        require(len(verified)==len(self.completed)==195,"Incomplete final model grid")
        actual_files={p.name for p in self.fits.iterdir() if p.is_dir()}
        require(actual_files=={cell_name(c) for c in self.cells},"Unexpected fit directories")
        write_csv(self.out/"verified_runs.csv",verified)
        checks=dict(cells=len(verified),methods=METHODS,budgets=BUDGETS,shapes=13,epochs=EPOCHS,seed=SEED,
                    training_device=self.machine["chip"],backend="mps",test_size=8192,validation_size=8192,
                    max_test_difference=max(r["max_test_delta"] for r in verified),
                    max_validation_difference=max(r["validation_delta"] for r in verified),absolute_tolerance=TOL,
                    protocol_sha256=digest(self.out/"protocol.json"),csv_sha256=digest(self.out/"verified_runs.csv"),
                    runner_sha256=digest(Path(__file__)),completed_at=now())
        write_json(self.out/"checks.json",checks)
        self.progress("all verified")
        print(now(),"COMPLETE",json.dumps(checks),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--processed",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    p.add_argument("--sampler-sha256",help="Optional preflight check against the independently frozen selector")
    p.add_argument("--verify-only",action="store_true")
    p.add_argument("--fit-root",type=Path,help="Read 195 expanded checkpoint directories here in --verify-only mode")
    args=p.parse_args()
    if args.fit_root and not args.verify_only:
        p.error("--fit-root is only valid for --verify-only")
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/".training.lock").open("a") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        sweep=Sweep(args)
        if not args.verify_only:
            previous=[c for c in sweep.cells if (sweep.fits/cell_name(c)/"metrics.json").is_file()]
            # Verify completed fits first on restart. This reconstructs the ledger from disk.
            for c in dict.fromkeys(previous+sweep.pilot+sweep.cells):
                sweep.run_cell(c)
                if all(j in sweep.completed for j in sweep.pilot) and not (sweep.out/"pilot_three.json").exists():
                    write_json(sweep.out/"pilot_three.json",dict(cells=[sweep.completed[j] for j in sweep.pilot],
                               size=3,epochs_per_fit=EPOCHS,checked_at=now()))
                    print(now(),"Three-method K=32 pilot verified",flush=True)
        sweep.final_audit()


if __name__=="__main__":
    main()
