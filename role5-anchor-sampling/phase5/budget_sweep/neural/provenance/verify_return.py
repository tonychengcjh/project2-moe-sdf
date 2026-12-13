"""Verify a friend's MPS result archive against the original, locally trusted work package."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
import torch


METHODS = {"random", "fps", "poisson", "d2"}
CORE = ("src/models.py", "src/train.py", "src/run_sweep.py")
LIMIT = 32*1024*1024  # Individual payload cap, comfortably above a K=512 model.
TOL = 1e-6


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def unique_keys(items):
    result={}
    for k,v in items:
        require(k not in result,f"Duplicate JSON key: {k}")
        result[k]=v
    return result


def read(path):
    return json.loads(path.read_text(),object_pairs_hook=unique_keys)


def write(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n")


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def key(r):
    return (r["shape"],int(r["k"]),r["method"],int(r["seed"]))


def assignments(path):
    items=rows(path)
    cells={}
    for r in items:
        shape,k,m,seed=cell=key(r)
        require(re.fullmatch(r"[a-z0-9]+",shape) and k in (32,64,128,256,512) and m in METHODS
                and seed==42 and int(r["epochs"])==100, "Invalid cell in trusted assignment")
        require(cell not in cells,f"Duplicate assignment: {cell}")
        cells[cell]=r
    return cells


def fit_path(cell,calibration):
    shape,k,method,seed=cell
    return ("calibration/" if calibration else "")+f"fits/{shape}_K{k}_s{seed}_{method}"


def expected_files(bundle):
    work=assignments(bundle/"assigned_friend.csv")
    control=assignments(bundle/"calibration.csv") if (bundle/"calibration.csv").is_file() else {}
    require(work and work.keys().isdisjoint(control),"Empty or overlapping assignments")
    files={"assigned_friend.csv","training.log"}
    if (bundle/"calibration.csv").is_file():
        files.add("calibration.csv")
        files.add("calibration/training.log")
    for cell in (*work,*control):
        folder=fit_path(cell,cell in control)
        files.update(f"{folder}/{name}" for name in ("metrics.json","best.pt","history.json"))
    return work,control,files


def unpack(archive,stage,bundle):
    work,control,expected=expected_files(bundle)
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        require(len(names)==len(set(names)), "Duplicate ZIP members")
        actual=set(names)
        require(actual==expected|{"return_manifest.json"},
                f"ZIP file list differs from assignment; missing={sorted(expected-actual)[:5]}, extra={sorted(actual-expected-{'return_manifest.json'})[:5]}")
        require(sum(info.file_size for info in z.infolist()) <= LIMIT*(len(work)+len(control)+3),"Oversized archive")
        for info in z.infolist():
            # Only names defined by locally generated, simple paths can reach this loop.
            require(info.file_size<=LIMIT and not info.is_dir() and
                    stat.S_IFMT(info.external_attr>>16) in (0,stat.S_IFREG), f"Invalid ZIP member: {info.filename}")
            dest=stage/info.filename
            dest.parent.mkdir(parents=True,exist_ok=True)
            with z.open(info) as src,dest.open("xb") as dst:
                shutil.copyfileobj(src,dst)
    manifest=read(stage/"return_manifest.json")
    require(manifest["schema_version"]==1 and manifest["fit_count"]==len(work) and
            manifest["calibration_count"]==len(control),"Return manifest disagrees with assignments")
    require(set(manifest["files"])==actual-{"return_manifest.json"},"Manifest does not cover exactly the payload")
    for name,digest in manifest["files"].items():
        require(sha(stage/name)==digest, f"Returned file checksum mismatch: {name}")
    for name in ("assigned_friend.csv","calibration.csv"):
        if (bundle/name).exists():
            require(sha(stage/name)==sha(bundle/name),f"Assignment differs from trusted original: {name}")
    return work,control


def load_input(root,shape):
    matches=[]
    for p in (root/"data/processed").glob("*/metadata.json"):
        if str(read(p)["shape_id"])==shape:
            matches.append(p.parent)
    require(len(matches)==1,f"Expected one dataset for {shape}, found {len(matches)}")
    folder=matches[0]
    meta=read(folder/"metadata.json")
    with np.load(folder/"samples.npz",allow_pickle=False) as archive:
        data=dict(archive)
    hashes={k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in data.items()}
    require(hashes==meta["array_sha256"],f"Trusted dataset hash mismatch: {folder.name}")
    return data,hashes,folder.name


def compare_scores(measured,reported,tag):
    require(measured.keys()==reported.keys(),f"{tag}: missing or extra test metrics")
    diffs=[]
    for name,score in measured.items():
        other=float(reported[name])
        require(math.isfinite(score) and math.isfinite(other) and abs(score-other)<=TOL,
                f"{tag}: {name} differs ({other} vs MPS {score})")
        diffs.append(abs(score-other))
    return max(diffs)


def check_one(folder, cell, mode, original, source_hashes, sampler_digest, runner_digest, local_machine):
    from src import train
    from src.models import MoESDF
    from src.run_sweep import MOE_BASE
    from samplers import select_indices

    shape,k,method,seed=cell
    data,data_hashes,version=original
    metric=read(folder/"metrics.json")
    history=read(folder/"history.json")
    cfg=dict(MOE_BASE,experts=k,anchor_sampling=method,seed=seed,epochs=100,device="mps",distance_modulation=True)
    for field,expected in (("shape_id",shape),("dataset_version",version),("config",cfg),
                           ("input_sha256",data_hashes),("source_sha256",source_hashes),
                           ("sampler_sha256",sampler_digest),("runner_sha256",runner_digest),("mode",mode)):
        require(metric[field]==expected,f"{folder.name}: {field} differs")
    device=metric["device_info"]
    require(device["backend"]=="mps" and device["name"] and device["platform"]=="Darwin" and
            device["torch_version"]==metric["torch_version"],f"{folder.name}: MPS provenance missing")
    require(sha(folder/"best.pt")==metric["checkpoint_sha256"] and
            sha(folder/"history.json")==metric["history_sha256"],f"{folder.name}: artifact hash differs")
    ids=np.asarray(select_indices(data["surface_points"],k,method,seed),dtype="<i8")
    require(len(np.unique(ids))==k and ids.tolist()==metric["anchor_indices"] and
            hashlib.sha256(ids.tobytes()).hexdigest()==metric["anchor_sha256"],f"{folder.name}: anchors differ")
    expected_epochs=list(range(1,101))
    require(history["epoch"]==expected_epochs,f"{folder.name}: missing or out-of-order epochs")
    for field in ("train_loss","val_mae","val_mse","seconds"):
        values=np.array(history[field],dtype=float)
        require(values.shape==(100,) and np.isfinite(values).all() and (values>=0).all(),
                f"{folder.name}: invalid history.{field}")
    best=1+int(np.argmin(history["val_mae"]))
    score=history["val_mae"][best-1]
    require(best==history["best_epoch"]==metric["best_epoch"] and
            score==history["best_val_mae"]==metric["val_mae"],f"{folder.name}: incorrect best validation epoch/score")
    require(0<=metric["reload_max_abs_difference"]<=TOL,f"{folder.name}: friend's reload check failed")
    with zipfile.ZipFile(folder/"best.pt") as pt:
        require(sum(x.file_size for x in pt.infolist())<LIMIT,"Oversized tensor checkpoint")
    state=torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
    require(state["epoch"]==best and state["config"]==cfg and state["val_mae"]==score
            and state["dataset_version"]==version,f"{folder.name}: checkpoint metadata differs")
    model=MoESDF(cfg,data["surface_points"][ids],data["surface_normals"][ids])
    require(abs(float(model.sigma().detach().mean())-metric["sigma_init"])<=TOL and
            math.isfinite(float(metric["train_seconds"])) and metric["train_seconds"]>=0,
            f"{folder.name}: initial bandwidth or training time is inconsistent")
    weights=state["model_state"]
    for name,tensor in model.state_dict().items():
        value=weights[name]
        require(torch.is_tensor(value) and value.shape==tensor.shape and value.dtype==tensor.dtype
                and bool(torch.isfinite(value).all()),f"Invalid tensor {name}")
    require(torch.equal(model.anchors,weights["anchors"]) and torch.equal(model.normals,weights["normals"]),
            f"{folder.name}: checkpoint anchors/normals differ from actual assigned sampler output")
    model.load_state_dict(weights,strict=True)
    model.to("mps")
    measure=train.evaluate(model,data["x_test"],data["sdf_test"],"mps",data["region_test"])
    delta=compare_scores(measure,metric["test"],folder.name)
    retest_val=train.evaluate(model,data["x_val"],data["sdf_val"],"mps")["mae"]
    require(abs(retest_val-score)<=TOL,f"{folder.name}: re-evaluated validation MAE differs")
    return dict(shape=shape,k=k,method=method,seed=seed,epochs=100,source="friend_mps_reverified",mode=mode,
                mae=measure["mae"],near_mae=measure["mae_near"],uniform_mae=measure["mae_uniform"],
                reported_mae=metric["test"]["mae"],max_test_delta=delta,
                validation_delta=abs(retest_val-score),checkpoint_sha256=metric["checkpoint_sha256"],
                training_backend=device["backend"],training_machine=device["name"],
                training_platform=device["platform"],training_torch=device["torch_version"],
                evaluation_backend="mps",evaluation_machine=local_machine,
                evaluation_torch=str(torch.__version__))


def write_csv(path,records):
    if records:
        with path.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--bundle",type=Path,required=True,help="Original local authoritative expanded friend package")
    p.add_argument("--out",type=Path,required=True,help="Separate acceptance directory; never a local fits directory")
    p.add_argument("--local-runs",type=Path,required=True,help="Current local runs.csv; checks formal overlap")
    p.add_argument("--local-calibration-fits",type=Path,help="Original local fits; default is the fits directory beside --local-runs")
    args=p.parse_args()
    bundle=args.bundle.resolve()
    out=args.out.resolve()
    require(out!=bundle and bundle not in out.parents,"Acceptance output must be outside the source package")
    out.mkdir(parents=True,exist_ok=True)
    sys.path[:0]=[str(bundle/"team_source"),str(bundle/"phase5")]
    from src import train
    require(torch.backends.mps.is_available(),"MPS required for the independent local checkpoint re-evaluation")
    torch.set_num_threads(4)
    source_hashes={name:sha(bundle/"team_source"/name) for name in CORE}
    sampler_digest=sha(bundle/"phase5/samplers.py")
    runner_digest=sha(bundle/"friend_run.py")
    machine=subprocess.run(["sysctl","-n","machdep.cpu.brand_string"],capture_output=True,text=True).stdout.strip() or platform.machine()
    sourceid=sha(args.archive)
    dest=out/("accepted_"+sourceid)
    with (out/".verify_return.lock").open("a") as lock, tempfile.TemporaryDirectory(dir=out,prefix=".validating-") as temp:
        fcntl.flock(lock,fcntl.LOCK_EX)
        stage=Path(temp)/"accepted"
        stage.mkdir()
        work,control=unpack(args.archive,stage,bundle)
        require(sha(args.archive)==sourceid,"Archive changed during verification; retry once copying has finished")
        existing=dest.exists()
        if existing:
            require(dest.is_dir() and read(dest/"acceptance.json")["archive_sha256"]==sourceid,"Existing return differs")
        local_records=rows(args.local_runs)
        local={key(r):r for r in local_records}
        require(len(local)==len(local_records),"Local run ledger has duplicate cells")
        if not existing:
            require(not (work.keys() & local.keys()),"Returned formal cells overlap already completed local runs")
            for old in out.glob("accepted_*/verified_formal.csv"):
                require(work.keys().isdisjoint(key(r) for r in rows(old)),"Formal cells overlap another accepted return")
        data={}
        formal=[]
        calibration=[]
        original_predict=train.predict
        for is_control,items in [(True,control),(False,work)]:
            for cell in sorted(items):
                shape,k,method,seed=cell
                if shape not in data:
                    data[shape]=load_input(bundle,shape)
                # Match the established K512 validation protocol without requiring a large temporary allocation.
                train.predict=(original_predict if k<512 else
                               lambda model,x,device: original_predict(model,x,device,batch_size=1024))
                result=check_one(stage/fit_path(cell,is_control),cell,"calibration" if is_control else "formal",
                                 data[shape],source_hashes,sampler_digest,runner_digest,machine)
                if is_control:
                    ref=local.get(cell)
                    require(ref is not None,"Missing local independently trained calibration cell")
                    reference_root=args.local_calibration_fits or args.local_runs.parent/"fits"
                    reference_dir=reference_root/Path(fit_path(cell,False)).name
                    baseline=read(reference_dir/"metrics.json")
                    returned=read(stage/fit_path(cell,True)/"metrics.json")
                    for field in ("shape_id","config","dataset_version","source_sha256","sampler_sha256","input_sha256","anchor_indices"):
                        require(baseline[field]==returned[field],f"Local calibration differs on {field}")
                    require(baseline["checkpoint_sha256"]==sha(reference_dir/"best.pt"),"Local calibration weights changed")
                    original_mae=float(baseline["test"]["mae"])
                    require(original_mae>0 and abs(float(ref["mae"])-original_mae)<=1e-12,"Local calibration ledger disagrees")
                    signed=result["mae"]-original_mae
                    result.update(local_training_reference_mae=original_mae,
                                  independent_training_mae_difference=signed,
                                  independent_training_relative_change_pct=100*signed/original_mae,
                                  independent_training_within_eval_epsilon=(abs(signed)<=TOL),
                                  local_training_checkpoint_sha256=baseline["checkpoint_sha256"])
                    calibration.append(result)
                else:
                    formal.append(result)
                print(f"{'Calibration' if is_control else 'Formal'} {cell} restored; max difference {result['max_test_delta']:.3g}",
                      flush=True)
        write_csv(stage/"verified_formal.csv",formal)
        write_csv(stage/"verified_calibration.csv",calibration)
        receipt=dict(archive_sha256=sourceid,assignment_sha256=sha(bundle/"assigned_friend.csv"),
                     torch_version=str(torch.__version__),evaluation_platform=platform.platform(),
                     evaluation_backend="mps",verified_formal=len(formal),verified_calibration=len(calibration),
                     local_overlap_checked=bool(args.local_runs),score_tolerance=TOL,
                     source_hashes=source_hashes,sampler_sha256=sampler_digest,runner_sha256=runner_digest,
                     calibration_note="The 1e-6 tolerance checks re-evaluation of the SAME weights; independent training differences are reported separately and are not an equivalence test.",
                     source_interpretation="Independent MPS re-evaluation of returned weights. Training hardware and software remain separately recorded. Calibration cells are not formal replicates.")
        receipt["verified_tables_sha256"]={p.name:sha(p) for p in stage.glob("verified_*.csv")}
        write(stage/"acceptance.json",receipt)
        if existing:
            for f in (stage/"return_manifest.json",stage/"assigned_friend.csv"):
                require(sha(f)==sha(dest/f.name),"Existing receipt does not match")
            for name,digest in read(stage/"return_manifest.json")["files"].items():
                require((dest/name).is_file() and sha(dest/name)==digest,f"Published copy differs: {name}")
            previous_receipt=read(dest/"acceptance.json")
            require(previous_receipt["assignment_sha256"]==receipt["assignment_sha256"] and
                    previous_receipt["verified_formal"]==len(formal) and previous_receipt["verified_calibration"]==len(calibration),
                    "Existing receipt has different verification scope")
            published=previous_receipt["verified_tables_sha256"]
            require(set(published)==set(receipt["verified_tables_sha256"]),"Prior verified table list differs")
            for name,expected in published.items():
                require(sha(dest/name)==expected,f"Published verification table changed: {name}")
            prior={key(r):r for r in rows(dest/"verified_formal.csv")}
            require(set(prior)==set(work) and all(prior[key(r)]["checkpoint_sha256"]==r["checkpoint_sha256"]
                    and abs(float(prior[key(r)]["mae"])-r["mae"])<=TOL for r in formal),"Prior formal table differs")
            print(f"Existing verified result confirmed: {dest}")
        else:
            stage.rename(dest)
            print(f"Verified {len(formal)} formal and {len(calibration)} calibration fits: {dest}")


if __name__=="__main__":
    main()
