"""Portable runner for the assigned shape/K/sampler cells. Invoke from the handoff bundle."""
import argparse
import contextlib
import csv
import hashlib
import json
import fcntl
import platform
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

SOURCE = {
    "src/models.py": "fcd63e8ed687409c60b965d0c61fdaa701e28601b17c8d60c4645d4da31ac838",
    "src/train.py": "579b49268592cd7d999a04e65f6b0b277c89543f157fb8aed62a1e9481c59765",
    "src/run_sweep.py": "29809233a1bc7c6de652b4ec8a843561be2f05d7b82bbcb4f9a5ae363a5ff82b",
}
SAMPLER = "1fa4bfaf8020c5544017e3e76ba1db65f8bc242e91bb29110061e7357c517661"
METHODS = {"fps", "random", "d2", "poisson"}
ROOTS = {"formal": "results", "smoke": "smoke", "calibration": "calibration"}


@dataclass(frozen=True)
class Cell:
    shape: str
    k: int
    method: str
    seed: int
    epochs: int

    @property
    def name(self):
        return f"{self.shape}_K{self.k}_s{self.seed}_{self.method}"


def tasks(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"shape", "k", "method", "seed", "epochs"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing task columns: {path.name}")
        rows = [Cell(row["shape"].strip(), int(row["k"]), row["method"].strip(),
                     int(row["seed"]), int(row["epochs"])) for row in reader]
    if not rows or len(rows) != len({r.name for r in rows}):
        raise ValueError(f"Empty or duplicate assignments in {path.name}")
    for r in rows:
        if (not re.fullmatch(r"[a-zA-Z0-9]+", r.shape) or r.method not in METHODS
                or r.k not in (32, 64, 128, 256, 512) or r.seed != 42 or r.epochs != 100):
            raise ValueError(f"Invalid cell: {r}")
    return rows


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, record):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


@contextlib.contextmanager
def lock(path):
    """The same stable file is reused across restarts; the OS releases it on exit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def log(folder, message):
    line = datetime.now(timezone.utc).isoformat(timespec="seconds") + " " + message
    with (folder/"training.log").open("a", encoding="utf-8") as handle:
        handle.write(line+"\n")
    print(line, flush=True)


def device_info(requested, mode, torch, np):
    mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    device = "mps" if requested == "auto" else requested
    if device == "cpu" and mode != "smoke":
        raise ValueError("The formal and calibration protocols require Apple MPS. CPU is only available for smoke.")
    if device == "mps" and not mps:
        raise RuntimeError("Apple MPS is unavailable. Check the arm64 environment; CPU is only available for smoke.")
    name = platform.machine()
    if device == "mps":
        try:
            chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                          text=True, timeout=3).strip()
            name = chip or name
        except (OSError, subprocess.SubprocessError):
            pass
    return dict(backend=device, name=name, platform=platform.system(), os_release=platform.release(),
                architecture=platform.machine(),
                python_version=platform.python_version(), torch_version=str(torch.__version__),
                numpy_version=np.__version__, cpu_threads=4)


def check_artifacts(folder, cell, mode):
    """Check persisted files before skipping a cell or including it in the return ZIP."""
    m = read(folder/"metrics.json")
    hist = read(folder/"history.json")
    cfg = m["config"]
    expected = (cell.shape, cell.k, cell.method, cell.seed, cell.epochs, mode)
    actual = (m["shape_id"], cfg["experts"], cfg["anchor_sampling"], cfg["seed"], cfg["epochs"], m["mode"])
    if expected != actual or cfg["device"] != m["device_info"]["backend"]:
        raise ValueError(f"Wrong task in {folder}")
    if hist["epoch"] != list(range(1, cell.epochs+1)) or any(
        len(hist[name]) != cell.epochs for name in ("val_mae", "val_mse", "train_loss", "seconds")
    ):
        raise ValueError(f"Incomplete epoch history: {folder}")
    if (hist["best_epoch"] != m["best_epoch"] or hist["val_mae"].index(min(hist["val_mae"]))+1 != m["best_epoch"]
            or min(hist["val_mae"]) != m["val_mae"] or hist["best_val_mae"] != m["val_mae"]
            or not 0 <= m["reload_max_abs_difference"] < 1e-6):
        raise ValueError(f"Best-checkpoint validation failed: {folder}")
    if m["checkpoint_sha256"] != sha(folder/"best.pt") or m["history_sha256"] != sha(folder/"history.json"):
        raise ValueError(f"Checkpoint or history checksum mismatch: {folder}")
    return m


def load_shape(folder, np):
    meta = read(folder/"metadata.json")
    with np.load(folder/"samples.npz", allow_pickle=False) as z:
        data = dict(z)
    hashes = {name: hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest() for name,arr in data.items()}
    if hashes != meta["array_sha256"]:
        raise ValueError(f"Sample array checksum mismatch: {folder.name}")
    for split,n in (("train",32768), ("val",8192), ("test",8192)):
        if data["x_"+split].shape != (n,3) or data["sdf_"+split].shape != (n,1):
            raise ValueError(f"Nonstandard split {split}: {folder.name}")
    if data["surface_points"].shape != (4096,3) or data["surface_normals"].shape != (4096,3):
        raise ValueError(f"Nonstandard candidates: {folder.name}")
    return data, hashes


def run_cell(cell, mode, folder, version, data, hashes, info, dependencies):
    import numpy as np
    import torch
    from samplers import select_indices
    from src.models import MoESDF
    from src.run_sweep import MOE_BASE
    from src import train
    from functools import partial

    device = info["backend"]
    cfg = dict(MOE_BASE, experts=cell.k, anchor_sampling=cell.method, seed=cell.seed,
               device=device, epochs=cell.epochs, distance_modulation=True)
    ids = np.asarray(select_indices(data["surface_points"], cell.k, cell.method, cell.seed), dtype="<i8")
    if (ids.shape != (cell.k,) or len(np.unique(ids)) != cell.k or ids.min()<0
            or ids.max()>=len(data["surface_points"])):
        raise ValueError(f"Invalid anchor indices: {cell.name}")
    identity = dict(dataset_version=version, input_sha256=hashes, config=cfg, anchor_indices=ids.tolist(),
                    anchor_sha256=hashlib.sha256(ids.tobytes()).hexdigest(), shape_id=cell.shape, mode=mode,
                    source_sha256=SOURCE, sampler_sha256=SAMPLER, device_info=info, runner_sha256=dependencies)
    target = folder/"fits"/cell.name
    target.mkdir(parents=True, exist_ok=True)
    if (target/"metrics.json").is_file():
        prev = check_artifacts(target,cell,mode)
        if any(prev.get(k) != v for k,v in identity.items()):
            raise ValueError(f"Completed record uses a different input, backend or protocol: {cell.name}")
        log(folder, "SKIP verified " + cell.name)
        return

    log(folder, f"START {cell.name} ({device}, {cell.epochs} epochs)")
    anchors, normals = data["surface_points"][ids], data["surface_normals"][ids]
    train.set_seed(cell.seed)
    model = MoESDF(cfg, anchors, normals).to(device)
    sigma = float(model.sigma().detach().mean().cpu())
    # Match the team's K=512 evaluation chunk size without changing training batches.
    predict = train.predict
    if cell.k == 512:
        train.predict = partial(predict, batch_size=1024)
    try:
        def report(epoch, _model):
            if epoch % 10 == 0:
                log(folder, f"EPOCH {cell.name} {epoch}/{cell.epochs}")
        tmp_weight = target/"best.inprogress.pt"
        hist, _, seconds = train.train_model(model, data, cfg, device, tmp_weight,
                                            {"dataset_version":version}, verbose=False, epoch_callback=report)
        ref = train.evaluate(model, data["x_test"], data["sdf_test"], device, data["region_test"])
        state = torch.load(tmp_weight, map_location="cpu", weights_only=True)
        if state["config"] != cfg or state["epoch"] != hist["best_epoch"] or state["val_mae"] != min(hist["val_mae"]):
            raise ValueError(f"Best checkpoint differs from validation history: {cell.name}")
        restored_model = MoESDF(cfg, anchors, normals).to(device)
        restored_model.load_state_dict(state["model_state"])
        metrics = train.evaluate(restored_model, data["x_test"], data["sdf_test"], device, data["region_test"])
        diff = max(abs(ref[k]-metrics[k]) for k in metrics)
        if not np.isfinite(list(metrics.values())).all() or not 0 <= diff < 1e-6:
            raise ValueError(f"Restored test metrics differ: {cell.name}")
        tmp_weight.replace(target/"best.pt")
        save(target/"history.json",hist)
        record=dict(**identity, torch_version=info["torch_version"], sigma_init=sigma, train_seconds=seconds,
                    best_epoch=hist["best_epoch"], val_mae=hist["best_val_mae"], test=metrics,
                    reload_max_abs_difference=diff, history_sha256=sha(target/"history.json"),
                    checkpoint_sha256=sha(target/"best.pt"))
        save(target/"metrics.json",record)
        check_artifacts(target,cell,mode)
        log(folder, f"DONE {cell.name} test_MAE={metrics['mae']:.9g} reload_delta={diff:.3g}")
    finally:
        train.predict = predict


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent, help="Unpacked bundle directory")
    p.add_argument("--mode", choices=ROOTS, default="formal")
    p.add_argument("--device", choices=("auto","mps","cpu"), default="auto",
                   help="Formal and calibration use Apple MPS; smoke can explicitly use CPU")
    p.add_argument("--smoke-epochs", type=int, choices=range(1,6), default=1)
    args=p.parse_args()
    root=args.root.resolve()
    repo=root/"team_source"
    if {n:sha(repo/n) for n in SOURCE} != SOURCE or sha(root/"phase5/samplers.py") != SAMPLER:
        raise ValueError("Bundle source differs from the verified experiment")
    sys.path[:0]=[str(repo),str(root/"phase5")]
    import torch
    import numpy as np
    torch.set_num_threads(4)
    info=device_info(args.device,args.mode,torch,np)
    rows=tasks(root/("calibration.csv" if args.mode=="calibration" else "assigned_friend.csv"))
    if args.mode=="smoke":
        representative=min(rows,key=lambda r:r.k)
        rows=[Cell(representative.shape,representative.k,representative.method,representative.seed,args.smoke_epochs)]
    dest=root/ROOTS[args.mode]
    if args.mode=="smoke":
        dest=dest/f"{info['backend']}_{args.smoke_epochs}ep"
    folders={}
    for path in (root/"data/processed").glob("*/metadata.json"):
        sid=str(read(path)["shape_id"])
        if sid in folders:
            raise ValueError(f"Duplicate dataset versions for {sid}")
        folders[sid]=path.parent
    missing={r.shape for r in rows}-set(folders)
    if missing:
        raise FileNotFoundError(f"Missing assigned data: {sorted(missing)}")
    with lock(dest/".run.lock"):
        log(dest, f"BATCH {args.mode} {len(rows)} cells {info['backend']} {info['torch_version']}")
        runner_digest=sha(Path(__file__))
        loaded=None
        for cell in rows:
            if cell.shape != loaded:
                data, hashes=load_shape(folders[cell.shape],np)
                loaded=cell.shape
            run_cell(cell,args.mode,dest,folders[cell.shape].name,data,hashes,info,runner_digest)
        log(dest,"BATCH COMPLETE")


if __name__=="__main__":
    main()
