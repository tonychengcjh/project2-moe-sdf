"""Train paired K=128 MoEs with the original team code and shared sampling rules."""

import argparse
import fcntl
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

SOURCE_HASHES = {
    "src/models.py": "fcd63e8ed687409c60b965d0c61fdaa701e28601b17c8d60c4645d4da31ac838",
    "src/train.py": "579b49268592cd7d999a04e65f6b0b277c89543f157fb8aed62a1e9481c59765",
    "src/run_sweep.py": "29809233a1bc7c6de652b4ec8a843561be2f05d7b82bbcb4f9a5ae363a5ff82b",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def run_one(target, data, key, shape, method, hashes):
    from src.models import MoESDF
    from src.run_sweep import MOE_BASE
    from src.train import evaluate, set_seed, train_model
    from samplers import select_indices

    cfg = dict(
        MOE_BASE,
        experts=128,
        anchor_sampling=method,
        device="mps",
        seed=42,
        epochs=100,
        distance_modulation=True,
    )
    run = target / f"{shape}_K128_s42_{method}"
    run.mkdir(parents=True, exist_ok=True)
    mfile, hfile, weights = run / "metrics.json", run / "history.json", run / "best.pt"
    ids = np.asarray(select_indices(data["surface_points"], 128, method, 42))
    if ids.shape != (128,) or len(set(ids.tolist())) != 128:
        raise ValueError(f"Sampler returned invalid indices for {run.name}")
    anchors = data["surface_points"][ids]
    normals = data["surface_normals"][ids]
    checks = dict(
        dataset_version=key,
        input_sha256=hashes,
        config=cfg,
        anchor_indices=ids.tolist(),
        source_sha256=SOURCE_HASHES,
        sampler_sha256=sha(Path(__file__).resolve().parents[1] / "samplers.py"),
    )
    if mfile.exists():
        prev = json.loads(mfile.read_text())
        if (
            any(prev[k] != v for k, v in checks.items())
            or not hfile.exists()
            or not weights.exists()
        ):
            raise RuntimeError(f"Existing fit differs from requested protocol: {run}")
        if prev["checkpoint_sha256"] != sha(weights):
            raise ValueError(f"Saved weights changed: {weights}")
        return
    print("START", run.name, flush=True)
    set_seed(42)
    model = MoESDF(cfg, anchors, normals).to("mps")
    sigma = float(model.sigma().detach().mean().cpu())
    history, _, seconds = train_model(
        model, data, cfg, "mps", weights, {"dataset_version": key}, verbose=False
    )
    if len(history["epoch"]) != 100 or history["best_val_mae"] != min(
        history["val_mae"]
    ):
        raise ValueError("Unfinished trajectory or incorrect validation checkpoint")

    def test(net):
        return evaluate(
            net, data["x_test"], data["sdf_test"], "mps", data["region_test"]
        )

    metrics = test(model)
    state = torch.load(weights, weights_only=True, map_location="cpu")
    if state["config"] != cfg or state["epoch"] != history["best_epoch"]:
        raise ValueError("Stored checkpoint differs from best validation record")
    check_model = MoESDF(cfg, anchors, normals).to("mps")
    check_model.load_state_dict(state["model_state"])
    restored = test(check_model)
    delta = max(abs(metrics[k] - restored[k]) for k in metrics)
    if not np.isfinite(list(metrics.values())).all() or not delta < 1e-6:
        raise ValueError(f"Invalid test comparison: {delta}")
    write(hfile, history)
    write(
        mfile,
        dict(
            **checks,
            shape_id=shape,
            best_epoch=history["best_epoch"],
            torch_version=str(torch.__version__),
            train_seconds=seconds,
            val_mae=history["best_val_mae"],
            sigma_init=sigma,
            test=metrics,
            checkpoint_sha256=sha(weights),
            reload_max_abs_difference=delta,
        ),
    )
    print(
        f"DONE {run.name}: MAE={metrics['mae']:.8f}, restored delta={delta:.2g}, {seconds:.1f}s",
        flush=True,
    )
    del check_model, model
    torch.mps.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--methods",
        choices=("fps", "random", "poisson", "d2"),
        nargs="+",
        required=True,
    )
    parser.add_argument(
        "--shapes",
        nargs="+",
        help="Exact metadata.shape_id; default is all shapes in this processed root",
    )
    parser.add_argument(
        "--queue",
        action="store_true",
        help="Wait for an earlier batch using the same output directory",
    )
    args = parser.parse_args()
    repo = args.repo.resolve()
    for name, expected in SOURCE_HASHES.items():
        if sha(repo / name) != expected:
            raise ValueError(f"Historical team source differs: {name}")
    sys.path[:0] = [str(repo), str(Path(__file__).resolve().parents[1])]
    from src.train import discover_datasets, load_dataset

    if not torch.backends.mps.is_available():
        raise RuntimeError("Reproducing the historical fits requires MPS")
    torch.set_num_threads(4)
    shapes = discover_datasets(repo, [args.processed.resolve()])
    requested = set(args.shapes or [s["shape_id"] for s in shapes])
    selected = [s for s in shapes if s["shape_id"] in requested]
    if (
        not selected
        or len(selected) != len(requested)
        or {s["shape_id"] for s in selected} != requested
    ):
        raise ValueError("Missing or duplicated requested shapes")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".training.lock").open("a") as lock:
        fcntl.flock(
            lock, fcntl.LOCK_EX if args.queue else fcntl.LOCK_EX | fcntl.LOCK_NB
        )
        for s in selected:
            data, meta, version = load_dataset(repo, s["samples_path"])
            hashes = meta["array_sha256"]
            for k, v in hashes.items():
                if hashlib.sha256(data[k].tobytes()).hexdigest() != v:
                    raise ValueError(f"Array hash differs for {version}/{k}")
            for method in args.methods:
                run_one(args.out, data, version, s["shape_id"], method, hashes)


if __name__ == "__main__":
    main()
