"""Extend the original K=128 paired training protocol to the seven remaining meshes."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

NEW_SHAPES = ("49208", "66479", "101341", "255522", "278455", "789077", "1336194")
SOURCE = {
    "src/models.py": "fcd63e8ed687409c60b965d0c61fdaa701e28601b17c8d60c4645d4da31ac838",
    "src/train.py": "579b49268592cd7d999a04e65f6b0b277c89543f157fb8aed62a1e9481c59765",
    "src/run_sweep.py": "29809233a1bc7c6de652b4ec8a843561be2f05d7b82bbcb4f9a5ae363a5ff82b",
}


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    for name, expected in SOURCE.items():
        if hashlib.sha256((repo/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Team code differs from historical protocol: {name}")
    sys.path.insert(0, str(repo))
    from src.models import build_model
    from src.run_sweep import MOE_BASE
    from src.train import dataset_path_for_shape, evaluate, load_dataset, set_seed, train_model
    if not torch.backends.mps.is_available():
        raise RuntimeError("Original paired runs used the MPS backend")
    torch.set_num_threads(4)
    for shape in NEW_SHAPES:
        data, meta, version = load_dataset(repo, dataset_path_for_shape(repo, shape))
        for key, digest in meta["array_sha256"].items():
            if hashlib.sha256(data[key].tobytes()).hexdigest() != digest:
                raise ValueError(f"Input changed: {shape} {key}")
        for method in ("random", "fps"):
            run = args.out / f"{shape}_K128_s42_{method}"
            run.mkdir(parents=True, exist_ok=True)
            config = dict(MOE_BASE, experts=128, anchor_sampling=method, device="mps",
                          seed=42, epochs=100, distance_modulation=True)
            record = run/"metrics.json"
            if record.exists():
                prior = json.loads(record.read_text())
                if prior["config"] != config or prior["dataset_version"] != version:
                    raise ValueError(f"Existing result has different inputs: {run}")
                continue
            set_seed(42)
            model = build_model(config, data).to("mps")
            sigma = float(model.sigma().detach().mean().cpu())
            print(f"Training {run.name}", flush=True)
            history, _, seconds = train_model(model, data, config, "mps", run/"best.pt",
                                              {"dataset_version":version}, verbose=False)
            test = evaluate(model, data["x_test"], data["sdf_test"], "mps", data["region_test"])
            if len(history["epoch"]) != 100 or not np.isfinite(list(test.values())).all():
                raise ValueError("Incomplete training")
            save(run/"history.json", history)
            save(record, dict(shape_id=shape, config=config, dataset_version=version,
                              input_hashes=meta["array_sha256"], source_hashes=SOURCE,
                              torch_version=str(torch.__version__), train_seconds=seconds,
                              best_epoch=history["best_epoch"], val_mae=history["best_val_mae"],
                              sigma_init=sigma, test=test))
            print(f"Finished {run.name}: MAE {test['mae']:.7f}, {seconds:.1f} seconds", flush=True)
            del model
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
