"""Re-evaluate saved best checkpoints against the original held-out split."""
import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch


def records(out, archives):
    for phase in (1, 2):
        with zipfile.ZipFile(archives/f"phase{phase}-records.zip") as archive:
            for name in archive.namelist():
                if name.endswith("/metrics.json") and "_K128_s42_" in name:
                    if phase == 1 or "/auto/" in name:
                        yield json.loads(archive.read(name)), io.BytesIO(
                            archive.read(name.replace("metrics.json","best.pt")))
    for path in (out/"fits").glob("*/metrics.json"):
        yield json.loads(path.read_text()), path.with_name("best.pt")


def main():
    parser = argparse.ArgumentParser()
    for name in ("repo", "out", "archives"):
        parser.add_argument("--"+name, required=True, type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo))
    from src.models import build_model
    from src.train import dataset_path_for_shape, evaluate, load_dataset
    checked = []
    for reference, source in records(args.out, args.archives):
        shape = str(reference["shape_id"])
        data, _, version = load_dataset(repo, dataset_path_for_shape(repo,shape))
        assert version == reference["dataset_version"]
        state = torch.load(source, map_location="cpu", weights_only=True)
        cfg = state["config"]
        assert cfg == reference["config"] and state["epoch"] == reference["best_epoch"]
        model = build_model(cfg, data).to("mps")
        model.load_state_dict(state["model_state"])
        test = evaluate(model, data["x_test"], data["sdf_test"], "mps", data["region_test"])
        diff = max(abs(test[k]-reference["test"][k]) for k in test)
        assert np.isfinite(diff) and diff < 1.e-6, (shape, cfg["anchor_sampling"], diff)
        checked.append(dict(shape=shape, method=cfg["anchor_sampling"], max_abs_diff=diff))
    assert len({(row["shape"],row["method"]) for row in checked}) == len(checked) == 22
    output=dict(count=len(checked), metrics=list(test), tolerance=1.e-6,
                max_abs_diff=max(row["max_abs_diff"] for row in checked), runs=checked)
    (args.out/"checkpoint_checks.json").write_text(json.dumps(output,indent=2)+"\n")
    print(f"Re-evaluated {len(checked)} best checkpoints; max absolute difference {output['max_abs_diff']:.3g}")


if __name__ == "__main__":
    main()
