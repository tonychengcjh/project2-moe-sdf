"""Verify that passing indices directly to MoESDF preserves historical baselines."""

import argparse
import json
import sys
from pathlib import Path

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--processed", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    repo = a.repo.resolve()
    sys.path[:0] = [str(repo), str(Path(__file__).resolve().parents[1])]
    from src.models import MoESDF, build_model
    from src.train import discover_datasets, load_dataset, set_seed
    from src.run_sweep import MOE_BASE
    from samplers import select_indices

    torch.set_num_threads(2)
    rows = []
    for s in discover_datasets(repo, [a.processed.resolve()]):
        data, _, version = load_dataset(repo, s["samples_path"])
        for method in ("random", "fps"):
            cfg = dict(
                MOE_BASE,
                experts=128,
                anchor_sampling=method,
                device="mps",
                seed=42,
                epochs=100,
                distance_modulation=True,
            )
            set_seed(42)
            team = build_model(cfg, data).state_dict()
            indices = select_indices(data["surface_points"], 128, method, 42)
            set_seed(42)
            shared = MoESDF(
                cfg, data["surface_points"][indices], data["surface_normals"][indices]
            ).state_dict()
            if team.keys() != shared.keys() or any(
                not torch.equal(team[k], shared[k]) for k in team
            ):
                raise ValueError(f"Initialized model mismatch for {version}/{method}")
            rows.append(
                dict(version=version, method=method, identical_tensors=len(team))
            )
    if not rows:
        raise ValueError("No shapes found")
    a.out.write_text(json.dumps(rows, indent=2) + "\n")
    print(
        f"Verified bitwise-identical initialization for {len(rows)} baseline configurations."
    )


if __name__ == "__main__":
    main()
