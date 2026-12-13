"""Check the public sampling API against the published trained models, on CPU."""
import argparse
from contextlib import ExitStack
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import torch
from anchor_sampling import sample
from samplers import select_indices
from guide_audit import extra_samplers


def require(ok, message):
    if not ok:
        raise ValueError(message)


def raw_indices(points, normals, k, method, seed):
    if method in extra_samplers.METHODS:
        return extra_samplers.select_indices(points,normals,k,method,seed)
    return select_indices(points,k,method,seed)


def main():
    phase = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=phase/"budget_sweep/neural/models")
    parser.add_argument("--scope", choices=("base","all"), default="all")
    parser.add_argument("--extension-models", type=Path, default=phase/"guide_audit/extension_training/models")
    parser.add_argument("--team-source", type=Path, default=phase/"budget_sweep/neural/provenance/source/team_source")
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.team_source.resolve()))
    from src.models import MoESDF
    torch.set_num_threads(2)
    methods = ("fps", "random", "poisson", "d2")
    if args.scope == "all":
        methods += extra_samplers.METHODS
    budgets = (32, 64, 128, 256, 512)
    measured = 0
    shapes = set()
    with ExitStack() as stack:
        archives = {}
        for k in budgets:
            archives[k,False] = stack.enter_context(zipfile.ZipFile(args.models/f"models_K{k}.zip"))
            if args.scope == "all":
                archives[k,True] = stack.enter_context(zipfile.ZipFile(args.extension_models/f"models_K{k}.zip"))
        for meta_path in sorted(args.processed.glob("*/metadata.json")):
            meta = json.loads(meta_path.read_text())
            shape = str(meta["shape_id"])
            require(shape not in shapes, f"Duplicate shape: {shape}")
            shapes.add(shape)
            with np.load(meta_path.with_name("samples.npz"), allow_pickle=False) as arrays:
                points, normals = arrays["surface_points"], arrays["surface_normals"]
                queries = torch.from_numpy(arrays["x_test"][:4])
            for field,data in (("surface_points",points),("surface_normals",normals)):
                require(hashlib.sha256(data.tobytes()).hexdigest()==meta["array_sha256"][field],f"Wrong data: {shape}/{field}")
            for k in budgets:
                for method in methods:
                    archive = archives[k,method in extra_samplers.METHODS]
                    p,n = sample(points, normals, k, method=method, seed=42)
                    ids = raw_indices(points, normals, k, method, 42)
                    require(ids.shape == (k,) and len(set(ids)) == k and ids.min() >= 0 and ids.max() < len(points), "Invalid indices")
                    require(np.array_equal(points[ids],p) and np.array_equal(normals[ids],n), "Position/normal order mismatch")
                    require(p.dtype == points.dtype and n.dtype == normals.dtype, "Input dtype changed")
                    prefix = f"{shape}_K{k}_s42_{method}"
                    checkpoint = torch.load(io.BytesIO(archive.read(prefix+"/best.pt")),map_location="cpu",weights_only=True)
                    state = checkpoint["model_state"]
                    normal = torch.from_numpy(n)
                    unit = normal/normal.norm(dim=1,keepdim=True)
                    require(torch.equal(state["anchors"],torch.from_numpy(p)) and torch.equal(state["normals"],unit),
                            f"Mismatch with trained expert buffers: {prefix}")
                    model = MoESDF(checkpoint["config"],p,n).eval()
                    model.load_state_dict(state,strict=True)
                    with torch.inference_mode():
                        prediction = model(queries)
                    require(prediction.shape == (4,1) and torch.isfinite(prediction).all(), f"Invalid predictions: {prefix}")
                    measured += 1
    require(len(shapes)==13 and measured==13*len(budgets)*len(methods), "Incomplete grid")
    small_points = np.array([[0,0,0],[0,0,0],[0,1,0]], dtype=float)
    small_normals = np.eye(3, dtype=np.float32)
    for k in (1, len(small_points)):
        for method in methods:
            ids = raw_indices(small_points, small_normals, k, method, 43)
            p,n = sample(small_points,small_normals,k,method=method,seed=43)
            require(np.array_equal(p,small_points[ids]) and np.array_equal(n,small_normals[ids]), "Duplicate coordinate pairing")
    default = sample(small_points,small_normals,2)
    fps = sample(small_points,small_normals,2,method="fps",seed=42)
    require(all(np.array_equal(a,b) for a,b in zip(default,fps)), "Default is not seeded FPS")
    receipt = {"trained_cells":measured,"shapes":len(shapes),"budgets":list(budgets),"methods":list(methods),
               "training_seed":42,"all_saved_positions_exact":True,"all_saved_normalized_normals_exact":True,
               "all_input_dtypes_preserved":True,"distinct_indices_checked":True,
               "duplicate_coordinate_order_checked":True,"min_and_max_k_checked":True,
               "trained_models_instantiated":measured,"finite_queries_per_model":4,
               "default_method_and_seed_checked":True,"evaluator_device":"cpu"}
    if args.receipt:
        args.receipt.write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt))


if __name__=="__main__":
    main()
