"""Post hoc experiment matching the four objects in the paired anchor study."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from anchors import refine, farthest_point_sampling
from src.models import MoESDF
from src.run_sweep import MOE_BASE
from src.train import dataset_path_for_shape, load_dataset, set_seed, train_model, evaluate

def run(root, out, device):
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    records = []
    for shape in ['100028', '101636', '509312', '48495']:
        data, meta, version = load_dataset(root, dataset_path_for_shape(root, shape))
        for field, digest in meta['array_sha256'].items():
            if hashlib.sha256(data[field].tobytes()).hexdigest() != digest:
                raise ValueError(field)
        p, n = data['surface_points'], data['surface_normals']
        for seed in (42, 43, 44):
            config = dict(MOE_BASE, seed=seed, experts=128, distance_modulation=True,
                          anchor_sampling='refined', epochs=100, device=device)
            set_seed(seed)
            idx = refine(p, n, farthest_point_sampling(p, 128, seed))
            model = MoESDF(config, p[idx], n[idx]).to(device)
            initial = model.sigma().item()
            history, _, seconds = train_model(model, data, config, device, verbose=False)
            test = evaluate(model, data['x_test'], data['sdf_test'], device, data['region_test'])
            rec = dict(shape=shape, seed=seed, dataset=version, sigma_init=initial,
                       best_epoch=history['best_epoch'], val_mae=history['best_val_mae'],
                       best_sigma=model.sigma().item(), **test)
            print(shape, seed, round(seconds, 1), test['mae'], flush=True)
            records.append(rec)
            (out / f'{shape}_{seed}.json').write_text(json.dumps(dict(
                config=config, data_hashes=meta['array_sha256'], torch=torch.__version__,
                history=history, metrics=rec), indent=2, allow_nan=False))
            pd.DataFrame(records).to_csv(out/'fits.csv', index=False)
    print(pd.DataFrame(records).groupby('shape')[['mae','mae_near']].mean())

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--out', type=Path, default=Path(__file__).parent/'refined')
    parser.add_argument('--device', default='mps')
    args = parser.parse_args()
    run(args.root.resolve(), args.out, args.device)
