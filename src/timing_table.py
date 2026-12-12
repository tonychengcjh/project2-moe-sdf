"""Query time of every model family in the report, measured on one machine in one session.

The per-run query_ms values in the sweep CSVs come from four different machines (RTX 4060, Apple M2, M3 and M5,
CPU and GPU), so they cannot be compared across tables. This script rebuilds each model at K = 256 with the
configurations of the sweeps and times it here. Timing depends on the architecture only, not on the trained
weights, so untrained models are used.

Protocol (the same as src/efficient_benchmark.py): 8,192 uniform queries in [-1, 1]^3, 3 warm-up calls, median of
20 synchronized calls. The whole table is measured in two passes; the reported value is the smaller median of the
two passes and the spread column is the relative difference between them, a check for thermal throttling.

Models
  mlp_matched_k256   coordinate MLP with the parameter budget of the K = 256 MoE (run_sweep)
  mlp_256            3 x 256 coordinate MLP (run_sweep)
  moe_k256           plain attention MoE, brute force over all experts (run_sweep)
  moe_mod_k256       distance-modulated MoE, brute force (run_sweep; the main model)
  moe_mod top-32/64  the same model evaluating only its k largest-logit experts (efficient.TopKMoE)
  compact            Wendland compact-support kernel, brute force and top-8 (attention_ablation)
  moe_sep_k256       separable residual, exact softmax (efficient_sweep)
  moe_favor r=128/512 separable residual with FAVOR+ linear attention (efficient_sweep)

Output: results/final/timing.csv and results/final/timing_machine.json

Command line (from the project root, on an otherwise idle machine on mains power):
    python -m src.timing_table [--shape 100028] [--devices cpu mps]
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.attention_ablation import VARIANTS as KERNEL_VARIANTS
from src.efficient import TopKMoE
from src.efficient_sweep import VARIANTS as EFFICIENT_VARIANTS
from src.models import build_model, count_parameters
from src.run_sweep import model_configs
from src.train import dataset_path_for_shape, load_dataset, synchronize

OUT = Path('results') / 'final'
BATCH = 8192
SEED = 42


def median_ms(fn, device, repeats=20, warmup=3):
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        times = []
        for _ in range(repeats):
            synchronize(device)
            t0 = time.perf_counter()
            fn()
            synchronize(device)
            times.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(times))


def build_all(data, device):
    """{name: (model, family)} with every model moved to device and in eval mode."""
    torch.manual_seed(0)
    sweep = model_configs(data)
    models = {}
    for name in ('mlp_matched_k256', 'mlp_256', 'moe_k256', 'moe_mod_k256'):
        models[name] = build_model(dict(sweep[name][1], seed=SEED), data)
    for k in (32, 64):
        models[f'moe_mod_k256 top-{k}'] = TopKMoE(models['moe_mod_k256'], k)
    compact = build_model(dict(KERNEL_VARIANTS['compact'][1], seed=SEED), data)
    models['compact_k256'] = compact
    models['compact_k256 top-8'] = TopKMoE(compact, 8)
    for name, (_, config) in EFFICIENT_VARIANTS.items():
        models[name] = build_model(dict(config, seed=SEED, device=device), data)
    return {name: model.to(device).eval() for name, model in models.items()}


def measure(data, device, passes=2):
    x = torch.rand(BATCH, 3, generator=torch.Generator().manual_seed(SEED)).to(device) * 2 - 1
    models = build_all(data, device)
    results = {name: [] for name in models}
    for p in range(passes):
        for name, model in models.items():
            ms = median_ms(lambda: model(x), device)
            results[name].append(ms)
            print(f'pass {p + 1} {device:4s} {name:24s} {ms:9.3f} ms', flush=True)
            time.sleep(1.0)
    rows = []
    for name, model in models.items():
        values = results[name]
        rows.append({'device': device, 'model': name, 'parameters': count_parameters(model),
                     'query_ms': min(values), 'pass_spread': max(values) / min(values) - 1,
                     **{f'pass{i + 1}_ms': v for i, v in enumerate(values)}})
    frame = pd.DataFrame(rows)
    reference = frame.loc[frame['model'] == 'mlp_matched_k256', 'query_ms'].item()
    frame['over_matched_mlp'] = frame['query_ms'] / reference
    return frame


def main():
    available = ['cpu'] + (['mps'] if torch.backends.mps.is_available() else []) + \
        (['cuda'] if torch.cuda.is_available() else [])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--shape', default='100028', help='Dataset that supplies the anchors (timing does not depend on it)')
    ap.add_argument('--devices', nargs='+', default=available)
    args = ap.parse_args()
    data, _, version = load_dataset(Path('.'), dataset_path_for_shape(Path('.'), args.shape))
    frame = pd.concat([measure(data, device) for device in args.devices], ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / 'timing.csv', index=False, float_format='%.6g')
    machine = {'machine': platform.machine(), 'processor': platform.processor(), 'platform': platform.platform(),
               'python': platform.python_version(), 'torch': torch.__version__, 'devices': args.devices,
               'data_version': version, 'batch': BATCH, 'date': time.strftime('%Y-%m-%d %H:%M')}
    (OUT / 'timing_machine.json').write_text(json.dumps(machine, indent=2))
    print(frame[['device', 'model', 'parameters', 'query_ms', 'over_matched_mlp', 'pass_spread']]
          .to_string(index=False, float_format=lambda v: f'{v:.3g}'))


if __name__ == '__main__':
    main()
