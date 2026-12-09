"""Multi-shape, multi-seed comparison of MLP baselines and MoE SDF models.

For every shape, model and training seed: run_experiment (src/train.py), then the reconstruction
metrics of src/evaluation.py from the saved checkpoint, and for shape 100028 only the U-region check
(its window is specific to that shape).

Models (12 per shape and seed; the settings of handoff sections 20 and 23)
  mlp_64, mlp_128, mlp_256      MLPSDF, 3 hidden layers, softplus
  moe_k{K}, moe_mod_k{K}        MoESDF without / with distance modulation (one shared sigma), K = 64, 128, 256
  mlp_matched_k{K}              matched_mlp_config of the MoE parameter count at K (67, 74 and 87 units)
Training seeds 42, 43 and 44 set the initialization, the batch order and the first FPS anchor. Each
shape keeps one sampled dataset (preprocessing seed 42). Adam 1e-3, batch 512, 100 epochs, L1 loss.

Reconstruction grid of handoff section 24 (bounding box + 0.05, step 0.005, 30,000 surface samples).
The grid ground truth comes from banded_truth, which equals SDFQuery wherever the metrics use it.

Options --epochs (overrides the 100 epochs of every model) and --out_dir (default results/multi_shape)
run a separate sweep, e.g. the 300-epoch comparison in results/epochs300/; the accepted batch shapes
are always read from results/multi_shape/batch_preprocess*.json.

Outputs (results/multi_shape/ or --out_dir)
  runs.csv         one row per finished run; an interrupted sweep resumes and skips the
                   (shape, model, seed) combinations already present
  shapes.csv       per shape: faces, genus, grid size, Chamfer floor and grid reference
  summary.csv      per shape and model: mean and sample standard deviation over seeds;
                   shape "all": mean and standard deviation over shapes of the per-shape means
  comparisons.csv  modulated MoE against the matched MLP, the larger MLPs and the MoE without modulation:
                   shapes where its seed mean is better, better or worse by more than two standard errors
                   of the difference of the seed means, and the mean relative difference

Command line (from the project root):
    python -m src.run_sweep [--shapes 100028 789077 ...] [--seeds 42 43 44] [--models mlp_64 moe_mod_k256 ...]
    python -m src.run_sweep --summary_only [--out_dir results/epochs300]
    python -m src.run_sweep --epochs 300 --out_dir results/epochs300 --models moe_mod_k256 mlp_matched_k256 mlp_256
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from src.evaluation import (RECONSTRUCTION, load_triangles, reconstruction_for_run, reconstruction_reference,
                            u_region_for_run)
from src.models import build_model, count_parameters, matched_mlp_config
from src.train import dataset_path_for_shape, load_dataset, run_experiment

MULTI_SHAPE_DIR = Path('results') / 'multi_shape'
OUT_DIR = MULTI_SHAPE_DIR     # default output directory
U_SHAPE = '100028'
SEEDS = (42, 43, 44)
MLP_WIDTHS = (64, 128, 256)
EXPERT_COUNTS = (64, 128, 256)
VARIANTS = [f'mlp_{w}' for w in MLP_WIDTHS] + [f'{v}_k{k}' for k in EXPERT_COUNTS for v in ('moe', 'moe_mod', 'mlp_matched')]
TRAINING = {'learning_rate': 1e-3, 'batch_size': 512, 'epochs': 100, 'loss': 'l1', 'eikonal_weight': 0.0,
            'device': 'auto'}
MOE_BASE = {'model': 'moe', 'experts': 64, 'expert_feature_dim': 16, 'query_key_dim': 16, 'query_hidden_dim': 32,
            'query_hidden_layers': 2, 'residual_hidden_dim': 64, 'residual_hidden_layers': 2,
            'activation': 'softplus', 'attention': 'softmax', 'temperature': 1.0, 'distance_modulation': False,
            'per_expert_sigma': False, 'anchor_sampling': 'fps', **TRAINING}

RUN_FIELDS = ['shape_id', 'data_version', 'variant', 'label', 'seed', 'run_id', 'status', 'parameters', 'best_epoch',
              'val_mae', 'test_mae', 'test_mse', 'test_mae_uniform', 'test_mae_near', 'test_mae_near_small_sigma',
              'test_mae_near_large_sigma', 'chamfer', 'chamfer_floor', 'chamfer_truth_grid', 'chamfer_ratio',
              'volume_iou', 'components', 'true_components', 'recon_status', 'u_sign_error', 'u_components',
              'u_fill_error', 'u_iou', 'max_weight', 'effective_experts', 'sigma', 'train_seconds',
              'eval_seconds', 'query_ms', 'git_commit']
SUMMARY_METRICS = ['test_mae', 'test_mse', 'test_mae_uniform', 'test_mae_near', 'test_mae_near_small_sigma',
                   'test_mae_near_large_sigma', 'chamfer', 'chamfer_ratio', 'volume_iou', 'components',
                   'u_sign_error', 'u_components', 'u_fill_error', 'u_iou', 'max_weight', 'effective_experts',
                   'sigma', 'train_seconds', 'eval_seconds', 'query_ms']
# metric: True when larger is better
COMPARED = {'test_mae': False, 'test_mse': False, 'test_mae_near': False, 'chamfer_ratio': False,
            'volume_iou': True, 'u_sign_error': False}


# ---------------------------------------------------------------- configurations
def model_configs(data, epochs=None, eikonal_weight=None):
    """{variant: (label, config without seed)} in sweep order, with optional training overrides."""
    if epochs is not None or eikonal_weight is not None:
        overrides = {}
        if epochs is not None:
            overrides['epochs'] = int(epochs)
        if eikonal_weight is not None:
            overrides['eikonal_weight'] = float(eikonal_weight)
        return {v: (label, dict(config, **overrides))
                for v, (label, config) in model_configs(data).items()}
    configs = {f'mlp_{w}': (f'MLP {w} units', {'model': 'mlp', 'hidden_dim': w, 'hidden_layers': 3, 'skip': False,
                                               'activation': 'softplus', **TRAINING}) for w in MLP_WIDTHS}
    for k in EXPERT_COUNTS:
        moe = dict(MOE_BASE, experts=k)
        mlp = matched_mlp_config(count_parameters(build_model(dict(moe, seed=SEEDS[0]), data)), hidden_layers=3,
                                 activation='softplus', **TRAINING)
        configs[f'moe_k{k}'] = (f'MoE K={k}', moe)
        configs[f'moe_mod_k{k}'] = (f'MoE modulated K={k}', dict(moe, distance_modulation=True))
        configs[f'mlp_matched_k{k}'] = (f"MLP matched K={k} ({mlp['hidden_dim']} units)", mlp)
    return configs


def default_shapes(root):
    """100028, then the accepted shapes of the genus-stratified and the smooth genus-0 batches."""
    shapes = [U_SHAPE]
    for name in ('batch_preprocess.json', 'batch_preprocess_smooth.json'):
        path = Path(root) / MULTI_SHAPE_DIR / name
        if path.exists():
            shapes += [str(s) for s in json.loads(path.read_text())['accepted']]
    return shapes


# ---------------------------------------------------------------- per-run evaluation
@torch.no_grad()
def attention_statistics(model, x, device, batch=4096):
    """Mean largest weight, mean effective number of experts exp(entropy) on x, learned sigma."""
    weights = torch.cat([model.attention(torch.as_tensor(x[i:i + batch], device=device)).cpu()
                         for i in range(0, len(x), batch)])
    entropy = -(weights * weights.clamp_min(1e-12).log()).sum(1)
    sigma = model.sigma()
    return {'max_weight': float(weights.max(1).values.mean()), 'effective_experts': float(entropy.exp().mean()),
            'sigma': float(sigma.mean()) if sigma is not None else ''}


def fmt(value):
    if isinstance(value, float):
        return '' if math.isnan(value) else f'{value:.6g}'
    return value


def run_one(root, shape_id, version, data, metadata, variant, label, config, seed, reference, u_cache):
    result = run_experiment(root, dict(config, seed=seed), data=data, metadata=metadata, data_version=version,
                            verbose=False)
    run_id, test, row = result['row']['run_id'], result['test'], result['row']
    start = time.perf_counter()
    recon = reconstruction_for_run(root, run_id, reference_cache={version: reference})
    out = {'shape_id': shape_id, 'data_version': version, 'variant': variant, 'label': label, 'seed': seed,
           'run_id': run_id, 'status': 'ok', 'parameters': row['parameters'], 'best_epoch': row['best_epoch'],
           'val_mae': row['val_mae'], 'train_seconds': row['train_seconds'], 'query_ms': row['query_ms'],
           'git_commit': row['git_commit'],
           **{f'test_{k}': v for k, v in test.items() if k.startswith(('mae', 'mse'))},
           'chamfer': recon['chamfer'], 'chamfer_floor': recon['chamfer_floor'],
           'chamfer_truth_grid': recon['chamfer_truth_grid'], 'chamfer_ratio': recon['chamfer'] / recon['chamfer_floor'],
           'volume_iou': recon['volume_iou'], 'components': recon['components'],
           'true_components': recon['true_components'], 'recon_status': recon['status']}
    if shape_id == U_SHAPE:
        check = u_region_for_run(root, run_id, truth_cache=u_cache)
        out.update({'u_sign_error': check['sign_error'], 'u_components': check['pred_components'],
                    'u_fill_error': check['fill_error'], 'u_iou': check['iou']})
    if config['model'].startswith('moe'):
        out.update(attention_statistics(result['model'], data['x_test'], result['device']))
    out['eval_seconds'] = round(time.perf_counter() - start, 1)
    del result
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {k: fmt(v) for k, v in out.items()}


def read_rows(path):
    if not Path(path).exists():
        return []
    with Path(path).open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def append_row(path, row, fields):
    path = Path(path)
    new = not path.exists()
    with path.open('a', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore', restval='')
        if new:
            writer.writeheader()
        writer.writerow(row)


# ---------------------------------------------------------------- sweep
def run_sweep(root, shapes, seeds=SEEDS, variants=None, out_dir=OUT_DIR, epochs=None, eikonal_weight=None,
              configs_fn=None):
    """configs_fn(data, epochs, eikonal_weight) replaces model_configs (e.g. src/efficient_sweep.py)."""
    root = Path(root)
    out = root / out_dir
    out.mkdir(parents=True, exist_ok=True)
    runs_path, shapes_path = out / 'runs.csv', out / 'shapes.csv'
    done = {(r['shape_id'], r['variant'], r['seed']) for r in read_rows(runs_path) if r['status'] == 'ok'}
    known_shapes = {r['shape_id'] for r in read_rows(shapes_path)}
    batch = {}
    for name in ('batch_preprocess.json', 'batch_preprocess_smooth.json'):
        path = root / MULTI_SHAPE_DIR / name
        if path.exists():
            batch.update({str(r['file_id']): r for r in json.loads(path.read_text())['records']})
    t0 = time.perf_counter()
    for shape_id in shapes:
        samples_path = dataset_path_for_shape(root, shape_id)
        data, metadata, version = load_dataset(root, samples_path)
        configs = (configs_fn or model_configs)(data, epochs, eikonal_weight)
        unknown = set(variants or ()) - set(configs)
        if unknown:
            raise ValueError(f'Unknown model variants {sorted(unknown)}; choose from {list(configs)}.')
        todo = [(v, s) for s in seeds for v in (variants or configs) if (shape_id, v, str(s)) not in done]
        if not todo:
            continue
        start = time.perf_counter()
        triangles = load_triangles(root, version)
        reference = reconstruction_reference(triangles)
        truth_seconds = round(time.perf_counter() - start, 1)
        if shape_id not in known_shapes:
            info = batch.get(shape_id, {})
            append_row(shapes_path, {
                'shape_id': shape_id, 'data_version': version, 'genus': info.get('genus', ''),
                'faces': len(triangles), 'grid_shape': 'x'.join(map(str, reference.shape)),
                'grid_points': int(np.prod(reference.shape)), 'true_components': reference.components,
                'chamfer_floor': fmt(reference.chamfer_floor), 'chamfer_truth_grid': fmt(reference.chamfer_truth_grid),
                'truth_seconds': truth_seconds, 'name': info.get('name', '')},
                ['shape_id', 'data_version', 'genus', 'faces', 'grid_shape', 'grid_points', 'true_components',
                 'chamfer_floor', 'chamfer_truth_grid', 'truth_seconds', 'name'])
            known_shapes.add(shape_id)
        print(f'[{time.perf_counter() - t0:7.0f}s] shape {shape_id}: grid {reference.shape}, '
              f'floor {reference.chamfer_floor:.5f}, ground truth {truth_seconds}s, {len(todo)} runs', flush=True)
        u_cache = {}
        for variant, seed in todo:
            label, config = configs[variant]
            try:
                row = run_one(root, shape_id, version, data, metadata, variant, label, config, seed, reference, u_cache)
            except Exception as error:  # recorded and skipped; a rerun of the sweep retries it
                row = {'shape_id': shape_id, 'data_version': version, 'variant': variant, 'label': label,
                       'seed': seed, 'status': f'failed: {type(error).__name__}: {error}'}
            append_row(runs_path, row, RUN_FIELDS)
            print(f"[{time.perf_counter() - t0:7.0f}s] {shape_id} {variant:16s} seed {seed}: {row['status']} "
                  f"MAE {row.get('test_mae', '')} chamfer/floor {row.get('chamfer_ratio', '')} "
                  f"IoU {row.get('volume_iou', '')} train {row.get('train_seconds', '')}s "
                  f"eval {row.get('eval_seconds', '')}s", flush=True)
        del reference
    write_summary(root, out_dir)


# ---------------------------------------------------------------- summary
def write_summary(root, out_dir=OUT_DIR):
    import pandas as pd
    out = Path(root) / out_dir
    runs = pd.read_csv(out / 'runs.csv', dtype={'shape_id': str, 'run_id': str})
    runs = runs[runs['status'] == 'ok']
    if runs.empty:
        return None
    order = [v for v in VARIANTS if v in set(runs['variant'])]
    order += [v for v in dict.fromkeys(runs['variant']) if v not in order]
    shape_order = [s for s in default_shapes(root) if s in set(runs['shape_id'])]
    shape_order += [s for s in dict.fromkeys(runs['shape_id']) if s not in shape_order]
    metrics = [m for m in SUMMARY_METRICS if m in runs and runs[m].notna().any()]
    group = runs.groupby(['shape_id', 'variant'], sort=False)
    per_shape = group[metrics].agg(['mean', 'std'])
    per_shape.columns = [f'{m}_{s}' for m, s in per_shape.columns]
    per_shape.insert(0, 'n_seeds', group.size())
    per_shape.insert(0, 'parameters', group['parameters'].first())
    per_shape.insert(0, 'label', group['label'].first())
    per_shape = per_shape.reset_index()
    means = per_shape[['shape_id', 'variant'] + [f'{m}_mean' for m in metrics]]
    shared = [f'{m}_mean' for m in metrics if not m.startswith('u_')]   # the U window exists for 100028 only
    overall = means.groupby('variant', sort=False)[shared].agg(['mean', 'std'])
    overall.columns = [f"{m[:-5]}_{s}" for m, s in overall.columns]
    overall.insert(0, 'n_seeds', means.groupby('variant', sort=False).size())   # here: number of shapes
    overall.insert(0, 'parameters', per_shape.groupby('variant', sort=False)['parameters'].first())
    overall.insert(0, 'label', per_shape.groupby('variant', sort=False)['label'].first())
    overall = overall.reset_index()
    overall.insert(0, 'shape_id', 'all')
    summary = pd.concat([per_shape, overall], ignore_index=True)
    summary['variant'] = pd.Categorical(summary['variant'], order, ordered=True)
    summary['shape_id'] = pd.Categorical(summary['shape_id'], shape_order + ['all'], ordered=True)
    summary = summary.sort_values(['shape_id', 'variant']).rename(columns={'n_seeds': 'n'})
    summary.to_csv(out / 'summary.csv', index=False, float_format='%.6g')

    # Per shape: difference of the seed means, and its standard error sqrt(s_a^2 / n_a + s_b^2 / n_b).
    rows = []
    table = per_shape.set_index(['shape_id', 'variant'])
    for k in EXPERT_COUNTS:
        moe = f'moe_mod_k{k}'
        for ref in [f'mlp_matched_k{k}', 'mlp_128', 'mlp_256', f'moe_k{k}']:
            if moe not in order or ref not in order:
                continue
            for metric, larger_better in COMPARED.items():
                if f'{metric}_mean' not in table:
                    continue
                columns = [f'{metric}_mean', f'{metric}_std', 'n_seeds']
                a, b = (table.xs(v, level='variant')[columns].add_suffix(s) for v, s in ((moe, '_moe'), (ref, '_ref')))
                pair = pd.concat([a, b], axis=1, join='inner').dropna(subset=[f'{metric}_mean_moe', f'{metric}_mean_ref'])
                if pair.empty:
                    continue
                gain = pair[f'{metric}_mean_moe'] - pair[f'{metric}_mean_ref']
                gain = gain if larger_better else -gain              # > 0: the modulated MoE is better
                se = np.sqrt(pair[f'{metric}_std_moe'] ** 2 / pair['n_seeds_moe']
                             + pair[f'{metric}_std_ref'] ** 2 / pair['n_seeds_ref'])
                rows.append({'model': moe, 'reference': ref, 'metric': metric, 'shapes': len(pair),
                             'shapes_moe_better': int((gain > 0).sum()),
                             'shapes_moe_better_2se': int((gain > 2 * se).sum()),
                             'shapes_moe_worse_2se': int((gain < -2 * se).sum()),
                             'mean_relative_difference': float(((pair[f'{metric}_mean_moe'] - pair[f'{metric}_mean_ref'])
                                                                / pair[f'{metric}_mean_ref']).mean()),
                             'moe_mean': float(pair[f'{metric}_mean_moe'].mean()),
                             'reference_mean': float(pair[f'{metric}_mean_ref'].mean())})
    pd.DataFrame(rows).to_csv(out / 'comparisons.csv', index=False, float_format='%.6g')
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--shapes', nargs='+', default=None, help='Default: 100028 and the accepted batch shapes')
    ap.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    ap.add_argument('--models', nargs='+', default=None, help='Variants to run (default: all 12)')
    ap.add_argument('--summary_only', action='store_true')
    ap.add_argument('--epochs', type=int, default=None, help='Override the 100 training epochs of every model')
    ap.add_argument('--eikonal_weight', type=float, default=None,
                    help='Override the Eikonal loss weight of every model')
    ap.add_argument('--out_dir', default=str(OUT_DIR), help='Output directory relative to the project root')
    args = ap.parse_args()
    if args.summary_only:
        write_summary(Path.cwd(), args.out_dir)
    else:
        run_sweep(Path.cwd(), args.shapes or default_shapes(Path.cwd()), args.seeds, args.models, args.out_dir,
                  args.epochs, args.eikonal_weight)


if __name__ == '__main__':
    main()
