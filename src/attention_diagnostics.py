"""Why the MoE without distance modulation does not localize its attention.

Part 1, checkpoints: every MoE run of results/multi_shape/runs.csv is evaluated on its test queries,
once with the trained weights and once at initialization (the same seed and configuration, so the
same initial weights as in run_experiment).
Part 2, experiments: MoE with K = 256 on shapes 100028, 509312 and 789077, training seed 42 and the
sweep settings, changing one factor at a time (EXPERIMENTS). The statistics are recorded at
initialization and after every epoch on the first 2,048 validation queries.

Statistics (attention_statistics)
  effective_experts   mean over queries of exp(entropy of a(x, .))
  max_weight          mean largest attention weight
  query_norm          mean ||q(x)|| over queries; key_norm: mean ||k_j|| over experts
  qk_logit_std        standard deviation over experts of q(x)^T k_j / tau, mean over queries
  distance_logit_std  the same for -||x - p_j||^2 / (2 sigma^2) (modulated models only)
  attended_distance   mean over queries of sum_j a(x, j) ||x - p_j||
  nearest_distance    mean distance from a query to its nearest anchor
  near8_mass          mean attention mass on the 8 anchors nearest to the query
  logit_grad          mean over queries of the norm over experts of d|s(x) - y| / d logits

Outputs (results/attention_diagnostics/)
  checkpoints.csv     part 1: one row per run and state (initial, trained)
  experiments.csv     part 2: one row per run with test, reconstruction and attention statistics
  dynamics.csv        part 2: statistics after every epoch (epoch 0 = initialization)
  dynamics.png        part 2: effective experts and attended anchor distance against epoch

Command line (from the project root):
    python -m src.attention_diagnostics checkpoints
    python -m src.attention_diagnostics experiments
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from src.evaluation import load_run, load_triangles, reconstruction_for_run, reconstruction_reference, u_region_for_run
from src.models import build_model
from src.run_sweep import MOE_BASE, MULTI_SHAPE_DIR, U_SHAPE, dataset_version
from src.train import load_dataset, run_experiment, set_seed

OUT_DIR = Path('results') / 'attention_diagnostics'
SHAPES = ('100028', '509312', '789077')
SEED = 42
EXPERTS = 256
MONITOR_QUERIES = 2048
EXPERIMENTS = {                               # overrides of the sweep MoE configuration
    'plain': {},
    'plain_tau_0.1': {'temperature': 0.1},
    'plain_tau_0.03': {'temperature': 0.03},
    'plain_keys_x10': {'key_init_scale': 10.0},
    'plain_no_residual': {'residual': False},
    'modulated': {'distance_modulation': True},
}
STAT_FIELDS = ['effective_experts', 'max_weight', 'query_norm', 'key_norm', 'qk_logit_std', 'distance_logit_std',
               'attended_distance', 'nearest_distance', 'near8_mass', 'logit_grad']


# ---------------------------------------------------------------- statistics
def attention_statistics(model, x, y=None, batch=2048):
    """STAT_FIELDS for an MoESDF on queries x [N, 3] (and labels y [N, 1] for logit_grad). No side effects."""
    device = model.anchors.device
    sums, count = {k: 0.0 for k in STAT_FIELDS}, 0
    for start in range(0, len(x), batch):
        xb = torch.as_tensor(x[start:start + batch], device=device)
        with torch.no_grad():
            q = model.query(xb)
            qk = q @ model.keys.T / model.temperature
            dist2 = (xb[:, None, :] - model.anchors[None, :, :]).pow(2).sum(-1)
            logits = qk - dist2 / (2 * model.log_sigma.exp() ** 2) if model.modulated else qk
            a = torch.softmax(logits, dim=1)
            entropy = -(a * a.clamp_min(1e-12).log()).sum(1)
            dist = dist2.sqrt()
            near8 = dist.topk(min(8, dist.shape[1]), dim=1, largest=False).indices
            values = model.expert_values(xb)
            part = {'effective_experts': entropy.exp(), 'max_weight': a.max(1).values,
                    'query_norm': q.norm(dim=1), 'qk_logit_std': qk.std(dim=1),
                    'distance_logit_std': (dist2 / (2 * model.log_sigma.exp() ** 2)).std(dim=1) if model.modulated
                    else torch.zeros(len(xb), device=device),
                    'attended_distance': (a * dist).sum(1), 'nearest_distance': dist.min(1).values,
                    'near8_mass': a.gather(1, near8).sum(1)}
        if y is not None:
            with torch.enable_grad():
                free = logits.detach().requires_grad_(True)
                s = (torch.softmax(free, dim=1) * values).sum(1)
                loss = (s - torch.as_tensor(y[start:start + batch, 0], device=device)).abs().sum()
                part['logit_grad'] = torch.autograd.grad(loss, free)[0].norm(dim=1)
        for key, value in part.items():
            sums[key] += float(value.sum())
        count += len(xb)
    out = {k: sums[k] / count for k in STAT_FIELDS}
    out['key_norm'] = float(model.keys.detach().norm(dim=1).mean())
    if y is None:
        out['logit_grad'] = float('nan')
    return out


def append_rows(path, rows, fields):
    path = Path(path)
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore', restval='')
        if new:
            writer.writeheader()
        writer.writerows([{k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()} for r in rows])


def load_shape(root, shape_id):
    version = dataset_version(root, shape_id)
    data, metadata, _ = load_dataset(root, Path('data') / 'processed' / version / 'samples.npz')
    return version, data, metadata


# ---------------------------------------------------------------- part 1
def analyze_checkpoints(root):
    """Initial and trained attention statistics of every MoE run of the 100-epoch sweep."""
    import pandas as pd
    root = Path(root)
    runs = pd.read_csv(root / MULTI_SHAPE_DIR / 'runs.csv', dtype={'shape_id': str, 'run_id': str})
    runs = runs[(runs['status'] == 'ok') & runs['variant'].str.startswith('moe')]
    fields = ['shape_id', 'variant', 'experts', 'modulated', 'seed', 'run_id', 'state', 'best_epoch', 'test_mae'] + STAT_FIELDS
    path = root / OUT_DIR / 'checkpoints.csv'
    path.unlink(missing_ok=True)
    for shape_id, group in runs.groupby('shape_id', sort=False):
        _, data, _ = load_shape(root, shape_id)
        x, y = data['x_test'], data['sdf_test']
        rows = []
        for _, r in group.iterrows():
            model, ckpt, _, device = load_run(root, r['run_id'], data=data)
            config = ckpt['config']
            set_seed(int(config['seed']))
            initial = build_model(config, data).to(device)   # the initial weights of run_experiment
            base = {'shape_id': shape_id, 'variant': r['variant'], 'experts': config['experts'],
                    'modulated': bool(config.get('distance_modulation')), 'seed': config['seed'], 'run_id': r['run_id']}
            rows.append({**base, 'state': 'initial', **attention_statistics(initial, x, y)})
            rows.append({**base, 'state': 'trained', 'best_epoch': ckpt['epoch'], 'test_mae': r['test_mae'],
                         **attention_statistics(model, x, y)})
        append_rows(path, rows, fields)
        print(f'{shape_id}: {len(group)} runs', flush=True)


# ---------------------------------------------------------------- part 2
EXPERIMENT_FIELDS = ['shape_id', 'experiment', 'run_id', 'parameters', 'best_epoch', 'test_mae', 'test_mae_near',
                     'chamfer_ratio', 'volume_iou', 'u_sign_error', 'train_seconds'] + STAT_FIELDS
DYNAMICS_FIELDS = ['shape_id', 'experiment', 'epoch', 'val_mae'] + STAT_FIELDS


def run_experiments(root, shapes=SHAPES, experiments=None):
    root = Path(root)
    out = root / OUT_DIR
    done = set()
    if (out / 'experiments.csv').exists():
        with (out / 'experiments.csv').open(newline='', encoding='utf-8') as handle:
            done = {(r['shape_id'], r['experiment']) for r in csv.DictReader(handle)}
    t0 = time.perf_counter()
    for shape_id in shapes:
        version, data, metadata = load_shape(root, shape_id)
        todo = [e for e in (experiments or EXPERIMENTS) if (shape_id, e) not in done]
        if not todo:
            continue
        reference = reconstruction_reference(load_triangles(root, version))
        xv, yv = data['x_val'][:MONITOR_QUERIES], data['sdf_val'][:MONITOR_QUERIES]
        for name in todo:
            config = dict(MOE_BASE, experts=EXPERTS, seed=SEED, **EXPERIMENTS[name])
            set_seed(SEED)
            dynamics = [{'epoch': 0, **attention_statistics(build_model(config, data).to('cuda' if torch.cuda.is_available()
                                                                                           else 'cpu'), xv, yv)}]

            def callback(epoch, model):
                dynamics.append({'epoch': epoch, **attention_statistics(model, xv, yv)})

            result = run_experiment(root, config, data=data, metadata=metadata, data_version=version, verbose=False,
                                    epoch_callback=callback)
            run_id = result['row']['run_id']
            recon = reconstruction_for_run(root, run_id, reference_cache={version: reference})
            u = u_region_for_run(root, run_id)['sign_error'] if shape_id == U_SHAPE else ''
            for d in dynamics[1:]:
                d['val_mae'] = result['history']['val_mae'][d['epoch'] - 1]
            final = attention_statistics(result['model'], data['x_test'], data['sdf_test'])
            append_rows(out / 'dynamics.csv', [{'shape_id': shape_id, 'experiment': name, **d} for d in dynamics],
                        DYNAMICS_FIELDS)
            append_rows(out / 'experiments.csv', [{
                'shape_id': shape_id, 'experiment': name, 'run_id': run_id, 'parameters': result['row']['parameters'],
                'best_epoch': result['history']['best_epoch'], 'test_mae': result['test']['mae'],
                'test_mae_near': result['test']['mae_near'], 'chamfer_ratio': recon['chamfer'] / recon['chamfer_floor'],
                'volume_iou': recon['volume_iou'], 'u_sign_error': u, 'train_seconds': result['row']['train_seconds'],
                **final}], EXPERIMENT_FIELDS)
            print(f"[{time.perf_counter() - t0:6.0f}s] {shape_id} {name:18s} test MAE {result['test']['mae']:.5f} "
                  f"effective experts {final['effective_experts']:.1f} attended distance {final['attended_distance']:.3f}",
                  flush=True)
            del result
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        del reference
    plot_dynamics(root)


def plot_dynamics(root):
    """Effective experts and attended anchor distance against epoch, one column per shape."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    out = Path(root) / OUT_DIR
    frame = pd.read_csv(out / 'dynamics.csv', dtype={'shape_id': str})
    shapes = list(dict.fromkeys(frame['shape_id']))
    colors = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']   # categorical slots 1 to 6
    fig, axes = plt.subplots(2, len(shapes), figsize=(4.2 * len(shapes), 6.4), squeeze=False, sharex=True)
    for col, shape_id in enumerate(shapes):
        part = frame[frame['shape_id'] == shape_id]
        for color, name in zip(colors, EXPERIMENTS):
            run = part[part['experiment'] == name]
            if run.empty:
                continue
            axes[0, col].plot(run['epoch'], run['effective_experts'], color=color, linewidth=1.5, label=name)
            axes[1, col].plot(run['epoch'], run['attended_distance'], color=color, linewidth=1.5, label=name)
        nearest = part['nearest_distance'].iloc[0]
        axes[1, col].axhline(nearest, color='#666666', linewidth=1, linestyle='--')
        axes[1, col].annotate('distance to the nearest anchor', (part['epoch'].max(), nearest),
                              textcoords='offset points', xytext=(-4, -4), ha='right', va='top', fontsize=8,
                              color='#666666')
        axes[1, col].set_ylim(bottom=0)
        axes[0, col].set_title(f'Shape {shape_id}', fontsize=10, color='#191919')
        axes[0, col].set_yscale('log')
        axes[1, col].set_xlabel('Epoch', color='#666666')
    axes[0, 0].set_ylabel(f'Effective experts (of {EXPERTS})', color='#666666')
    axes[1, 0].set_ylabel('Attention-weighted anchor distance', color='#666666')
    for ax in axes.ravel():
        ax.grid(color='#e7e7e7', linewidth=0.6)
        ax.tick_params(colors='#666666', labelsize=8)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color('#c2c2c2')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(labels), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / 'dynamics.png', dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('part', choices=['checkpoints', 'experiments', 'plot'])
    ap.add_argument('--shapes', nargs='+', default=list(SHAPES))
    ap.add_argument('--experiments', nargs='+', default=None, choices=list(EXPERIMENTS))
    args = ap.parse_args()
    if args.part == 'checkpoints':
        analyze_checkpoints(Path.cwd())
    elif args.part == 'experiments':
        run_experiments(Path.cwd(), args.shapes, args.experiments)
    else:
        plot_dynamics(Path.cwd())


if __name__ == '__main__':
    main()
