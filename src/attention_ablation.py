"""Attention-kernel and modulation ablations for the MoE SDF (role 3, notebook 04).

Every variant is the K = 256 MoE of the main sweep (src/run_sweep.py MOE_BASE: latents 16, keys 16, query MLP
2 x 32, residual width 64, FPS anchors, Adam 1e-3, batch 512, 100 epochs, L1) and changes one thing in the
attention (src/attention_kernels.py):

  softmax              plain q.k / tau softmax (the unmodulated MoE of the main sweep)
  gaussian             q.k / tau - d^2 / (2 sigma^2), one shared sigma (the reference: moe_mod_k256)
  distance             -d^2 / (2 sigma^2) only: pure Gaussian kernel, no query network or keys
  laplace              q.k / tau - d / sigma
  cauchy               q.k / tau - 2 log(1 + d^2 / (4 sigma^2))     (polynomial tail d^-4)
  compact              q.k / tau + log Wendland C2, exactly 0 beyond R = sqrt(20) sigma
  learned              q.k / tau - sum_m softplus(theta_m) (d / sigma_0)^m, m = 1..4, starts as the Gaussian
  gaussian_per_expert  gaussian with one sigma_j per expert
  gaussian_tau0.25     gaussian with temperature 0.25 (content term x 4)
  gaussian_tau4        gaussian with temperature 4 (content term / 4)

Training, test metrics and the Marching Cubes reconstruction come from src/run_sweep.py (configs_fn hook), so
the rows are directly comparable with results/multi_shape. Shapes: 100028 (simple, U-region check),
789077 (cuckoo clock, genus 2), 66479 (PCB vise, genus 17), 48495 (snowflake plate, genus 61); seeds 42, 43, 44.

Sub-commands (from the project root)
  sweep    train one or more shapes (one output folder per worker, so workers can run in parallel):
           python -m src.attention_ablation sweep --shapes 100028 --device mps
           (one shape may also be split by seed: --seeds 44 --out_dir results/attention_ablation/parts/<name>)
  merge    concatenate the worker folders into results/attention_ablation/sweep/ and write the summaries
  stats    attention statistics of every trained checkpoint -> attention_stats.csv
  timing   query time of every kernel (seed-42 model of one shape, one process, nothing else running)
  figures  kernel_comparison.png, profiles.png, temperature.png, per_expert_sigma.png, ownership_<shape>.png
  all      merge, stats, timing, figures

Outputs: results/attention_ablation/ (sweep/runs.csv, sweep/summary.csv, comparison.csv, attention_stats.csv,
timing.csv, figures). Checkpoints stay in checkpoints/ (ignored by Git).
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from src.attention_kernels import KernelMoESDF
from src.efficient import TopKMoE
from src.evaluation import load_run
from src.models import count_parameters
from src.run_sweep import MOE_BASE, SEEDS, run_sweep, write_summary
from src.train import dataset_path_for_shape, load_dataset, query_time_ms, set_seed

OUT_DIR = Path('results') / 'attention_ablation'
SWEEP_DIR = OUT_DIR / 'sweep'
PARTS_DIR = OUT_DIR / 'parts'
SHAPES = ['100028', '789077', '66479', '48495']
REFERENCE = 'gaussian'
TOPK = (8, 32)
BASE = dict(MOE_BASE, model='moe_kernel', experts=256)
VARIANTS = {
    'softmax': ('Softmax q.k (no modulation)', dict(BASE, kernel='softmax')),
    'gaussian': ('Softmax x Gaussian (shared sigma)', dict(BASE, kernel='gaussian')),
    'distance': ('Gaussian distance only (no q.k)', dict(BASE, kernel='distance')),
    'laplace': ('Softmax x Laplace exp(-d/sigma)', dict(BASE, kernel='laplace')),
    'cauchy': ('Softmax x Cauchy (polynomial tail)', dict(BASE, kernel='cauchy')),
    'compact': ('Softmax x Wendland (compact support)', dict(BASE, kernel='compact')),
    'learned': ('Softmax x learned monotone g', dict(BASE, kernel='learned')),
    'gaussian_per_expert': ('Softmax x Gaussian (sigma per expert)', dict(BASE, kernel='gaussian',
                                                                          per_expert_sigma=True)),
    'gaussian_tau0.25': ('Softmax x Gaussian, tau = 0.25', dict(BASE, kernel='gaussian', temperature=0.25)),
    'gaussian_tau4': ('Softmax x Gaussian, tau = 4', dict(BASE, kernel='gaussian', temperature=4.0)),
}
GROUPS = {                      # report grouping: which question each variant answers
    'kernel': ['softmax', 'distance', 'gaussian', 'laplace', 'cauchy', 'compact', 'learned'],
    'bandwidth': ['gaussian', 'gaussian_per_expert'],
    'temperature': ['gaussian_tau0.25', 'gaussian', 'gaussian_tau4'],
}
COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']  # slots 1-8
PROFILE_KERNELS = ['gaussian', 'laplace', 'cauchy', 'compact', 'learned', 'distance']   # slots 1-6 in this order
NEUTRAL, INK, MUTED = '#666666', '#191919', '#c2c2c2'


def ablation_configs(device='auto'):
    def configs(data=None, epochs=None, eikonal_weight=None):
        """{variant: (label, config without seed)}; the signature of run_sweep.model_configs."""
        overrides = {'device': device}
        if epochs is not None:
            overrides['epochs'] = int(epochs)
        if eikonal_weight is not None:
            overrides['eikonal_weight'] = float(eikonal_weight)
        return {v: (label, dict(config, **overrides)) for v, (label, config) in VARIANTS.items()}
    return configs


# ---------------------------------------------------------------- merge and comparisons
def merge(root):
    """Concatenate parts/*/runs.csv and shapes.csv into sweep/ and write summary.csv and comparison.csv."""
    import pandas as pd
    root = Path(root)
    parts = sorted((root / PARTS_DIR).glob('*/runs.csv'))
    if not parts:
        raise FileNotFoundError(f'No worker results under {root / PARTS_DIR}.')
    out = root / SWEEP_DIR
    out.mkdir(parents=True, exist_ok=True)
    for name in ('runs.csv', 'shapes.csv'):
        frames = [pd.read_csv(p.parent / name, dtype={'shape_id': str, 'run_id': str})
                  for p in parts if (p.parent / name).exists()]
        frame = pd.concat(frames, ignore_index=True)
        if name == 'runs.csv':     # a retried run keeps its last successful row
            frame = frame[frame['status'] == 'ok'].drop_duplicates(['shape_id', 'variant', 'seed'], keep='last')
            frame['variant'] = pd.Categorical(frame['variant'], list(VARIANTS), ordered=True)
            frame['shape_id'] = pd.Categorical(frame['shape_id'], SHAPES, ordered=True)
            frame = frame.sort_values(['shape_id', 'variant', 'seed'])
            if frame['run_id'].duplicated().any():
                raise ValueError('Two runs share a run_id (parallel workers started in the same second).')
        else:                      # a shape split over several workers is listed once
            frame = frame.drop_duplicates('shape_id')
        frame.to_csv(out / name, index=False)
    write_summary(root, SWEEP_DIR)
    empty = out / 'comparisons.csv'          # write_summary's MoE-vs-MLP table has no rows here (no MLP variants)
    if empty.exists() and not empty.read_text().strip():
        empty.unlink()
    return write_comparison(root)


def write_comparison(root):
    """Every variant against the Gaussian reference: per shape (seed means) and over shapes.

    For each metric: mean over shapes of the ratio of seed means to the reference, the number of shapes where
    the variant is better, and better / worse by more than two standard errors of the difference of seed means."""
    import pandas as pd
    root = Path(root)
    runs = pd.read_csv(root / SWEEP_DIR / 'runs.csv', dtype={'shape_id': str})
    metrics = {'test_mae': False, 'test_mae_near': False, 'test_mae_uniform': False, 'chamfer_ratio': False,
               'volume_iou': True}
    g = runs.groupby(['shape_id', 'variant'])
    mean, std, n = g[list(metrics)].mean(), g[list(metrics)].std(), g.size()
    rows = []
    for variant in VARIANTS:
        row = {'variant': variant, 'label': VARIANTS[variant][0],
               'parameters': int(runs.loc[runs['variant'] == variant, 'parameters'].iloc[0])}
        for metric, larger_better in metrics.items():
            ratios, better, better2, worse2 = [], 0, 0, 0
            for shape in SHAPES:
                if (shape, variant) not in mean.index or (shape, REFERENCE) not in mean.index:
                    continue
                a, b = mean.loc[(shape, variant), metric], mean.loc[(shape, REFERENCE), metric]
                se = math.sqrt(std.loc[(shape, variant), metric] ** 2 / n.loc[(shape, variant)]
                               + std.loc[(shape, REFERENCE), metric] ** 2 / n.loc[(shape, REFERENCE)])
                gain = (a - b) if larger_better else (b - a)
                ratios.append(a / b)
                better += gain > 0
                better2 += gain > 2 * se
                worse2 += gain < -2 * se
            row[f'{metric}_mean'] = float(mean.xs(variant, level='variant')[metric].mean())
            row[f'{metric}_ratio'] = float(np.mean(ratios)) if ratios else float('nan')
            if variant != REFERENCE:
                row[f'{metric}_better'] = f'{better}/{len(ratios)}'
                row[f'{metric}_better_2se'] = better2
                row[f'{metric}_worse_2se'] = worse2
        for extra in ('effective_experts', 'max_weight', 'sigma'):
            if extra in runs:
                row[f'{extra}_mean'] = float(pd.to_numeric(runs.loc[runs['variant'] == variant, extra],
                                                           errors='coerce').mean())
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(root / OUT_DIR / 'comparison.csv', index=False, float_format='%.6g')
    return frame


# ---------------------------------------------------------------- attention statistics
STAT_FIELDS = ['effective_experts', 'max_weight', 'active_experts', 'nonzero_experts', 'single_expert', 'top8_mass',
               'attended_distance', 'nearest_distance', 'content_logit_std', 'distance_logit_std']
REGION_FIELDS = ('effective_experts', 'nonzero_experts', 'single_expert')   # also reported per query region


@torch.no_grad()
def attention_statistics(model, x, batch=2048, local=8):
    """Attention statistics of a KernelMoESDF on queries x [N, 3] (means over queries).

    effective_experts  exp(entropy of a(x, .));      max_weight      largest weight
    active_experts     experts with weight > 1e-3;   nonzero_experts  experts with weight > 0 (compact support)
    single_expert      fraction of queries answered by one expert alone (weight exactly 1)
    top8_mass          mass of the 8 largest weights (what top-8 routing would keep)
    attended_distance  sum_j a(x, j) ||x - p_j||;    nearest_distance distance to the nearest anchor
    content_logit_std / distance_logit_std  standard deviation of the two logit terms over the `local` experts
                       nearest to x (finite entries only): how strongly each term ranks the candidate experts.
                       Over all K experts the distance term would be dominated by far experts that get no weight."""
    device = model.anchors.device
    sums, count = {k: 0.0 for k in STAT_FIELDS}, 0
    for start in range(0, len(x), batch):
        xb = torch.as_tensor(x[start:start + batch], device=device)
        content, distance = model.content_logits(xb), model.distance_logits(xb)
        a = torch.softmax(content + distance, dim=1)
        entropy = -(a * a.clamp_min(1e-30).log()).sum(1)
        dist = (xb[:, None, :] - model.anchors[None]).pow(2).sum(-1).sqrt()
        near = dist.topk(min(local, dist.shape[1]), dim=1, largest=False).indices
        c_near, d_near = content.gather(1, near), distance.gather(1, near)
        finite = torch.isfinite(d_near)
        n = finite.sum(1)
        d_mean = torch.where(finite, d_near, 0).sum(1, keepdim=True) / n.clamp_min(1)[:, None]
        d_var = (torch.where(finite, d_near - d_mean, 0) ** 2).sum(1) / (n - 1).clamp_min(1)
        part = {'effective_experts': entropy.exp(), 'max_weight': a.max(1).values,
                'active_experts': (a > 1e-3).sum(1).float(), 'nonzero_experts': (a > 0).sum(1).float(),
                'single_expert': ((a > 0).sum(1) == 1).float(),
                'top8_mass': a.topk(min(8, a.shape[1]), dim=1).values.sum(1),
                'attended_distance': (a * dist).sum(1), 'nearest_distance': dist.min(1).values,
                'content_logit_std': c_near.std(dim=1), 'distance_logit_std': d_var.sqrt()}
        for key, value in part.items():
            sums[key] += float(value.sum())
        count += len(xb)
    return {k: sums[k] / count for k in STAT_FIELDS}


@torch.no_grad()
def topk_errors(model, x, y, ks=TOPK, batch=4096):
    """Test MAE when only the k largest-logit experts are evaluated (src.efficient.TopKMoE, no retraining)."""
    out = {}
    for k in ks:
        wrapped = TopKMoE(model, k).eval()
        pred = torch.cat([wrapped(torch.as_tensor(x[i:i + batch])) for i in range(0, len(x), batch)]).numpy()
        out[f'test_mae_top{k}'] = float(np.abs(pred - y).mean())
    return out


def kernel_parameters(model):
    """Learned sigma (mean / min / max over experts), compact radius, learned coefficients."""
    out = {'kernel': model.kernel, 'temperature': model.temperature}
    if model.kernel != 'softmax':
        sigma = model.log_sigma.detach().exp().cpu().numpy()
        out.update({'sigma_mean': float(sigma.mean()), 'sigma_min': float(sigma.min()), 'sigma_max': float(sigma.max())})
    if model.kernel == 'compact':
        out['support_radius'] = float(model.support_radius().detach().mean())
    if model.kernel == 'learned':
        weights = torch.nn.functional.softplus(model.coefficients.detach()).cpu().numpy()
        out.update({f'coef_d{m}': float(w) for m, w in zip((1, 2, 3, 4), weights)})
    return out


def anchor_spacing(anchors):
    """Mean distance from an anchor to its nearest other anchor."""
    a = torch.as_tensor(anchors)
    d = torch.cdist(a, a) + torch.eye(len(a), device=a.device) * 1e9
    return float(d.min(1).values.mean())


def stats(root):
    """attention_stats.csv: one row per trained run (test queries; uniform_* / near_* columns: the uniform and the
    near-surface test queries separately)."""
    import pandas as pd
    root = Path(root)
    runs = pd.read_csv(root / SWEEP_DIR / 'runs.csv', dtype={'shape_id': str, 'run_id': str})
    rows = []
    for shape_id, group in runs.groupby('shape_id', sort=False):
        data, _, _ = load_dataset(root, dataset_path_for_shape(root, shape_id))
        for _, r in group.iterrows():
            model, _, _, _ = load_run(root, r['run_id'], 'cpu', data=data)
            row = {'shape_id': shape_id, 'variant': r['variant'], 'seed': r['seed'], 'run_id': r['run_id'],
                   'test_mae': r['test_mae'], 'anchor_spacing': anchor_spacing(model.anchors),
                   **kernel_parameters(model), **attention_statistics(model, data['x_test']),
                   **topk_errors(model, data['x_test'], data['sdf_test'])}
            region = data.get('region_test')
            if region is not None:
                region = np.asarray(region)
                for name, mask in (('uniform', region == 0), ('near', region > 0)):
                    part = attention_statistics(model, data['x_test'][mask])
                    row.update({f'{name}_{k}': part[k] for k in REGION_FIELDS})
            rows.append(row)
        print(f'{shape_id}: {len(group)} runs', flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(root / OUT_DIR / 'attention_stats.csv', index=False, float_format='%.6g')
    return frame


# ---------------------------------------------------------------- timing
def timing(root, shape_id='100028', seed=42, device='cpu', batch=8192, repeats=20):
    """Median query time per kernel for the seed-42 models of one shape (see train.query_time_ms): full model,
    post hoc top-8 routing (src.efficient.TopKMoE) and the attention alone."""
    import pandas as pd
    root = Path(root)
    runs = pd.read_csv(root / SWEEP_DIR / 'runs.csv', dtype={'shape_id': str, 'run_id': str})
    runs = runs[(runs['shape_id'] == shape_id) & (runs['seed'] == seed)]
    data, _, _ = load_dataset(root, dataset_path_for_shape(root, shape_id))
    rows = []
    torch.manual_seed(0)
    for _, r in runs.iterrows():
        model, _, _, _ = load_run(root, r['run_id'], device, data=data)
        rows.append({'variant': r['variant'], 'device': device, 'batch': batch, 'parameters': count_parameters(model),
                     'query_ms': query_time_ms(model, device, batch, repeats),
                     'query_ms_top8': query_time_ms(TopKMoE(model, 8), device, batch, repeats),
                     'logits_ms': _logit_time_ms(model, device, batch, repeats)})
        print(rows[-1], flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(root / OUT_DIR / 'timing.csv', index=False, float_format='%.6g')
    return frame


@torch.no_grad()
def _logit_time_ms(model, device, batch, repeats):
    """Median time of the attention (logits + softmax) alone."""
    from src.train import synchronize
    x = torch.rand(batch, 3, device=device) * 2 - 1
    for _ in range(3):
        model.attention(x)
    times = []
    for _ in range(repeats):
        synchronize(device)
        t0 = time.perf_counter()
        model.attention(x)
        synchronize(device)
        times.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(times))


# ---------------------------------------------------------------- figures
def _style(ax):
    ax.grid(color='#e7e7e7', linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors='#666666', labelsize=8)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#c2c2c2')


def figures(root, ownership_shapes=('100028', '789077')):
    import matplotlib
    matplotlib.use('Agg')
    root = Path(root)
    figure_comparison(root)
    figure_profiles(root)
    figure_temperature(root)
    figure_per_expert_sigma(root)
    for shape_id in ownership_shapes:
        figure_ownership(root, shape_id)


def figure_comparison(root):
    """Test MAE and Chamfer/floor of every variant relative to the Gaussian reference.

    One hollow marker per shape (marker shape = shape id) and the geometric mean over shapes (filled)."""
    import matplotlib
    import matplotlib.pyplot as plt
    import pandas as pd
    runs = pd.read_csv(root / SWEEP_DIR / 'runs.csv', dtype={'shape_id': str})
    means = runs.groupby(['shape_id', 'variant'])[['test_mae', 'chamfer_ratio']].mean()
    variants = [v for v in VARIANTS if v != REFERENCE]
    markers = ['o', 's', '^', 'D']
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    for ax, metric, title in zip(axes, ('test_mae', 'chamfer_ratio'), ('Test MAE', 'Chamfer / floor')):
        ratios = np.array([[means.loc[(shape, v), metric] / means.loc[(shape, REFERENCE), metric]
                            for shape in SHAPES] for v in variants])
        for i, shape in enumerate(SHAPES):
            ax.scatter(ratios[:, i], range(len(variants)), s=30, marker=markers[i], facecolors='none',
                       edgecolors=NEUTRAL, linewidths=1, label=f'Shape {shape}', zorder=3)
        geo = np.exp(np.log(ratios).mean(1))
        ax.scatter(geo, range(len(variants)), s=60, color=COLORS[0], label='Geometric mean over shapes', zorder=4)
        for y, value in enumerate(geo):
            ax.annotate(f'{value:.2f}', (value, y), textcoords='offset points', xytext=(0, 7), ha='center',
                        fontsize=7.5, color=INK)
        ax.axvline(1, color=INK, linewidth=1)
        ax.set_xscale('log')
        ax.set_title(f'{title} / reference (< 1 is better)', fontsize=10, color=INK)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g'))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks([0.5, 0.7, 1, 1.5, 2, 3, 5])
        ax.set_xlabel('ratio of three-seed means, log scale', color=NEUTRAL)
        _style(ax)
    axes[0].set_yticks(range(len(variants)), [VARIANTS[v][0] for v in variants])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(labels), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(root / OUT_DIR / 'kernel_comparison.png', dpi=140)
    plt.close(fig)


def _seed42_model(root, shape_id, variant, data):
    import pandas as pd
    runs = pd.read_csv(root / SWEEP_DIR / 'runs.csv', dtype={'shape_id': str, 'run_id': str})
    row = runs[(runs['shape_id'] == shape_id) & (runs['variant'] == variant) & (runs['seed'] == 42)].iloc[0]
    return load_run(root, row['run_id'], 'cpu', data=data)[0]


def figure_profiles(root):
    """Trained distance modulations g(d) (seed 42), distance in units of the mean anchor spacing."""
    import matplotlib.pyplot as plt
    styles = ['-', '--', '-', '--', '-', ':']
    fig, axes = plt.subplots(1, len(SHAPES), figsize=(3.6 * len(SHAPES), 3.6), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, shape in zip(axes, SHAPES):
        data, _, _ = load_dataset(root, dataset_path_for_shape(root, shape))
        spacing = None
        for i, v in enumerate(PROFILE_KERNELS):
            model = _seed42_model(root, shape, v, data)
            spacing = spacing or anchor_spacing(model.anchors)
            d = torch.linspace(0, 6 * spacing, 300)
            ax.plot(d / spacing, model.profile(d).numpy(), color=COLORS[i], linestyle=styles[i], linewidth=1.8,
                    label=VARIANTS[v][0])
        ax.set_title(f'Shape {shape}', fontsize=10, color=INK)
        ax.set_xlabel('distance / mean anchor spacing', color=NEUTRAL)
        ax.set_yscale('log')
        ax.set_ylim(1e-6, 1.5)
        _style(ax)
    axes[0].set_ylabel('g(d) / g(0), trained', color=NEUTRAL)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, fontsize=9)
    fig.suptitle('Trained distance modulation g (seed 42); the reference kernel is the shared-sigma Gaussian',
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(root / OUT_DIR / 'profiles.png', dpi=140)
    plt.close(fig)


def figure_temperature(root):
    """Test MAE, effective experts and the two logit spreads against the temperature."""
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    import pandas as pd
    stats_frame = pd.read_csv(root / OUT_DIR / 'attention_stats.csv', dtype={'shape_id': str})
    taus = {'gaussian_tau0.25': 0.25, 'gaussian': 1.0, 'gaussian_tau4': 4.0}
    part = stats_frame[stats_frame['variant'].isin(taus)].copy()
    part['tau'] = part['variant'].map(taus)
    means = part.groupby(['shape_id', 'tau'])[['test_mae', 'effective_experts', 'content_logit_std',
                                               'distance_logit_std']].mean().reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for i, shape in enumerate(SHAPES):
        m = means[means['shape_id'] == shape]
        axes[0].plot(m['tau'], m['test_mae'], marker='o', color=COLORS[i], label=f'Shape {shape}')
        axes[1].plot(m['tau'], m['effective_experts'], marker='o', color=COLORS[i])
        axes[2].plot(m['tau'], m['content_logit_std'] / m['distance_logit_std'], marker='o', color=COLORS[i])
    for ax, title in zip(axes, ('Test MAE (3-seed mean)', 'Effective experts exp(H)',
                                'std of q.k/tau / std of log g, 8 nearest experts')):
        ax.set_xscale('log')
        ax.set_xticks([0.25, 1, 4], ['0.25', '1', '4'])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel('temperature tau', color=NEUTRAL)
        ax.set_title(title, fontsize=10, color=INK)
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(SHAPES), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(root / OUT_DIR / 'temperature.png', dpi=140)
    plt.close(fig)


def local_geometry(data, anchors, normals, neighbours=16):
    """Per anchor: distance to the nearest other anchor and the local normal variation
    1 - mean(n_j . n_i) over its `neighbours` nearest surface samples (0 on a plane, larger where curved)."""
    pts = torch.as_tensor(data['surface_points'], dtype=torch.float32)
    nrm = torch.as_tensor(data['surface_normals'], dtype=torch.float32)
    anchors, normals = torch.as_tensor(anchors), torch.as_tensor(normals)
    idx = torch.cdist(anchors, pts).topk(neighbours + 1, largest=False).indices[:, 1:]
    variation = 1 - (nrm[idx] * normals[:, None, :]).sum(-1).mean(1)
    d = torch.cdist(anchors, anchors) + torch.eye(len(anchors)) * 1e9
    return d.min(1).values.numpy(), variation.numpy()


def figure_per_expert_sigma(root):
    """Learned sigma_j of the per-expert model against the anchor spacing and the local normal variation."""
    import matplotlib.pyplot as plt
    import pandas as pd
    rows = []
    fig, axes = plt.subplots(2, len(SHAPES), figsize=(3.6 * len(SHAPES), 6.4), squeeze=False)
    for col, shape in enumerate(SHAPES):
        data, _, _ = load_dataset(root, dataset_path_for_shape(root, shape))
        model = _seed42_model(root, shape, 'gaussian_per_expert', data)
        shared = float(_seed42_model(root, shape, 'gaussian', data).log_sigma.detach().exp())
        sigma = model.log_sigma.detach().exp().numpy()
        spacing, variation = local_geometry(data, model.anchors, model.normals)
        rows.append({'shape_id': shape, 'sigma_shared': shared, 'sigma_j_median': float(np.median(sigma)),
                     'sigma_j_p10': float(np.percentile(sigma, 10)), 'sigma_j_p90': float(np.percentile(sigma, 90)),
                     'spearman_sigma_spacing': _spearman(sigma, spacing),
                     'spearman_sigma_curvature': _spearman(sigma, variation)})
        axes[0, col].scatter(spacing, sigma, s=8, color=COLORS[0], alpha=0.7)
        axes[0, col].axhline(shared, color=COLORS[1], linewidth=1.2, label='shared sigma')
        axes[0, col].set_xlabel('nearest-anchor distance', color=NEUTRAL)
        axes[0, col].set_title(f"Shape {shape}  (Spearman {rows[-1]['spearman_sigma_spacing']:+.2f})", fontsize=10,
                               color=INK)
        axes[1, col].scatter(variation, sigma, s=8, color=COLORS[2], alpha=0.7)
        axes[1, col].axhline(shared, color=COLORS[1], linewidth=1.2)
        axes[1, col].set_xlabel('local normal variation (0 = flat)', color=NEUTRAL)
        axes[1, col].set_title(f"Spearman {rows[-1]['spearman_sigma_curvature']:+.2f}", fontsize=10, color=INK)
        for ax in axes[:, col]:
            _style(ax)
    axes[0, 0].set_ylabel('learned sigma_j', color=NEUTRAL)
    axes[1, 0].set_ylabel('learned sigma_j', color=NEUTRAL)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(root / OUT_DIR / 'per_expert_sigma.png', dpi=140)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(root / OUT_DIR / 'per_expert_sigma.csv', index=False, float_format='%.6g')


def _spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def _slice_axis(data):
    """Axis whose mid-plane cuts the most surface (smallest extent of the surface samples is the normal)."""
    pts = np.asarray(data['surface_points'])
    return int(np.argmin(pts.max(0) - pts.min(0))), pts


def figure_ownership(root, shape_id, variants=('softmax', 'distance', 'gaussian', 'compact'), resolution=300):
    """Which expert each point listens to, on a slice through the shape (seed-42 models).

    Left: arg-max expert (colors only separate neighbouring regions), anchors near the slice and the predicted
    surface. Right: log2 of the effective number of experts exp(entropy). One row per variant."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    data, _, _ = load_dataset(root, dataset_path_for_shape(root, shape_id))
    axis, pts = _slice_axis(data)
    level = round(float(np.median(pts[:, axis])), 3) + 0.0
    others = [i for i in range(3) if i != axis]
    lo, hi = pts.min(0) - 0.05, pts.max(0) + 0.05
    span_u, span_v = hi[others[0]] - lo[others[0]], hi[others[1]] - lo[others[1]]
    if span_v > span_u:                    # draw the long side horizontally
        others = others[::-1]
        span_u, span_v = span_v, span_u
    nu, nv = resolution, max(40, int(resolution * span_v / span_u))
    u = np.linspace(lo[others[0]], hi[others[0]], nu)
    v = np.linspace(lo[others[1]], hi[others[1]], nv)
    uu, vv = np.meshgrid(u, v)
    grid = np.zeros((nu * nv, 3), dtype=np.float32)
    grid[:, others[0]], grid[:, others[1]], grid[:, axis] = uu.ravel(), vv.ravel(), level
    rng = np.random.default_rng(0)
    palette = ListedColormap(rng.permutation(plt.get_cmap('tab20')(np.linspace(0, 1, 20)))[np.arange(256) % 20])

    width = 5.2
    row_height = max(0.8, width * span_v / span_u) + 0.4
    fig, axes = plt.subplots(len(variants), 2, figsize=(2 * width + 1.2, row_height * len(variants) + 0.6),
                             layout='constrained', squeeze=False)
    extent = (u[0], u[-1], v[0], v[-1])
    for row, variant in enumerate(variants):
        model = _seed42_model(root, shape_id, variant, data)
        with torch.no_grad():
            a = torch.cat([model.attention(torch.as_tensor(grid[i:i + 8192])) for i in range(0, len(grid), 8192)])
            sdf = torch.cat([model(torch.as_tensor(grid[i:i + 8192])) for i in range(0, len(grid), 8192)])
        owner = a.argmax(1).numpy().reshape(nv, nu)
        effective = (-(a * a.clamp_min(1e-30).log()).sum(1)).exp().numpy().reshape(nv, nu)
        surface = sdf.numpy().reshape(nv, nu)
        axes[row, 0].imshow(owner, origin='lower', extent=extent, cmap=palette, vmin=0, vmax=255,
                            interpolation='nearest')
        axes[row, 0].contour(uu, vv, surface, levels=[0], colors=INK, linewidths=0.9)
        anchors = model.anchors.numpy()
        near = np.abs(anchors[:, axis] - level) < 0.03
        axes[row, 0].scatter(anchors[near, others[0]], anchors[near, others[1]], s=7, c='white', edgecolors=INK,
                             linewidths=0.4, zorder=3)
        im = axes[row, 1].imshow(np.log2(effective), origin='lower', extent=extent, cmap='Blues', vmin=0, vmax=8)
        axes[row, 1].contour(uu, vv, surface, levels=[0], colors=COLORS[1], linewidths=0.9)
        mean_eff = float(np.exp(np.log(effective).mean()))
        axes[row, 0].set_title(f'{VARIANTS[variant][0]}: arg-max expert', fontsize=9, color=INK, loc='left')
        axes[row, 1].set_title(f'effective experts (geometric mean on the slice {mean_eff:.1f})', fontsize=9,
                               color=INK, loc='left')
        for ax in axes[row]:
            ax.set_aspect('equal')
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ax.spines.values():
                side.set_color(MUTED)
    fig.colorbar(im, ax=axes[:, 1].tolist(), shrink=0.6, label='log2 effective experts (0 = one expert, 8 = all 256)')
    names = 'xyz'
    fig.suptitle(f'Shape {shape_id}, slice {names[axis]} = {round(level, 2) + 0.0:.2f}, seed 42. Line: predicted surface; '
                 f'white dots: anchors within 0.03 of the slice', fontsize=10, color=INK)
    fig.savefig(root / OUT_DIR / f'ownership_{shape_id}.png', dpi=130, bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------------- command line
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['sweep', 'merge', 'stats', 'timing', 'figures', 'all'])
    ap.add_argument('--shapes', nargs='+', default=SHAPES)
    ap.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    ap.add_argument('--models', nargs='+', default=None, help=f'Default: all of {list(VARIANTS)}')
    ap.add_argument('--device', default='auto', help='Training device of this worker (auto, cpu, mps, cuda)')
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--out_dir', default=None, help='Worker folder (default results/attention_ablation/parts/<shapes>)')
    args = ap.parse_args()
    root = Path.cwd()
    if args.command == 'sweep':
        out_dir = args.out_dir or str(PARTS_DIR / '_'.join(args.shapes))
        if args.device != 'auto':          # evaluate the reconstruction grid on the training device as well
            import functools
            import src.run_sweep as sweep_module
            sweep_module.reconstruction_for_run = functools.partial(sweep_module.reconstruction_for_run,
                                                                    device=args.device)
        set_seed(0)
        run_sweep(root, args.shapes, args.seeds, args.models, out_dir, args.epochs, configs_fn=ablation_configs(args.device))
    if args.command in ('merge', 'all'):
        print(merge(root).to_string())
    if args.command in ('stats', 'all'):
        stats(root)
    if args.command in ('timing', 'all'):
        timing(root)
    if args.command in ('figures', 'all'):
        figures(root)


if __name__ == '__main__':
    main()
