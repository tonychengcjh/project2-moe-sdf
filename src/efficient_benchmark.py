"""Role 4 measurements: where the query time goes, how it scales with K, and what each speed-up costs.

Subcommands (outputs in results/efficient_attention/)
  breakdown   query time of the brute-force MoE split into logits, softmax and expert evaluation
              (K = 64, 256; CPU and MPS)                                           -> breakdown.csv
  scaling     query time and cache cost against K for the brute-force MoE, top-k, the separable MoE
              (softmax) and FAVOR+ (r = 128, 512), with the matched MLP as reference -> scaling.csv
  topk_recon  reconstruction metrics for further k (default 32) on the GPU    -> topk_reconstruction.csv
  topk        post hoc top-k on the trained moe_mod_k256 checkpoints (all shapes and seeds):
              test MAE and kept attention mass against k; reconstruction for seed 42 -> topk.csv,
              topk_reconstruction.csv
  favor_moe   post hoc FAVOR+ of the trained moe_mod_k256 attention (seed 42 per shape): total variation
              to the exact softmax and test MAE against r, and against a scaled sigma -> favor_posthoc.csv
  fused       separable softmax query with fused logits vs the earlier [B, K, 3] form and the matched MLP,
              timed in interleaved rounds (ratios are robust to thermal drift)  -> fused_logits.csv
  favor_var   variance exponent |u + v_j*|^2 of the positive random features at the top expert j*
              (relative MSE of one FAVOR+ weight = (exp(.) - 1) / r)      -> favor_variance.csv
  favor_sep   FAVOR+ swapped into the trained moe_sep_k256 checkpoints (train exact, deploy linear)
                                                                                    -> favor_swap.csv
  tables      merged accuracy / speed tables from the sweeps (needs the CSVs above) -> comparison.csv

Timing protocol (notebook 05): fixed batch of 8,192 uniform queries in [-1, 1]^3, 3 warm-up calls,
median of 20 synchronized calls, preprocessing (the FAVOR+ cache) timed separately. Timing runs should
not share the machine with training.

Command line (from the project root):
    python -m src.efficient_benchmark breakdown scaling topk favor_moe favor_sep tables
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.efficient import TopKMoE, favor_attention
from src.evaluation import load_run, load_triangles, reconstruction_reference
from src.models import build_model, count_parameters, matched_mlp_config
from src.run_sweep import MOE_BASE
from src.train import dataset_path_for_shape, load_dataset, predict, synchronize

OUT = Path('results') / 'efficient_attention'
BATCH = 8192
TEAM_RUNS = [Path('results') / 'multi_shape' / 'runs.csv', Path('results') / 'shapenet_airplane' / 'runs.csv']
SWEEP_RUNS = OUT / 'sweep' / 'runs.csv'
TIMING_SHAPE = '100028'


def devices():
    return ['cpu'] + (['mps'] if torch.backends.mps.is_available() else []) + \
        (['cuda'] if torch.cuda.is_available() else [])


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


def write(frame, name):
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / name, index=False, float_format='%.6g')
    print(frame.to_string(index=False, max_rows=60))
    return frame


def timing_data():
    data, _, _ = load_dataset(Path('.'), dataset_path_for_shape(Path('.'), TIMING_SHAPE))
    return data


# ---------------------------------------------------------------- breakdown
def breakdown():
    data, rows = timing_data(), []
    for device in devices():
        for k in (64, 256):
            torch.manual_seed(0)
            moe = build_model(dict(MOE_BASE, experts=k, distance_modulation=True, seed=42), data).to(device).eval()
            mlp = build_model(matched_mlp_config(count_parameters(moe), hidden_layers=3, activation='softplus'),
                              data).to(device).eval()
            x = torch.rand(BATCH, 3, device=device) * 2 - 1
            parts = {'full_moe': lambda: moe(x), 'attention_logits': lambda: moe.attention_logits(x),
                     'attention_softmax': lambda: moe.attention(x), 'expert_values': lambda: moe.expert_values(x),
                     'matched_mlp': lambda: mlp(x)}
            ms = {name: median_ms(fn, device) for name, fn in parts.items()}
            rows.append({'device': device, 'experts': k, 'parameters': count_parameters(moe), **ms,
                         'expert_share': ms['expert_values'] / ms['full_moe'],
                         'moe_over_mlp': ms['full_moe'] / ms['matched_mlp']})
    return write(pd.DataFrame(rows), 'breakdown.csv')


# ---------------------------------------------------------------- scaling with K
def scaling(expert_counts=(32, 64, 128, 256, 512, 1024, 2048), brute_limit=512):
    """Untrained models (timing does not depend on the weights). The brute-force [B, K, H] activations
    need about B K H 4 bytes per layer, so it stops at brute_limit on an 8 GB machine."""
    data, rows = timing_data(), []
    for device in devices():
        reference = build_model(dict(MOE_BASE, experts=256, distance_modulation=True, seed=42), data)
        mlp = build_model(matched_mlp_config(count_parameters(reference), hidden_layers=3, activation='softplus'),
                          data).to(device).eval()
        x = torch.rand(BATCH, 3, device=device) * 2 - 1
        rows.append({'device': device, 'model': 'mlp_matched_k256', 'experts': '', 'features': '',
                     'parameters': count_parameters(mlp), 'query_ms': median_ms(lambda: mlp(x), device)})
        for k in expert_counts:
            base = dict(MOE_BASE, experts=k, distance_modulation=True, seed=42)
            models = {}
            if k <= brute_limit:
                brute = build_model(base, data).to(device).eval()
                models['moe_mod (brute force)'] = (brute, '')
                for top in (t for t in (8, 16, 32, 64) if t < k):
                    models[f'moe_mod top-{top}'] = (TopKMoE(brute, top), '')
            models['moe_sep (softmax)'] = (build_model(dict(base, model='moe_sep'), data).to(device).eval(), '')
            for r in (128, 512):
                models[f'moe_favor r={r}'] = (build_model(dict(base, model='moe_favor', features=r), data)
                                              .to(device).eval(), r)
            for name, (model, r) in models.items():
                row = {'device': device, 'model': name, 'experts': k, 'features': r,
                       'parameters': count_parameters(model), 'query_ms': median_ms(lambda: model(x), device)}
                if r:
                    row['preprocess_ms'] = median_ms(model.precompute, device)
                    row['cache_bytes'] = model.cache_bytes()
                rows.append(row)
                print(device, k, name, f"{row['query_ms']:.3f} ms", flush=True)
            del models
    frame = pd.DataFrame(rows)
    mlp_ms = frame[frame['model'] == 'mlp_matched_k256'].set_index('device')['query_ms']
    frame['over_mlp'] = frame['query_ms'] / frame['device'].map(mlp_ms)
    return write(frame, 'scaling.csv')


def separable_unfused(model, x):
    """The earlier separable softmax query: explicit [B, K, 3] differences and three mixtures."""
    a = torch.softmax(model.attention_logits(x), dim=1)
    normals, beta, readout = model.expert_tables()
    return ((a @ normals) * x).sum(1, keepdim=True) - a @ beta[:, None] \
        + ((a @ readout) * model.features(x)).sum(1, keepdim=True)


def fused(expert_counts=(64, 256, 1024), rounds=7):
    data, rows = timing_data(), []
    for device in devices():
        reference = build_model(dict(MOE_BASE, experts=256, distance_modulation=True, seed=42), data)
        mlp = build_model(matched_mlp_config(count_parameters(reference), hidden_layers=3, activation='softplus'),
                          data).to(device).eval()
        x = torch.rand(BATCH, 3, device=device) * 2 - 1
        for k in expert_counts:
            sep = build_model(dict(MOE_BASE, experts=k, distance_modulation=True, seed=42, model='moe_sep'),
                              data).to(device).eval()
            calls = {'matched MLP': lambda: mlp(x), 'separable, unfused': lambda: separable_unfused(sep, x),
                     'separable, fused': lambda: sep(x)}
            times = {name: [] for name in calls}
            for _ in range(rounds):
                for name, fn in calls.items():
                    times[name].append(median_ms(fn, device, repeats=10))
            mlp_ms = float(np.median(times['matched MLP']))
            for name, values in times.items():
                rows.append({'device': device, 'experts': k, 'model': name, 'query_ms': float(np.median(values)),
                             'over_mlp': float(np.median(values)) / mlp_ms})
                print(device, k, name, f"{rows[-1]['query_ms']:.2f} ms ({rows[-1]['over_mlp']:.2f}x MLP)", flush=True)
    return write(pd.DataFrame(rows), 'fused_logits.csv')


# ---------------------------------------------------------------- post hoc top-k
def team_runs(variant='moe_mod_k256'):
    runs = pd.concat([pd.read_csv(p, dtype={'shape_id': str, 'run_id': str}) for p in TEAM_RUNS if p.exists()])
    runs = runs[(runs['variant'] == variant) & (runs['status'] == 'ok')]
    have = runs['run_id'].map(lambda r: (Path('checkpoints') / r / 'best.pt').exists())
    if not have.all():
        print(f'skipping {int((~have).sum())} runs without a local checkpoint:', sorted(set(runs[~have]['shape_id'])))
    return runs[have].reset_index(drop=True)


def region_mae(pred, data):
    err = np.abs(pred - data['sdf_test'])
    out = {'test_mae': float(err.mean())}
    if 'region_test' in data:
        out['test_mae_near'] = float(err[data['region_test'] > 0].mean())
    return out


def topk(ks=(1, 2, 4, 8, 16, 32, 64, 256), recon_ks=(8, 16), device='cpu'):
    rows, recon_rows, references = [], [], {}
    for run in team_runs().itertuples():
        model, ckpt, data, _ = load_run(Path('.'), run.run_id, device)
        x = torch.as_tensor(data['x_test'], device=device)
        for k in ks:
            wrapped = TopKMoE(model, k)
            pred = predict(wrapped, data['x_test'], device, batch_size=2048)
            mass = torch.cat([wrapped.kept_mass(x[i:i + 2048]) for i in range(0, len(x), 2048)])
            rows.append({'shape_id': run.shape_id, 'seed': run.seed, 'run_id': run.run_id, 'k': k,
                         **region_mae(pred, data), 'kept_mass_mean': float(mass.mean()),
                         'kept_mass_p01': float(mass.quantile(0.01)), 'team_test_mae': run.test_mae})
        print(run.shape_id, run.seed, [f"{r['test_mae']:.5f}" for r in rows[-len(ks):]], flush=True)
        if int(run.seed) == 42:
            version = ckpt['data_version']
            if version not in references:
                references.clear()                            # one grid in memory at a time
                references[version] = reconstruction_reference(load_triangles(Path('.'), version))
            reference = references[version]
            for k in recon_ks:
                metrics = reference.evaluate(predict(TopKMoE(model, k), reference.points, device, batch_size=4096))
                recon_rows.append({'shape_id': run.shape_id, 'run_id': run.run_id, 'k': k,
                                   'chamfer_ratio': metrics['chamfer'] / metrics['chamfer_floor'],
                                   'volume_iou': metrics['volume_iou'], 'components': metrics['components'],
                                   'team_chamfer_ratio': run.chamfer_ratio, 'team_volume_iou': run.volume_iou})
            print('  recon', recon_rows[-len(recon_ks):], flush=True)
            write(pd.DataFrame(recon_rows), 'topk_reconstruction.csv')
        write(pd.DataFrame(rows), 'topk.csv')
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- post hoc FAVOR+
def favor_moe(features=(16, 64, 256, 1024, 4096), scales=(1, 2, 4, 8, 16), device='cpu', chunk=1024):
    rows = []
    runs = team_runs()
    for run in runs[runs['seed'] == 42].itertuples():
        model, _, data, _ = load_run(Path('.'), run.run_id, device)
        x = torch.as_tensor(data['x_test'], device=device)
        with torch.no_grad():
            values = torch.cat([model.expert_values(x[i:i + chunk]) for i in range(0, len(x), chunk)])
        y = data['sdf_test']
        for scale in scales:
            for r in features:
                tv, pred_a, pred_e, eff = [], [], [], []
                for i in range(0, len(x), chunk):
                    approx, exact = favor_attention(model, x[i:i + chunk], r, seed=0, sigma_scale=scale)
                    tv.append(0.5 * (approx - exact).abs().sum(1))
                    pred_a.append((approx * values[i:i + chunk]).sum(1))
                    pred_e.append((exact * values[i:i + chunk]).sum(1))
                    eff.append((-(exact * exact.clamp_min(1e-12).log()).sum(1)).exp())
                pa, pe = torch.cat(pred_a).numpy()[:, None], torch.cat(pred_e).numpy()[:, None]
                rows.append({'shape_id': run.shape_id, 'run_id': run.run_id, 'sigma': float(model.sigma().detach()) * scale,
                             'sigma_scale': scale, 'features': r, 'tv_mean': float(torch.cat(tv).mean()),
                             'effective_experts': float(torch.cat(eff).mean()),
                             'test_mae_favor': float(np.abs(pa - y).mean()),
                             'test_mae_exact': float(np.abs(pe - y).mean()),
                             'sdf_gap_mae': float(np.abs(pa - pe).mean())})
        print(run.shape_id, 'done', flush=True)
        write(pd.DataFrame(rows), 'favor_posthoc.csv')
    return pd.DataFrame(rows)


def favor_var(scales=(1, 2, 4, 8, 16), device='cpu', points=4096):
    """Positive random features estimate exp(u.v) with relative variance (exp(|u + v|^2) - 1) / r
    (Choromanski et al. 2021, Lemma 2). Record that exponent at each query's highest-weight expert."""
    rows = []
    runs = team_runs()
    for run in runs[runs['seed'] == 42].itertuples():
        model, _, data, _ = load_run(Path('.'), run.run_id, device)
        x = torch.as_tensor(data['x_test'][:points], device=device)
        with torch.no_grad():
            for scale in scales:
                sigma = model.log_sigma.exp() * scale
                root = model.temperature ** 0.5
                u = torch.cat([model.query(x) / root, x / sigma], 1)
                v = torch.cat([model.keys / root, model.anchors / sigma], 1)
                top = (u @ v.T - model.anchors.pow(2).sum(1) / (2 * sigma ** 2)).argmax(1)
                e = (u + v[top]).pow(2).sum(1)
                rows.append({'shape_id': run.shape_id, 'run_id': run.run_id, 'sigma_scale': scale,
                             'sigma': float(sigma.detach()), 'exponent_median': float(e.median()),
                             'exponent_p10': float(e.quantile(0.1)), 'exponent_p90': float(e.quantile(0.9))})
    write(pd.DataFrame(rows), 'favor_variance.csv')
    return pd.DataFrame(rows)


def favor_sep(features=(16, 64, 128, 256, 512, 1024, 4096), device='cpu'):
    runs = pd.read_csv(SWEEP_RUNS, dtype={'shape_id': str, 'run_id': str})
    runs = runs[(runs['variant'] == 'moe_sep_k256') & (runs['status'] == 'ok')]
    rows = []
    for run in runs.itertuples():
        model, _, data, _ = load_run(Path('.'), run.run_id, device)
        exact = predict(model, data['x_test'], device)
        for r in features:
            for seed in (0, 1, 2):
                model.set_attention('favor', features=r, seed=seed)
                pred = predict(model, data['x_test'], device)
                rows.append({'shape_id': run.shape_id, 'seed': run.seed, 'run_id': run.run_id, 'features': r,
                             'feature_seed': seed, 'test_mae_swap': float(np.abs(pred - data['sdf_test']).mean()),
                             'test_mae_softmax': float(np.abs(exact - data['sdf_test']).mean())})
            model.set_attention('softmax')
    return write(pd.DataFrame(rows), 'favor_swap.csv')


# ---------------------------------------------------------------- merged tables
def tables():
    """Per-shape seed means of the team's moe_mod_k256 / mlp_matched_k256 and the efficient variants,
    the post hoc top-16 / 32 / 64 MoE, and query times measured here (M2, batch 8,192)."""
    metrics = ['test_mae', 'test_mae_near', 'chamfer_ratio', 'volume_iou', 'sigma', 'effective_experts']
    # Include the additional airplane baseline and the three-model lamp sweep in the main table.
    sources = [*TEAM_RUNS, Path('results/shapenet_airplane_mlp256/runs.csv'),
               Path('results/shapenet_lamp/runs.csv')]
    team = pd.concat([pd.read_csv(p, dtype={'shape_id': str}) for p in sources])
    team = team[team['variant'].isin(['moe_mod_k256', 'mlp_matched_k256', 'mlp_256']) & (team['status'] == 'ok')]
    ours = pd.read_csv(SWEEP_RUNS, dtype={'shape_id': str})
    ours = ours[ours['status'] == 'ok']
    runs = pd.concat([team, ours])
    top = pd.read_csv(OUT / 'topk.csv', dtype={'shape_id': str})
    top = top[top['k'].isin([16, 32, 64])].assign(variant=lambda f: 'moe_mod_k256_top' + f['k'].astype(str))
    runs = pd.concat([runs, top[['shape_id', 'seed', 'variant', 'test_mae', 'test_mae_near']]])
    per_shape = runs.groupby(['variant', 'shape_id'])[[m for m in metrics if m in runs]].mean()
    overall = per_shape.groupby('variant').agg(['mean', 'std'])
    overall.columns = [f'{m}_{s}' for m, s in overall.columns]
    overall['shapes'] = per_shape.groupby('variant').size()
    # paired comparison with the brute-force MoE and the matched MLP over shapes
    for ref in ('moe_mod_k256', 'mlp_matched_k256'):
        base = per_shape.xs(ref, level='variant')['test_mae']
        wins = {}
        for variant in overall.index:
            other = per_shape.xs(variant, level='variant')['test_mae']
            joint = pd.concat([other, base], axis=1, join='inner')
            wins[variant] = f"{int((joint.iloc[:, 0] < joint.iloc[:, 1]).sum())}/{len(joint)}"
        overall[f'mae_better_than_{ref}'] = pd.Series(wins)
    scale = pd.read_csv(OUT / 'scaling.csv') if (OUT / 'scaling.csv').exists() else None
    if scale is not None:
        names = {'mlp_matched_k256': 'mlp_matched_k256', 'moe_mod_k256': 'moe_mod (brute force)',
                 'moe_mod_k256_top16': 'moe_mod top-16', 'moe_mod_k256_top32': 'moe_mod top-32',
                 'moe_mod_k256_top64': 'moe_mod top-64',
                 'moe_sep_k256': 'moe_sep (softmax)', 'moe_favor_k256': 'moe_favor r=128',
                 'moe_favor_r512_k256': 'moe_favor r=512'}
        for device in scale['device'].unique():
            sel = scale[(scale['device'] == device) & (scale['experts'].isin([256, '256']) |
                                                       (scale['model'] == 'mlp_matched_k256'))]
            ms = sel.set_index('model')['query_ms']
            overall[f'query_ms_{device}'] = [ms.get(names.get(v, ''), np.nan) for v in overall.index]
    overall = overall.reset_index()
    write(per_shape.reset_index(), 'comparison_per_shape.csv')
    return write(overall, 'comparison.csv')


def topk_recon(ks=(32,), device=None):
    """Add reconstruction rows for more k (seed 42 per shape) to topk_reconstruction.csv; GPU if available."""
    device = device or ('mps' if torch.backends.mps.is_available() else 'cpu')
    path = OUT / 'topk_reconstruction.csv'
    old = pd.read_csv(path, dtype={'shape_id': str}) if path.exists() else pd.DataFrame()
    rows = [] if old.empty else old[~old['k'].isin(ks)].to_dict('records')
    runs = team_runs()
    for run in runs[runs['seed'] == 42].itertuples():
        model, ckpt, _, _ = load_run(Path('.'), run.run_id, device)
        reference = reconstruction_reference(load_triangles(Path('.'), ckpt['data_version']))
        for k in ks:
            metrics = reference.evaluate(predict(TopKMoE(model, k), reference.points, device, batch_size=4096))
            rows.append({'shape_id': run.shape_id, 'run_id': run.run_id, 'k': k,
                         'chamfer_ratio': metrics['chamfer'] / metrics['chamfer_floor'],
                         'volume_iou': metrics['volume_iou'], 'components': metrics['components'],
                         'team_chamfer_ratio': run.chamfer_ratio, 'team_volume_iou': run.volume_iou})
            print(run.shape_id, k, f"chamfer/floor {rows[-1]['chamfer_ratio']:.4f} (full {run.chamfer_ratio:.4f})",
                  f"IoU {metrics['volume_iou']:.4f} (full {run.volume_iou:.4f})", flush=True)
        del reference
        write(pd.DataFrame(rows).sort_values(['shape_id', 'k']), 'topk_reconstruction.csv')
    return pd.DataFrame(rows)


COMMANDS = {'breakdown': breakdown, 'topk_recon': topk_recon, 'scaling': scaling, 'topk': topk, 'favor_moe': favor_moe,
            'fused': fused, 'favor_var': favor_var, 'favor_sep': favor_sep, 'tables': tables}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('commands', nargs='+', choices=list(COMMANDS))
    args = ap.parse_args()
    torch.manual_seed(0)
    for name in args.commands:
        print(f'== {name}', flush=True)
        COMMANDS[name]()


if __name__ == '__main__':
    main()
