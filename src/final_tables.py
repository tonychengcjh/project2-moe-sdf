"""Final result tables for the report, built only from the CSV files the team already committed.

Nothing is trained or re-evaluated here. Every number comes from a runs.csv written by src/run_sweep.py (or the
sweeps built on it), so rerunning this script after new runs are committed updates every table. New ShapeNet
shapes are picked up automatically from any results/shapenet_<name>/runs.csv (Eikonal folders excluded).

Statistics follow src/run_sweep.py: per shape and model, the mean and sample standard deviation over seeds; a
comparison counts as better or worse when the difference of seed means exceeds two standard errors,
SE = sqrt(s_a^2 / n_a + s_b^2 / n_b), and as a tie otherwise. With three seeds this is an indicative threshold,
not a formal test.

Outputs in results/final/ (CSV for analysis, Markdown for the report)
  main_100ep.*        Table 1: MoE K=256 (modulated) vs parameter-matched MLP vs MLP 256, 100 epochs,
                      every Thingi10K shape of results/multi_shape and every ShapeNet shape
  main_300ep.*        Table 1b: the same comparison after 300 epochs (Thingi10K, results/epochs300)
  win_counts.csv      better / tie / worse counts behind Tables 1 and 1b, per metric and reference
  expert_count.*      Table 2: plain vs modulated MoE and matched MLP at K = 64, 128, 256 (results/multi_shape)
  eikonal.*           Table 6: L1-only vs L1 + 0.1 Eikonal on the ShapeNet airplane, three seeds
  sources.csv         code versions and run counts behind every table
  headline.md         the numbers quoted in the report text, each with its source table

Command line (from the project root):
    python -m src.final_tables
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path('results')
OUT = RESULTS / 'final'
MOE, MATCHED, LARGE = 'moe_mod_k256', 'mlp_matched_k256', 'mlp_256'
MAIN_MODELS = [MOE, MATCHED, LARGE]
METRICS = {'test_mae': False, 'test_mae_near': False, 'chamfer_ratio': False, 'volume_iou': True}  # True: higher is better
METRIC_LABELS = {'test_mae': 'Test MAE', 'test_mae_near': 'Near-surface MAE', 'chamfer_ratio': 'Chamfer / floor',
                 'volume_iou': 'Volume IoU'}
SHORT_NAMES = {'100028': 'Three blocks (100028)', '278455': 'Balloons', '101636': 'Spherical-harmonic sphere',
               '789077': 'Cuckoo clock', '255522': 'Necklace rack', '101341': 'Lightsaber part',
               '1336194': 'Pocket PiGRRL case', '66479': 'PCB vise', '509312': 'Catalan wireframe polyhedron',
               '49208': 'Snowflake ornament', '48495': 'Star flake'}


# ---------------------------------------------------------------- loading
def load_runs(folder, dataset):
    frame = pd.read_csv(RESULTS / folder / 'runs.csv', dtype={'shape_id': str})
    frame = frame[frame['status'] == 'ok'].copy()
    frame['source'] = folder
    frame['dataset'] = dataset
    return frame


def shapenet_folders():
    return sorted(p.parent.name for p in RESULTS.glob('shapenet_*/runs.csv') if 'eikonal' not in p.parent.name)


def shapenet_names():
    names = {}
    for path in Path('configs').glob('shapenet_*.json'):
        config = json.loads(path.read_text())
        model = config.get('reported_model', {}).get('model_id')
        if model:
            names[model] = f"ShapeNet {config.get('category', path.stem.replace('shapenet_', ''))}"
    return names


def shape_info():
    info = {}
    for path in list(RESULTS.glob('multi_shape/shapes.csv')) + list(RESULTS.glob('shapenet_*/shapes.csv')):
        for _, row in pd.read_csv(path, dtype={'shape_id': str}).iterrows():
            info.setdefault(row['shape_id'], row)
    names = shapenet_names()
    rows = []
    for shape_id, row in info.items():
        genus = row['genus']
        rows.append({'shape_id': shape_id,
                     'shape': SHORT_NAMES.get(shape_id) or names.get(shape_id) or f'ShapeNet {shape_id[:8]}',
                     'genus': '' if pd.isna(genus) else int(genus),
                     'components': int(row['true_components'])})
    return pd.DataFrame(rows).set_index('shape_id')


def main_runs(epochs):
    if epochs == 100:
        parts = [load_runs('multi_shape', 'Thingi10K')] + [load_runs(f, 'ShapeNet') for f in shapenet_folders()]
    else:
        parts = [load_runs('epochs300', 'Thingi10K')]
    runs = pd.concat(parts, ignore_index=True)
    runs = runs[runs['variant'].isin(MAIN_MODELS)]
    duplicated = runs.duplicated(['shape_id', 'variant', 'seed'], keep=False)
    if duplicated.any():
        raise ValueError(f'Duplicate runs for one shape, model and seed:\n{runs[duplicated]}')
    return runs


# ---------------------------------------------------------------- statistics
def seed_stats(runs, metrics=METRICS):
    grouped = runs.groupby(['dataset', 'shape_id', 'variant'])
    stats = grouped[list(metrics)].agg(['mean', 'std', 'count'])
    stats.columns = [f'{m}_{s}' for m, s in stats.columns]
    return stats.reset_index()


def verdict(a, b, metric):
    """+1 when model a is better than b by more than 2 SE, -1 when worse, 0 otherwise."""
    diff = a[f'{metric}_mean'] - b[f'{metric}_mean']
    se = np.sqrt(a[f'{metric}_std'] ** 2 / a[f'{metric}_count'] + b[f'{metric}_std'] ** 2 / b[f'{metric}_count'])
    if not np.isfinite(se) or abs(diff) <= 2 * se:
        return 0
    better = diff > 0 if METRICS[metric] else diff < 0
    return 1 if better else -1


def comparison_table(runs, info):
    stats = seed_stats(runs).set_index(['shape_id', 'variant'])
    rows = []
    for shape_id in stats.index.get_level_values(0).unique():
        if not all((shape_id, v) in stats.index for v in MAIN_MODELS):
            continue
        row = {'dataset': stats.loc[(shape_id, MOE), 'dataset'], 'shape_id': shape_id, **info.loc[shape_id].to_dict(),
               'seeds': int(stats.loc[(shape_id, MOE), 'test_mae_count'])}
        for metric in METRICS:
            for v in MAIN_MODELS:
                row[f'{metric}_{v}_mean'] = stats.loc[(shape_id, v), f'{metric}_mean']
                row[f'{metric}_{v}_std'] = stats.loc[(shape_id, v), f'{metric}_std']
            for ref in (MATCHED, LARGE):
                row[f'{metric}_vs_{ref}'] = verdict(stats.loc[(shape_id, MOE)], stats.loc[(shape_id, ref)], metric)
                row[f'{metric}_rel_{ref}'] = row[f'{metric}_{MOE}_mean'] / row[f'{metric}_{ref}_mean'] - 1
        rows.append(row)
    table = pd.DataFrame(rows)
    order = {'Thingi10K': 0, 'ShapeNet': 1}
    table['_g'] = pd.to_numeric(table['genus'], errors='coerce').fillna(-1)
    table = table.sort_values(['dataset', '_g', 'shape_id'], key=lambda s: s.map(order) if s.name == 'dataset' else s)
    return table.drop(columns='_g').reset_index(drop=True)


def win_counts(table, label):
    rows = []
    for dataset, part in [('all', table)] + list(table.groupby('dataset')):
        for metric in METRICS:
            for ref in (MATCHED, LARGE):
                v = part[f'{metric}_vs_{ref}']
                rows.append({'table': label, 'dataset': dataset, 'metric': metric, 'reference': ref,
                             'shapes': len(part), 'moe_better': int((v == 1).sum()), 'tie': int((v == 0).sum()),
                             'moe_worse': int((v == -1).sum()),
                             'mean_relative_difference': float(part[f'{metric}_rel_{ref}'].mean())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- formatting
def fmt(mean, std, metric):
    if metric.startswith('test_mae'):
        return f'{mean * 1e3:.2f} ± {std * 1e3:.2f}'
    return f'{mean:.3f} ± {std:.3f}'


MARK = {1: 'better', 0: 'tie', -1: 'worse'}


def markdown_main(table, counts, title, note):
    lines = [f'## {title}', '', note, '']
    for metric in METRICS:
        unit = ' (×10⁻³)' if metric.startswith('test_mae') else ''
        lines += [f'### {METRIC_LABELS[metric]}{unit}', '',
                  '| Dataset | Shape | Genus | MoE K=256 | Matched MLP | MLP 256 | MoE vs matched | MoE vs MLP 256 |',
                  '|---|---|---:|---:|---:|---:|---|---|']
        for _, r in table.iterrows():
            cells = [fmt(r[f'{metric}_{v}_mean'], r[f'{metric}_{v}_std'], metric) for v in MAIN_MODELS]
            lines.append(f"| {r['dataset']} | {r['shape']} | {r['genus']} | " + ' | '.join(cells) +
                         f" | {MARK[r[f'{metric}_vs_{MATCHED}']]} | {MARK[r[f'{metric}_vs_{LARGE}']]} |")
        c = counts[(counts['dataset'] == 'all') & (counts['metric'] == metric)].set_index('reference')
        summary = '; '.join(f"vs {'matched MLP' if ref == MATCHED else 'MLP 256'}: "
                            f"{c.loc[ref, 'moe_better']} better / {c.loc[ref, 'tie']} tie / {c.loc[ref, 'moe_worse']} worse, "
                            f"mean relative difference {c.loc[ref, 'mean_relative_difference']:+.1%}"
                            for ref in (MATCHED, LARGE))
        lines += ['', f'All {len(table)} shapes, {summary}.', '']
    return '\n'.join(lines)


def write(frame, name):
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / name, index=False, float_format='%.6g')


# ---------------------------------------------------------------- tables
def main_tables(info):
    outputs, all_counts = {}, []
    notes = {100: 'Mean ± sample standard deviation over seeds 42, 43, 44; 100 epochs, Adam 1e-3, batch 512, L1 loss; '
                  'best validation checkpoint. Better / worse: difference of seed means larger than 2 SE.',
             300: 'Same protocol with 300 epochs (Thingi10K only).'}
    for epochs, name in ((100, 'main_100ep'), (300, 'main_300ep')):
        runs = main_runs(epochs)
        table = comparison_table(runs, info)
        counts = win_counts(table, name)
        write(table, f'{name}.csv')
        title = f'Table {"1" if epochs == 100 else "1b"}: modulated MoE K=256 vs coordinate MLPs, {epochs} epochs'
        (OUT / f'{name}.md').write_text(markdown_main(table, counts, title, notes[epochs]))
        outputs[name] = (runs, table, counts)
        all_counts.append(counts)
    write(pd.concat(all_counts, ignore_index=True), 'win_counts.csv')
    return outputs


def expert_count_table():
    runs = load_runs('multi_shape', 'Thingi10K')
    stats = seed_stats(runs, {'test_mae': False}).set_index(['shape_id', 'variant'])
    shapes = stats.index.get_level_values(0).unique()
    rows = []
    for k in (64, 128, 256):
        row = {'experts': k}
        for kind in ('moe', 'moe_mod', 'mlp_matched'):
            row[f'{kind}_mean_mae'] = float(np.mean([stats.loc[(s, f'{kind}_k{k}'), 'test_mae_mean'] for s in shapes]))
        for kind in ('moe', 'moe_mod'):
            v = [verdict(stats.loc[(s, f'{kind}_k{k}')], stats.loc[(s, f'mlp_matched_k{k}')], 'test_mae') for s in shapes]
            row[f'{kind}_vs_matched'] = f'{v.count(1)}/{v.count(0)}/{v.count(-1)}'
        rows.append(row)
    table = pd.DataFrame(rows)
    write(table, 'expert_count.csv')
    lines = ['## Table 2: plain vs modulated MoE against the matched MLP, by number of experts', '',
             f'Mean over the {len(shapes)} Thingi10K shapes of the three-seed mean test MAE (×10⁻³), 100 epochs. '
             'Counts: shapes where the MoE is better / tie / worse than the parameter-matched MLP (2 SE rule).', '',
             '| K | Plain MoE | Modulated MoE | Matched MLP | Plain vs matched | Modulated vs matched |',
             '|---:|---:|---:|---:|---|---|']
    for _, r in table.iterrows():
        lines.append(f"| {r['experts']} | {r['moe_mean_mae'] * 1e3:.2f} | {r['moe_mod_mean_mae'] * 1e3:.2f} | "
                     f"{r['mlp_matched_mean_mae'] * 1e3:.2f} | {r['moe_vs_matched']} | {r['moe_mod_vs_matched']} |")
    (OUT / 'expert_count.md').write_text('\n'.join(lines) + '\n')
    return runs, table


def eikonal_table():
    base = load_runs('shapenet_airplane', 'ShapeNet')
    eik = pd.concat([load_runs(f, 'ShapeNet') for f in ('shapenet_airplane_eikonal', 'shapenet_airplane_eikonal_s43_44')],
                    ignore_index=True)
    rows = []
    for model in (MOE, MATCHED):
        a = seed_stats(base[base['variant'] == model]).iloc[0]
        b = seed_stats(eik[eik['variant'] == model]).iloc[0]
        for metric in METRICS:
            rows.append({'model': model, 'metric': metric, 'l1_mean': a[f'{metric}_mean'], 'l1_std': a[f'{metric}_std'],
                         'eikonal_mean': b[f'{metric}_mean'], 'eikonal_std': b[f'{metric}_std'],
                         'seeds': int(b[f'{metric}_count']),
                         'relative_change': b[f'{metric}_mean'] / a[f'{metric}_mean'] - 1,
                         'eikonal_effect': MARK[verdict(b, a, metric)]})
    table = pd.DataFrame(rows)
    write(table, 'eikonal.csv')
    lines = ['## Table 6: Eikonal regularization on the ShapeNet airplane', '',
             'L1 loss alone vs L1 + 0.1 × mean (‖∇s‖ − 1)², seeds 42, 43, 44, 100 epochs. '
             'Effect: whether adding the Eikonal term is better / tie / worse (2 SE rule).', '',
             '| Model | Metric | L1 only | L1 + Eikonal | Change | Effect |', '|---|---|---:|---:|---:|---|']
    for _, r in table.iterrows():
        lines.append(f"| {'Modulated MoE K=256' if r['model'] == MOE else 'Matched MLP'} | {METRIC_LABELS[r['metric']]} | "
                     f"{fmt(r['l1_mean'], r['l1_std'], r['metric'])} | {fmt(r['eikonal_mean'], r['eikonal_std'], r['metric'])} | "
                     f"{r['relative_change']:+.1%} | {r['eikonal_effect']} |")
    (OUT / 'eikonal.md').write_text('\n'.join(lines) + '\n')
    return pd.concat([base, eik]), table


def sources(groups):
    rows = []
    for name, runs in groups.items():
        for (source, commit), part in runs.groupby(['source', 'git_commit']):
            rows.append({'table': name, 'source': source, 'git_commit': commit, 'runs': len(part)})
    write(pd.DataFrame(rows), 'sources.csv')


def headline(outputs, expert, eikonal):
    c = pd.concat([o[2] for o in outputs.values()])
    t100 = outputs['main_100ep'][1]

    def wins(table, dataset, metric, ref):
        r = c[(c['table'] == table) & (c['dataset'] == dataset) & (c['metric'] == metric) & (c['reference'] == ref)].iloc[0]
        return (f"{r['moe_better']}/{r['tie']}/{r['moe_worse']} of {r['shapes']}, "
                f"mean relative difference {r['mean_relative_difference']:+.1%}")

    lines = ['# Headline numbers', '', 'Generated by src/final_tables.py from committed CSVs. Win counts are '
             'better / tie / worse for the modulated MoE K=256 (2 SE rule).', '']
    for table, label in (('main_100ep', 'Table 1, 100 epochs'), ('main_300ep', 'Table 1b, 300 epochs')):
        datasets = ['all'] + sorted(set(c[c['table'] == table]['dataset']) - {'all'})
        for ref, ref_label in ((MATCHED, 'parameter-matched MLP'), (LARGE, 'MLP 256')):
            for dataset in datasets:
                lines.append(f'- {label}, {dataset}, test MAE vs {ref_label}: {wins(table, dataset, "test_mae", ref)}')
    for dataset in sorted(set(t100['dataset'])):
        part = t100[t100['dataset'] == dataset]
        lines.append(f"- Table 1, {dataset} shapes: {', '.join(part['shape'])}")
    for _, r in expert.iterrows():
        lines.append(f"- Table 2, K={r['experts']}: mean test MAE plain {r['moe_mean_mae'] * 1e3:.2f}, modulated "
                     f"{r['moe_mod_mean_mae'] * 1e3:.2f}, matched MLP {r['mlp_matched_mean_mae'] * 1e3:.2f} (×10⁻³); "
                     f"plain vs matched {r['moe_vs_matched']}, modulated vs matched {r['moe_mod_vs_matched']}")
    for _, r in eikonal[eikonal['metric'] == 'test_mae'].iterrows():
        lines.append(f"- Table 6, {r['model']}: Eikonal changes test MAE by {r['relative_change']:+.1%} ({r['eikonal_effect']})")
    timing = OUT / 'timing.csv'
    if timing.exists():
        t = pd.read_csv(timing)
        t = t[t['device'] == 'cpu'].set_index('model')
        for model in ('mlp_256', 'moe_mod_k256', 'moe_mod_k256 top-32', 'compact_k256 top-8', 'moe_sep_k256',
                      'moe_favor_k256'):
            if model in t.index:
                lines.append(f"- Timing (CPU, results/final/timing.csv): {model} {t.loc[model, 'query_ms']:.1f} ms per "
                             f"8,192 queries, {t.loc[model, 'over_matched_mlp']:.1f}x the matched MLP")
    (OUT / 'headline.md').write_text('\n'.join(lines) + '\n')


def main():
    info = shape_info()
    outputs = main_tables(info)
    expert_runs, expert = expert_count_table()
    eikonal_runs, eikonal = eikonal_table()
    sources({'main_100ep': outputs['main_100ep'][0], 'main_300ep': outputs['main_300ep'][0],
             'expert_count': expert_runs, 'eikonal': eikonal_runs})
    headline(outputs, expert, eikonal)
    print((OUT / 'headline.md').read_text())


if __name__ == '__main__':
    main()
