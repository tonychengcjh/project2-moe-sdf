"""Report figures built from the committed result CSVs and the processed meshes (nothing is trained).

Figures in results/final/figures/ (PDF for the report, PNG at 300 dpi for previews)
  fig1_shapes          the evaluated shapes: the Thingi10K shapes of results/multi_shape and every ShapeNet shape
                       with a results/shapenet_<name>/runs.csv, ordered as in Table 1
  fig2_main            Table 1 as a dot plot: test MAE, near-surface MAE and Chamfer / floor for the modulated MoE
                       K=256, the parameter-matched MLP and MLP 256 (seed mean ± SD, 100 epochs)
  fig3_experts         Table 2: mean test MAE over the Thingi10K shapes against the number of experts
  fig4_tradeoff        accuracy against query time: geometric mean over the Thingi10K shapes of the test MAE
                       relative to the matched MLP, against the CPU time of results/final/timing.csv
  captions.md          draft captions with the data sources

Run src/final_tables.py first. Command line (from the project root):
    python -m src.final_figures [--skip_shapes]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from src.final_tables import (LARGE, MATCHED, MOE, OUT as TABLES, RESULTS, load_runs, main_runs, shape_info,
                              comparison_table)

OUT = TABLES / 'figures'
COLORS = {MOE: '#257de0', MATCHED: '#f47230', LARGE: '#00b894', 'plain': '#8a8a8a', 'efficient': '#6a4ce2'}
MARKERS = {MOE: 'o', MATCHED: 's', LARGE: '^'}
LABELS = {MOE: 'Modulated MoE, K = 256 (15.6k params)', MATCHED: 'Matched MLP (15.7k params)',
          LARGE: 'MLP 256 (132.9k params)'}
INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'axes.edgecolor': '#b0b0b0',
    'axes.linewidth': 0.6, 'xtick.color': MUTED, 'ytick.color': INK, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.0, 'axes.spines.top': False, 'axes.spines.right': False,
    'pdf.fonttype': 42, 'savefig.dpi': 300})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(OUT / f'{name}.png', bbox_inches='tight')
    plt.close(fig)


def table1():
    return comparison_table(main_runs(100), shape_info())


def label(row):
    return row['shape']


# ---------------------------------------------------------------- figure 1
def shape_note(row):
    if row['genus'] == '':
        n = int(row['components'])
        return f"{n} component{'s' if n != 1 else ''}"
    return f"genus {row['genus']}"


def fig_shapes(table):
    versions = {}
    for path in [RESULTS / 'multi_shape' / 'shapes.csv'] + list(RESULTS.glob('shapenet_*/shapes.csv')):
        for _, r in pd.read_csv(path, dtype={'shape_id': str}).iterrows():
            versions.setdefault(r['shape_id'], r['data_version'])
    n = len(table)
    cols = 4 if n <= 12 else 5
    rows = int(np.ceil(n / cols))
    fig = plt.figure(figsize=(7.0, 7.0 / cols * 1.32 * rows))
    light = np.array([0.35, -0.55, 0.75]) / np.linalg.norm([0.35, -0.55, 0.75])
    base = np.array([0.62, 0.66, 0.71])
    for i, (_, row) in enumerate(table.iterrows()):
        tri = np.load(Path('data/processed') / versions[row['shape_id']] / 'normalized_mesh.npz')['triangles']
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
        shade = 0.30 + 0.70 * np.abs(normal @ light)
        ax = fig.add_subplot(rows, cols, i + 1, projection='3d')
        ax.add_collection3d(Poly3DCollection(tri, facecolors=np.clip(shade[:, None] * base, 0, 1), linewidths=0,
                                             rasterized=True))
        lo, hi = tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)
        c, r = (lo + hi) / 2, (hi - lo).max() / 2
        ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
        ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=28, azim=-55); ax.set_axis_off()
        ax.set_title(f"{label(row)}\n{shape_note(row)}", fontsize=7.5, pad=-2, color=INK)
    fig.subplots_adjust(wspace=0.0, hspace=0.15, left=0, right=1, top=0.97, bottom=0)
    save(fig, 'fig1_shapes')


# ---------------------------------------------------------------- figure 2
def fig_main(table):
    panels = [('test_mae', 'Test MAE (×10⁻³, log)', True, 1e3),
              ('test_mae_near', 'Near-surface MAE (×10⁻³, log)', True, 1e3),
              ('chamfer_ratio', 'Chamfer / sampling floor', False, 1.0)]
    n = len(table)
    y = np.arange(n)[::-1].astype(float)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 0.27 * n + 1.1), sharey=True,
                             gridspec_kw={'wspace': 0.08})
    offsets = {MOE: 0.22, MATCHED: 0.0, LARGE: -0.22}
    shapenet_start = (table['dataset'] == 'ShapeNet').to_numpy().nonzero()[0]
    for ax, (metric, title, log, scale) in zip(axes, panels):
        for v in (MATCHED, LARGE, MOE):
            mean = table[f'{metric}_{v}_mean'].to_numpy() * scale
            std = table[f'{metric}_{v}_std'].to_numpy() * scale
            ax.errorbar(mean, y + offsets[v], xerr=std, fmt=MARKERS[v], ms=4.2, color=COLORS[v], mec='white',
                        mew=0.6, elinewidth=1.0, capsize=0, label=LABELS[v], zorder=3)
        if log:
            ax.set_xscale('log')
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(title)
        ax.grid(axis='x', color=GRID, lw=0.6, which='major'); ax.set_axisbelow(True)
        for yy in y[1:]:
            ax.axhline(yy + 0.5, color='#eeeeee', lw=0.6, zorder=0)
        if len(shapenet_start):
            ax.axhline(y[shapenet_start[0]] + 0.5, color='#9a9a9a', lw=0.6, ls=(0, (3, 2)))
        ax.spines['left'].set_visible(False)
    axes[0].set_yticks(y, [f"{r['shape']}" for _, r in table.iterrows()])
    axes[0].set_ylim(-0.7, n - 0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(LABELS[v]) for v in (MOE, MATCHED, LARGE)]
    axes[0].legend([handles[i] for i in order], [labels[i] for i in order], loc='lower left', ncol=3,
                   frameon=False, bbox_to_anchor=(0.0, 1.0), handletextpad=0.3, columnspacing=1.4,
                   borderaxespad=0.3)
    save(fig, 'fig2_main')


# ---------------------------------------------------------------- figure 3
def fig_experts():
    k = pd.read_csv(TABLES / 'expert_count.csv')
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    series = [('moe_mean_mae', 'Plain MoE', COLORS['plain'], 'D', (0, (4, 2))),
              ('mlp_matched_mean_mae', 'Matched MLP', COLORS[MATCHED], 's', '-'),
              ('moe_mod_mean_mae', 'Modulated MoE', COLORS[MOE], 'o', '-')]
    for col, name, color, marker, ls in series:
        values = k[col] * 1e3
        ax.plot(k['experts'], values, color=color, marker=marker, ms=5, lw=2, ls=ls, mec='white', mew=0.6)
        ax.annotate(name, (k['experts'].iloc[-1], values.iloc[-1]), xytext=(6, 0), textcoords='offset points',
                    va='center', fontsize=7.5, color=INK)
    ax.set_xscale('log', base=2)
    ax.set_xticks(k['experts'], [str(v) for v in k['experts']])
    ax.set_xlim(k['experts'].min() / 1.25, k['experts'].max() * 2.4)
    ax.set_ylim(0, None)
    ax.set_xlabel('Number of experts K')
    ax.set_ylabel('Mean test MAE (×10⁻³)')
    ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
    save(fig, 'fig3_experts')


# ---------------------------------------------------------------- figure 4
def seed_means(runs, variant):
    part = runs[runs['variant'] == variant]
    return part.groupby('shape_id')['test_mae'].mean()


def fig_tradeoff():
    team = load_runs('multi_shape', 'Thingi10K')
    shapes = sorted(team['shape_id'].unique())
    reference = seed_means(team, MATCHED).reindex(shapes)
    accuracy = {name: seed_means(team, v).reindex(shapes) for name, v in
                [('mlp_matched_k256', MATCHED), ('mlp_256', LARGE), ('moe_mod_k256', MOE), ('moe_k256', 'moe_k256')]}
    topk = pd.read_csv(RESULTS / 'efficient_attention' / 'topk.csv', dtype={'shape_id': str})
    for k in (32, 64):
        accuracy[f'moe_mod_k256 top-{k}'] = topk[topk['k'] == k].groupby('shape_id')['test_mae'].mean().reindex(shapes)
    sweep = pd.read_csv(RESULTS / 'efficient_attention' / 'sweep' / 'runs.csv', dtype={'shape_id': str})
    sweep = sweep[sweep['status'] == 'ok']
    for v in ('moe_sep_k256', 'moe_favor_k256', 'moe_favor_r512_k256'):
        accuracy[v] = seed_means(sweep, v).reindex(shapes)
    timing = pd.read_csv(TABLES / 'timing.csv')
    timing = timing[timing['device'] == 'cpu'].set_index('model')['query_ms']
    points = {
        'mlp_matched_k256': ('Matched MLP', COLORS[MATCHED], 's', (6, -8)),
        'mlp_256': ('MLP 256', COLORS[LARGE], '^', (6, 2)),
        'moe_k256': ('Plain MoE', COLORS['plain'], 'D', (-6, 0)),
        'moe_mod_k256': ('Modulated MoE, all 256 experts', COLORS[MOE], 'o', (6, -11)),
        'moe_mod_k256 top-64': ('top-64', COLORS[MOE], 'o', (0, 10)),
        'moe_mod_k256 top-32': ('top-32', COLORS[MOE], 'o', (-7, 0)),
        'moe_sep_k256': ('Separable MoE', COLORS['efficient'], 'P', (6, 0)),
        'moe_favor_k256': ('FAVOR+ r = 128', COLORS['efficient'], 'X', (6, 3)),
        'moe_favor_r512_k256': ('FAVOR+ r = 512', COLORS['efficient'], 'X', (6, -5)),
    }
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    rows = []
    for key, (name, color, marker, offset) in points.items():
        ratio = accuracy[key] / reference
        if ratio.isna().any():
            raise ValueError(f'{key}: missing shapes {list(ratio[ratio.isna()].index)}')
        g = float(np.exp(np.log(ratio).mean()))
        t = float(timing[key])
        rows.append({'model': key, 'cpu_query_ms': t, 'mae_ratio_geomean': g, 'shapes': len(ratio)})
        ax.scatter(t, g, s=34, marker=marker, color=color, edgecolor='white', linewidth=0.6, zorder=3)
        ha = 'right' if offset[0] < 0 or key == 'moe_mod_k256' else ('center' if offset[0] == 0 else 'left')
        ax.annotate(name, (t, g), xytext=offset, textcoords='offset points', ha=ha, va='center', fontsize=7,
                    color=INK)
    order = ['moe_mod_k256', 'moe_mod_k256 top-64', 'moe_mod_k256 top-32']
    xs = [timing[k] for k in order]; ys = [r['mae_ratio_geomean'] for k in order for r in rows if r['model'] == k]
    ax.plot(xs, ys, color=COLORS[MOE], lw=1, alpha=0.5, zorder=2)
    ax.axhline(1.0, color='#9a9a9a', lw=0.7, ls=(0, (3, 2)))
    ax.set_xscale('log')
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
    ax.set_xlabel('Query time on CPU, ms per 8,192 points (log scale, one machine)')
    ax.set_ylabel('Test MAE relative to matched MLP\n(geometric mean over shapes)')
    ax.grid(color=GRID, lw=0.6, which='major'); ax.set_axisbelow(True)
    ax.set_ylim(0.5, None)
    ax.text(0.01, 0.02, 'lower left is better', transform=ax.transAxes, ha='left', va='bottom', fontsize=6.5,
            color=MUTED)
    pd.DataFrame(rows).to_csv(OUT / 'fig4_tradeoff_data.csv', index=False, float_format='%.6g')
    save(fig, 'fig4_tradeoff')
    return len(shapes)


CAPTIONS = """# Figure captions (draft)

**Figure 1.** The evaluated shapes, ordered as in Table 1: Thingi10K shapes by topological genus, then ShapeNet.
Meshes are the normalized ground-truth surfaces used for SDF sampling (data/processed/*/normalized_mesh.npz).

**Figure 2.** Per-shape comparison of the modulated MoE (K = 256) with a coordinate MLP of the same parameter count and
with a 3 × 256 MLP that has 8.5 times more parameters. Points are the mean over seeds 42, 43 and 44 and bars one sample
standard deviation; 100 epochs. Lower is better in all panels. Source: results/final/main_100ep.csv.

**Figure 3.** Mean test MAE over the {thingi} Thingi10K shapes against the number of experts, for plain attention
(equation 3), distance-modulated attention and the parameter-matched MLP at each K (100 epochs, three seeds).
Source: results/final/expert_count.csv.

**Figure 4.** Accuracy against query cost. Vertical axis: test MAE divided by the matched MLP's test MAE on the same
shape, geometric mean over the {thingi} Thingi10K shapes (seed means; 100 epochs). Horizontal axis: median CPU time
for 8,192 queries, all models timed in one session on one machine (results/final/timing.csv). Top-k rows evaluate the
trained modulated MoE on its k largest-logit experts without retraining. Data: results/final/figures/fig4_tradeoff_data.csv.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--skip_shapes', action='store_true', help='Skip the slow mesh rendering of figure 1')
    args = ap.parse_args()
    table = table1()
    OUT.mkdir(parents=True, exist_ok=True)
    fig_main(table)
    fig_experts()
    thingi = fig_tradeoff()
    if not args.skip_shapes:
        fig_shapes(table)
    (OUT / 'captions.md').write_text(CAPTIONS.replace('{thingi}', str(thingi)))
    print('\n'.join(sorted(p.name for p in OUT.iterdir())))


if __name__ == '__main__':
    main()
