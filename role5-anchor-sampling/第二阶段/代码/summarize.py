"""Verify all expected fits and write tidy per-run and paired experiment tables plus figures."""
import csv
import math
from statistics import mean, stdev

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage

from phase2 import MODES, RECORDS, ROOT, SHAPES, folder, pairs, read, trigger

DATA = ROOT / '结果' / '数据'
FIG = ROOT / '结果' / '图表'
NAMES = {'101636': 'Harmonic sphere', '509312': 'Wireframe', '48495': 'Star flake'}
METRICS = ('mae', 'mae_near', 'mae_uniform', 'volume_iou', 'volume_iou_step_001', 'chamfer',
           'sigma_init', 'best_sigma')
COLORS = {'random': '#a95224', 'fps': '#176998'}
METHODS = ('random', 'fps')


def csvfile(name, rows):
    with (DATA / name).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summaries():
    modes = MODES if trigger() else ('auto',)
    widths = read(RECORDS / 'shared_widths.json')
    runs, contrasts, groups = [], [], []
    for mode in modes:
        for shape in SHAPES:
            per_method = {m: [] for m in METHODS}
            for seed in pairs.SEEDS:
                records = {}
                for method in METHODS:
                    path = folder(mode, shape, seed, method)
                    info, rec = (read(path/name) for name in ('metrics.json', 'reconstruction.json'))
                    assert info['shape_id'] == shape and info['config']['seed'] == seed
                    assert info['config']['experts'] == 128 and info['config']['anchor_sampling'] == method
                    assert info['source_commit'] == pairs.COMMIT and info['n_test'] == 8192
                    assert rec['chamfer'] is not None and math.isfinite(rec['chamfer'])
                    row = dict(mode=mode, shape=shape, seed=seed, method=method, dataset=info['dataset_version'],
                               best_epoch=info['best_epoch'], val_mae=info['val_mae'],
                               mae=info['test']['mae'], mae_near=info['test']['mae_near'],
                               mae_uniform=info['test']['mae_uniform'], sigma_init=info['sigma_init'],
                               **{k:rec[k] for k in ('best_sigma','volume_iou','volume_iou_step_001','chamfer',
                                  'chamfer_floor','components','true_components','intersection','union','step',
                                  'test_replay_max_abs_delta','sha256_best_pt')})
                    if mode == 'shared':
                        assert abs(row['sigma_init']-widths[shape]) < 1e-6
                        auto_path = folder('auto',shape,seed,method)
                        base = read(auto_path/'metrics.json')
                        assert info['config'] == dict(base['config'], sigma_init=widths[shape])
                        assert info['sample_sha256'] == base['sample_sha256']
                        auto_state = torch.load(auto_path/'best.pt',map_location='cpu',weights_only=True)['model_state']
                        shared_state = torch.load(path/'best.pt',map_location='cpu',weights_only=True)['model_state']
                        for fixed in ('anchors','normals'):
                            assert torch.equal(auto_state[fixed],shared_state[fixed])
                    assert abs(row['intersection']/row['union']-row['volume_iou']) < 1e-12
                    records[method] = info
                    runs.append(row)
                    per_method[method].append(row)
                r, f = (records[m] for m in METHODS)
                assert r['sample_sha256'] == f['sample_sha256'] and r['parameters'] == f['parameters']
                assert {k:v for k,v in r['config'].items() if k!='anchor_sampling'} == {
                       k:v for k,v in f['config'].items() if k!='anchor_sampling'}
                deltas = {k:per_method['fps'][-1][k]-per_method['random'][-1][k] for k in METRICS}
                contrasts.append(dict(mode=mode, shape=shape, seed=seed,
                                      **{f'{k}_fps_minus_random':v for k,v in deltas.items()}))
            for method, rows in per_method.items():
                g = dict(mode=mode, shape=shape, method=method, seeds=len(rows))
                for k in METRICS:
                    vals = [r[k] for r in rows]
                    g[k] = mean(vals)
                    g[k+'_sd'] = stdev(vals)
                groups.append(g)
    csvfile('individual_runs.csv', runs)
    csvfile('paired_differences.csv', contrasts)
    csvfile('shape_means.csv', groups)
    pairs.write_json(DATA/'summary.json', dict(shape_means=groups, paired_differences=contrasts))
    return modes, runs, groups


def paired_figure(modes, runs):
    fig, axes = plt.subplots(3, len(modes)*2, figsize=(5.0*len(modes)+1, 7.1), squeeze=False)
    for i, shape in enumerate(SHAPES):
        shape_rows = [r for r in runs if r['shape']==shape]
        for m,mode in enumerate(modes):
            for j,(key,title,scale) in enumerate([('mae','Test MAE × 1,000',1e3), ('volume_iou','Volume IoU',1)]):
                ax=axes[i,2*m+j]
                for seed in pairs.SEEDS:
                    values = [next(r[key] for r in shape_rows if r['mode']==mode and r['seed']==seed
                                   and r['method']==method)*scale for method in METHODS]
                    ax.plot([0,1],values,color='#aeb6be',linewidth=1.1,zorder=1)
                    ax.scatter([0,1],values,c=[COLORS[meth] for meth in METHODS],s=22,zorder=2)
                vals=[r[key]*scale for r in shape_rows]
                low, high=min(vals),max(vals)
                pad=max((high-low)*.16,1e-4)
                ax.set_ylim(max(0,low-pad),min(1,high+pad) if key=='volume_iou' else high+pad)
                ax.tick_params(labelsize=8, length=0, pad=4)
                ax.set_xticks([0,1],['Random','FPS'])
                ax.set_xlim(-.3,1.3)
                ax.grid(axis='y',alpha=.23)
                ax.spines[['top','right','left']].set_visible(False)
                if i==0:
                    ax.set_title(('Default width' if mode=='auto' else 'Shared initial width')+'\n'+title,
                                 fontsize=10,loc='left',pad=10)
                if m==0 and j==0:
                    ax.set_ylabel(NAMES[shape]+'\n'+shape,fontsize=10)
    fig.suptitle('Paired results across three shapes',fontsize=15,x=.08,ha='left',fontweight='bold')
    fig.text(.08,.02,'Each line connects the same seed. Within each shape, both width settings use the same vertical scale.',fontsize=9)
    fig.tight_layout(rect=(0,.055,1,.95),w_pad=1.4,h_pad=1.35)
    fig.savefig(FIG/'paired_results.png',dpi=175,bbox_inches='tight')
    plt.close(fig)


def sections():
    checks = []
    fig, axes = plt.subplots(3,3,figsize=(8.3,8.1))
    for i, shape in enumerate(SHAPES):
        for j, label in enumerate(('Mesh truth','Random','FPS')):
            method = 'fps' if j==2 else 'random'
            with np.load(folder('auto',shape,42,method)/'slice.npz') as s:
                ax=axes[i,j]
                truth=s['truth'].T
                pred=s['pred'].T
                x,y,z=s['x'],s['y'],float(s['z'])
                if j>0:
                    # Exterior connected to the edge is excluded. Use 4-neighbor connectivity in 2D.
                    holes = ndimage.binary_fill_holes(truth) & ~truth
                    filled = (pred < 0) & holes
                    checks.append(dict(shape=shape,method=method,seed=42,mode='auto',z=z,
                                       true_hole_pixels=int(holes.sum()),predicted_inside_hole_pixels=int(filled.sum()),
                                       fraction_filled=float(filled.sum()/holes.sum()) if holes.any() else None))
                if j==0:
                    ax.contourf(x,y,truth.astype(float),levels=[.5,1.5],colors=['#c6ccd2'])
                elif pred.min()<0:
                    fill=np.where(pred<0,1.,0.)
                    ax.contourf(x,y,fill,levels=[.5,1.5],colors=[COLORS[method]],alpha=.72)
                if truth.any() and not truth.all():
                    ax.contour(x,y,truth.astype(float),levels=[.5],colors=['#28313b'],linewidths=.55)
                ax.set_aspect('equal')
                ax.set_xticks([])
                ax.set_yticks([])
                ax.spines[:].set_visible(False)
                if i==0:
                    ax.set_title(label,fontsize=11)
                if j==0:
                    ax.set_ylabel(NAMES[shape]+'\n'+shape+f'\nz = {z:.4f}',fontsize=9)
    fig.suptitle('Cross-sections of the reconstructed solid',fontsize=15,x=.09,ha='left',fontweight='bold')
    fig.text(.09,.023,'Default initial width, seed 42. Solid fill shows the interior. Dark outlines trace the mesh reference.',fontsize=9)
    fig.tight_layout(rect=(0,.055,1,.95),w_pad=.5,h_pad=.7)
    fig.savefig(FIG/'cross_sections.png',dpi=180,bbox_inches='tight')
    plt.close(fig)
    pairs.write_json(DATA/'slice_check.json', checks)


def numeric_tables(modes, runs, groups):
    """Markdown tables reusable in the team report, with all reported means traceable to three seeds."""
    lookup = {(g['mode'],g['shape'],g['method']):g for g in groups}
    labels = {'101636':'球谐体 101636', '509312':'线框多面体 509312', '48495':'多孔雪花薄片 48495'}
    title = {'auto':'团队默认带宽', 'shared':'共享带宽初值'}
    lines = ['# 第二阶段数值汇总', '', '每个方法列出三个种子的均值。MAE 和 Chamfer 越低越好，IoU 越高越好。', '']
    for mode in modes:
        lines.extend([f'## {title[mode]}', '', '| 形状 | 方法 | 测试 MAE ± 样本标准差 | 近表面 MAE | 均匀点 MAE | 体积 IoU | Chamfer |',
                      '|---|---|---:|---:|---:|---:|---:|'])
        for shape in SHAPES:
            for method in METHODS:
                g=lookup[mode,shape,method]
                lines.append(f"| {labels[shape]} | {method.upper() if method=='fps' else 'Random'} | "
                             f"{g['mae']:.6f} ± {g['mae_sd']:.6f} | {g['mae_near']:.6f} | "
                             f"{g['mae_uniform']:.6f} | {g['volume_iou']:.5f} | {g['chamfer']:.5f} |")
        lines.append('')
    lines.extend(['## 配对结果', '', '差值为 FPS 减 Random。相对差以同形状、同带宽规则的 Random 均值作分母。', '',
                  '| 带宽规则 | 形状 | 测试 MAE 差 | 相对差 | FPS 测试 MAE 更低的种子数 | 体积 IoU 差 |',
                  '|---|---|---:|---:|---:|---:|'])
    for mode in modes:
        for shape in SHAPES:
            f,r=(lookup[mode,shape,k] for k in ('fps','random'))
            delta=f['mae']-r['mae']
            chosen=[v for v in runs if v['mode']==mode and v['shape']==shape]
            wins=sum(next(a['mae'] for a in chosen if a['seed']==s and a['method']=='fps') <
                     next(a['mae'] for a in chosen if a['seed']==s and a['method']=='random') for s in pairs.SEEDS)
            lines.append(f"| {title[mode]} | {labels[shape]} | {delta:+.6f} | {delta/r['mae']:+.1%} | {wins}/3 | "
                         f"{f['volume_iou']-r['volume_iou']:+.5f} |")
    lines.extend(['', '## 带宽轨迹', '', '最优检查点按验证 MAE 选择。带宽取三个种子的均值。', '',
                  '| 规则 | 形状 | 初值 Random / FPS | 验证最佳时 Random / FPS |', '|---|---|---:|---:|'])
    for mode in modes:
        for shape in SHAPES:
            f,r=(lookup[mode,shape,k] for k in ('fps','random'))
            lines.append(f"| {title[mode]} | {labels[shape]} | {r['sigma_init']:.5f} / {f['sigma_init']:.5f} | "
                         f"{r['best_sigma']:.5f} / {f['best_sigma']:.5f} |")
    (DATA/'数值汇总.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    modes,runs,groups=summaries()
    numeric_tables(modes,runs,groups)
    paired_figure(modes,runs)
    sections()
    print(f'{len(runs)} verified models; {len(groups)} shape/method means.')
