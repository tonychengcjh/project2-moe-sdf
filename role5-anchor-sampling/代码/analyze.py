"""Read finished checkpoints, verify test metrics, evaluate reconstructions, then plot."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from train_pairs import BASE, PROJECT, KS, SEEDS, RUNS, DEVICE, write_json
from src.evaluation import (evaluate_window, ground_truth_sdf, load_triangles,
                            reconstruction_reference, window_points)
from src.models import build_model
from src.train import dataset_path_for_shape, load_dataset, predict

DATA = BASE / '结果' / '数据'
FIG = BASE / '结果' / '图表'
SHAPE = '100028'
COLORS = {'random': '#a34c17', 'fps': '#24678d'}


def save(fig, name):
    fig.savefig(FIG / name, dpi=175, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def evaluate_checkpoints():
    data, _, version = load_dataset(PROJECT, dataset_path_for_shape(PROJECT, SHAPE))
    triangles = load_triangles(PROJECT, version)
    reference = reconstruction_reference(triangles)
    points, xs, ys = window_points()
    truth = ground_truth_sdf(triangles, points)
    slices = {}
    rows = []
    histories = {}
    hashes = set()
    for k in KS:
        for seed in SEEDS:
            for method in COLORS:
                run = RUNS / f'{SHAPE}_K{k}_s{seed}_{method}'
                rec = json.loads((run / 'metrics.json').read_text())
                hist = json.loads((run / 'history.json').read_text())
                cfg = rec['config']
                assert (cfg['experts'], cfg['seed'], cfg['anchor_sampling']) == (k, seed, method)
                assert len(hist['epoch']) == cfg['epochs'] == 100
                hashes.add(tuple(sorted(rec['sample_sha256'].items())))
                best = torch.load(run / 'best.pt', map_location='cpu', weights_only=True)
                assert best['epoch'] == rec['best_epoch'] == int(np.argmin(hist['val_mae'])) + 1
                model = build_model(cfg, data)
                model.load_state_dict(best['model_state'])
                model.to(DEVICE).eval()
                pred = predict(model, data['x_test'], DEVICE, batch_size=1024)
                mae = float(np.abs(pred - data['sdf_test']).mean())
                if not np.isclose(mae, rec['test']['mae'], atol=2e-7, rtol=3e-5):
                    raise RuntimeError(f'Checkpoint test MAE mismatch: {run.name}: {mae}')
                geo = reference.evaluate(predict(model, reference.points, DEVICE, batch_size=1024))
                if geo['status'] != 'ok':
                    raise RuntimeError(f'Missing reconstructed zero surface: {run.name}')
                detail, pred_slice, actual, _, _ = evaluate_window(model, DEVICE, triangles, truth=truth)
                if k == 128 and seed == 42:
                    slices[method] = pred_slice
                write_json(run / 'reconstruction.json', dict(geo, u_window=detail, test_mae_recheck=mae))
                rows.append(dict(shape_id=SHAPE, experts=k, seed=seed, method=method,
                                 best_epoch=rec['best_epoch'], val_mae=rec['val_mae'],
                                 test_mae=mae, test_mse=rec['test']['mse'], test_mae_near=rec['test']['mae_near'],
                                 test_mae_uniform=rec['test']['mae_uniform'], volume_iou=geo['volume_iou'],
                                 chamfer=geo['chamfer'], components=geo['components'],
                                 u_iou=detail['iou'], sigma_init=rec['sigma_init'],
                                 sigma_final=float(model.sigma().detach().cpu().mean()),
                                 train_seconds=rec['train_seconds'], parameters=rec['parameters']))
                histories[k,seed,method] = hist['val_mae']
                print('Verified', run.name, flush=True)
                del model
    assert len(hashes) == 1
    frame = pd.DataFrame(rows)
    frame.to_csv(DATA / 'training_runs.csv', index=False)
    plot_slice(xs, ys, actual, slices)
    return frame, histories


def plot_slice(xs, ys, truth, slices):
    fig, axes = plt.subplots(3, 1, figsize=(6.7, 6.5), sharex=True, sharey=True, layout='constrained')
    for ax, (name, field) in zip(axes, [('Mesh reference', truth), ('Random', slices['random']), ('FPS', slices['fps'])]):
        ax.contourf(xs, ys, field, levels=[-np.inf, 0, np.inf], colors=['#8bafb8', '#fbfaf8'])
        ax.contour(xs, ys, truth, levels=[0], colors='#313131', linewidths=.8, linestyles='dashed')
        if name != 'Mesh reference':
            ax.contour(xs, ys, field, levels=[0], colors=COLORS[name.lower()], linewidths=1.25)
        ax.set_aspect('equal'); ax.set_ylabel('y'); ax.set_title(name, fontsize=10, loc='left')
    axes[-1].set_xlabel('x')
    fig.suptitle('U-shaped details at z = 0.001  |  K = 128, seed 42\nDashed line: mesh boundary', fontsize=12)
    save(fig, '03_local_reconstruction.png')


def plot_metrics(frame, coverage, histories):
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.7), layout='constrained')
    for ax, (metric, title) in zip(axes, [('test_mae', 'Test SDF MAE'),('chamfer', 'Surface Chamfer distance'),
                                         ('volume_iou', 'Volume IoU')]):
        for method, color in COLORS.items():
            group = frame[frame.method == method]
            for _, block in group.groupby('seed'):
                ax.plot(block.experts, block[metric], color=color, alpha=.28, linewidth=.8)
            avg = group.groupby('experts')[metric].mean()
            ax.plot(avg.index, avg, 'o-', color=color, linewidth=2, label=method.upper() if method=='fps' else 'Random')
        ax.set_title(title); ax.set_xlabel('Experts (K)'); ax.set_xticks(KS); ax.grid(axis='y',alpha=.2)
    axes[0].legend(frameon=False)
    fig.suptitle('Shape 100028  |  Bold: mean across three seeds; thin: individual seeds', fontsize=12)
    save(fig,'01_training_effect.png')
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.7), layout='constrained')
    for ax,(metric,title) in zip(axes,[('p95_distance','95th percentile distance'),('max_probe_distance','Largest observed distance')]):
        for method,color in COLORS.items():
            by_shape = coverage[coverage.method == method].groupby(['shape_id','experts'])[metric].mean().unstack()
            for _, series in by_shape.iterrows():
                ax.plot(series.index,series,color=color,alpha=.14,linewidth=.8)
            ax.plot(by_shape.columns,by_shape.mean(),'o-',color=color,linewidth=2,
                    label=method.upper() if method=='fps' else 'Random')
        ax.set_xticks(KS);ax.set_xlabel('Experts (K)');ax.set_title(title);ax.grid(axis='y',alpha=.2)
    axes[0].legend(frameon=False);fig.suptitle('Independent surface coverage  |  11 shapes, equal shape weighting')
    save(fig,'02_surface_coverage.png')
    fig,axes=plt.subplots(1,3,figsize=(12,3.4),sharey=True,layout='constrained')
    for ax,k in zip(axes,KS):
        for method,color in COLORS.items():
            values=np.array([histories[k,s,method] for s in SEEDS]); x=np.arange(1,101)
            ax.fill_between(x,values.min(0),values.max(0),color=color,alpha=.15)
            ax.plot(x,values.mean(0),color=color,label=method.upper() if method=='fps' else 'Random')
        ax.set_title(f'K = {k}');ax.set_xlabel('Epoch');ax.set_yscale('log');ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Validation MAE');axes[0].legend(frameon=False)
    fig.suptitle('Validation history  |  Mean and range across three seeds')
    save(fig,'04_validation_history.png')


def summarize(frame, coverage):
    a=frame[frame.method=='random'].set_index(['experts','seed'])
    b=frame[frame.method=='fps'].set_index(['experts','seed'])
    paired=pd.DataFrame(index=a.index)
    for m in ['test_mae','test_mae_near','test_mae_uniform','chamfer','volume_iou','u_iou']:
        paired[m+'_random']=a[m];paired[m+'_fps']=b[m];paired[m+'_fps_minus_random']=b[m]-a[m]
    paired.reset_index().to_csv(DATA/'paired_training.csv',index=False)
    fields=['test_mae','test_mse','test_mae_near','test_mae_uniform','chamfer','volume_iou','u_iou','best_epoch']
    summary = frame.groupby(['experts','method'])[fields].agg(['mean','std'])
    summary.columns = ['_'.join(col) for col in summary.columns]
    summary.to_csv(DATA/'training_summary.csv')
    geo=coverage.groupby(['shape_id','experts','method']).mean(numeric_only=True).reset_index()
    gfields=['mean_distance','p95_distance','max_probe_distance','plane_mae','sampling_ms']
    gt=geo.groupby(['experts','method'])[gfields].mean()
    gt.to_csv(DATA/'coverage_summary.csv')
    out={}
    for k in KS:
        pair=paired.loc[k]
        scoped=geo[geo.experts==k].pivot(index='shape_id',columns='method',values='max_probe_distance')
        r=a.loc[k].mean(numeric_only=True); f=b.loc[k].mean(numeric_only=True)
        out[str(k)]=dict(random={m:float(r[m]) for m in fields},fps={m:float(f[m]) for m in fields},
                         fps_mae_wins=int((pair.test_mae_fps_minus_random<0).sum()),
                         fps_mae_change_pct=float(100*(f.test_mae/r.test_mae-1)),
                         max_probe_reduction_pct=float(100*(1-gt.loc[(k,'fps'),'max_probe_distance']/gt.loc[(k,'random'),'max_probe_distance'])),
                         max_probe_shape_wins=int((scoped.fps<scoped.random).sum()),
                         geometry={method: gt.loc[(k,method)].to_dict() for method in COLORS})
    write_json(DATA/'summary.json',out)


if __name__=='__main__':
    torch.set_num_threads(4)
    coverage=pd.read_csv(DATA/'coverage.csv', dtype={'shape_id':str})
    assert len(coverage)==198 and not coverage.duplicated(['shape_id','experts','seed','method']).any()
    frame,histories=evaluate_checkpoints()
    plot_metrics(frame,coverage,histories)
    summarize(frame,coverage)
