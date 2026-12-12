"""Compare archived K=128 fits and new K=256 fits on identical test points and mesh grids."""
import argparse
import hashlib
import json
import sys
import time
from statistics import mean

import numpy as np
import torch
from scipy import ndimage

from train import PHASE2, RECORDS, ROOT, SHAPE, baseline, pairs
sys.path.insert(0, str(PHASE2 / '代码'))
import reconstruction as rec
from src.train import predict


def read(path):
    return json.loads(path.read_text())


def hash_weights(path):
    return hashlib.sha256((path/'best.pt').read_bytes()).hexdigest()


def slice_result(path, info, data, plane, holes, show):
    ckpt = torch.load(path/'best.pt', map_location='cpu', weights_only=True)
    if ckpt['config'] != info['config'] or ckpt['epoch'] != info['best_epoch']:
        raise ValueError(f'Checkpoint does not match training record: {path}')
    model = pairs.build_model(ckpt['config'], data)
    model.load_state_dict(ckpt['model_state'])
    model.to('mps').eval()
    hole_values = predict(model, plane[holes], 'mps', batch_size=2048)
    if not np.isfinite(hole_values).all():
        raise FloatingPointError(path)
    filled = int((hole_values < 0).sum())
    prediction = None
    if show:
        values = predict(model, plane.reshape(-1,3), 'mps', batch_size=2048)
        if not np.isfinite(values).all():
            raise FloatingPointError(path)
        prediction = values.reshape(holes.shape) < 0
    del model
    torch.mps.empty_cache()
    return filled, prediction


def plot_slices(truth, holes, panels):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    colors = ['#ffffff', '#314b57', '#dc6f42', '#a6c9c2', '#c9cfd2']
    cmap = ListedColormap(colors)
    fig = plt.figure(figsize=(9.8,5.6), layout='constrained')
    gs = fig.add_gridspec(2,3)
    ax = fig.add_subplot(gs[:,0])
    ax.imshow(truth.T, origin='lower', interpolation='nearest', cmap=cmap, vmin=0, vmax=4)
    ax.set_title('Mesh reference')
    ax.axis('off')
    for row, method in enumerate(('random','fps')):
        for col, k in enumerate((128,256),start=1):
            pred, rate = panels[(method,k)]
            display = np.zeros(truth.shape, dtype=np.uint8)
            display[pred & truth] = 1
            display[pred & holes] = 2
            display[~pred & truth] = 3
            display[pred & ~truth & ~holes] = 4
            ax = fig.add_subplot(gs[row,col])
            ax.imshow(display.T, origin='lower', interpolation='nearest', cmap=cmap, vmin=0, vmax=4)
            ax.set_title(f"{'Random' if method=='random' else 'FPS'}, K={k}   ·   {rate:.1%} of hole area filled", fontsize=9)
            ax.axis('off')
    fig.suptitle('Snowflake cross-section  |  seed 42, same initial bandwidth', fontsize=14)
    legend = [Patch(color=colors[i],label=s) for i,s in
              enumerate(['','True solid','Filled inside a true hole','Missed solid','Other extra solid']) if i]
    fig.legend(handles=legend,loc='outside lower center',ncol=4,frameon=False,fontsize=9)
    fig.savefig(ROOT/'结果'/'截面对照.png',dpi=180)
    plt.close(fig)


def run(follow):
    torch.set_num_threads(3)
    old = read(PHASE2/'结果/数据/48495_K128_shared_holes.json')
    previous = {(row['method'],row['seed']):row for row in old['shared_runs']}
    data, _, version = pairs.load_dataset(pairs.PROJECT, pairs.dataset_path_for_shape(pairs.PROJECT,SHAPE))
    triangles = rec.load_triangles(pairs.PROJECT,version)
    step = rec.STEP[SHAPE]
    axes = rec.grid(triangles,step)
    truth = rec.reference(SHAPE, triangles, axes, version, step)
    coarse_axes = rec.grid(triangles,.01)
    coarse = (coarse_axes,rec.reference(SHAPE,triangles,coarse_axes,version,.01))
    surface = rec.sample_surface(triangles,30000,0)[0]
    floor = rec.chamfer_distance(rec.sample_surface(triangles,30000,1)[0],surface)
    true_components = int(ndimage.label(truth)[1])
    zi = int(np.argmin(np.abs(axes[2])))
    z = float(axes[2][zi])
    truth2 = truth[:,:,zi]
    holes = ndimage.binary_fill_holes(truth2) & ~truth2
    count = int(holes.sum())
    if count != old['true_hole_pixels'] or z != old['z'] or version != old['dataset_version']:
        raise ValueError('Slice or dataset differs from the previous phase.')
    xx, yy = np.meshgrid(axes[0],axes[1],indexing='ij')
    plane = np.stack((xx,yy,np.full(xx.shape,z)),axis=-1).astype(np.float32)
    rows, panels = [], {}
    for seed in pairs.SEEDS:
        order = ('random','fps') if seed%2==0 else ('fps','random')
        for method in order:
            new_path = RECORDS/'训练'/f'{SHAPE}_K256_s{seed}_{method}'
            while follow and not (new_path/'metrics.json').exists():
                time.sleep(8)
            base_info = read(baseline(seed,method)/'metrics.json')
            new_info = read(new_path/'metrics.json')
            if (new_info['config'] != dict(base_info['config'],experts=256) or
                new_info['sample_sha256'] != base_info['sample_sha256'] or
                new_info['dataset_version'] != version or
                new_info['source_commit'] != base_info['source_commit'] or
                new_info['config']['sigma_init'] != old['sigma_init']):
                raise ValueError('Paired settings differ beyond K.')
            rec.evaluate_folder(new_path,SHAPE,data,version,axes,truth,surface,floor,true_components,coarse)
            for k,path,info in [(128,baseline(seed,method),base_info),(256,new_path,new_info)]:
                geom = read(path/'reconstruction.json')
                sha = hash_weights(path)
                assert sha==geom['sha256_best_pt'] and geom['step']==step and geom['dataset_version']==version
                filled,pred = slice_result(path,info,data,plane,holes,seed==42)
                if k==128:
                    ref = previous[(method,seed)]
                    assert ref['sha256_checkpoint']==sha and filled==ref['misfilled_pixels'] and ref['volume_iou']==geom['volume_iou']
                if seed==42:
                    panels[method,k] = (pred,filled/count)
                rows.append(dict(method=method,seed=seed,k=k,parameters=info['parameters'],
                                 best_epoch=info['best_epoch'],test_mae=info['test']['mae'],
                                 near_mae=info['test']['mae_near'],volume_iou=geom['volume_iou'],
                                 filled_hole_pixels=filled,hole_fill_rate=filled/count,
                                 best_sigma=geom['best_sigma'],sha256=sha))
            print(f"{method} s{seed}   K256: IoU={rows[-1]['volume_iou']:.5f}  hole fill={filled/count:.2%}", flush=True)
    metrics=('test_mae','near_mae','volume_iou','hole_fill_rate')
    means,paired = [],[]
    for method in ('random','fps'):
        for k in (128,256):
            group = [r for r in rows if r['method']==method and r['k']==k]
            assert len(group)==3 and {r['seed'] for r in group}==set(pairs.SEEDS)
            means.append(dict(method=method,k=k,**{key:mean(r[key] for r in group) for key in metrics}))
        for seed in pairs.SEEDS:
            a,b = sorted((r for r in rows if r['method']==method and r['seed']==seed),key=lambda r:r['k'])
            paired.append(dict(method=method,seed=seed,**{key:b[key]-a[key] for key in metrics}))
    pairs.write_json(ROOT/'结果'/'逐种子对照.json',dict(shape=SHAPE,data_version=version,source_commit=pairs.COMMIT,
                     grid_step=step,grid_shape=list(truth.shape),slice_z=z,true_hole_pixels=count,
                     initial_sigma=old['sigma_init'],runs=rows,means=means,delta_K256_minus_K128=paired))
    plot_slices(truth2,holes,panels)
    print('Verified 6 new checkpoints and all 6 shared-width baselines.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--follow',action='store_true',help='Wait for each training record before evaluating it.')
    run(parser.parse_args().follow)
