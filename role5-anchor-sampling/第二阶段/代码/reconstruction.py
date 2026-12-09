"""Stream 3D grid evaluation for phase 2; ground-truth masks are cached per shape."""
import argparse
import hashlib
import math
import os

import numpy as np
import torch
from scipy import ndimage

from phase2 import MODES, RECORDS, SHAPES, folder, pairs, read, trigger
from src.data_utils import sample_surface
from src.evaluation import banded_truth, chamfer_distance, load_triangles, marching_cubes
from src.train import predict

CACHE = RECORDS / '网格参考'
STEP = {'101636': .01, '509312': .01, '48495': .005}
PADDING = .05
BLOCK = 131072


def grid(triangles, step):
    vertices = triangles.reshape(-1, 3)
    lo, hi = vertices.min(0) - PADDING, vertices.max(0) + PADDING
    return [np.arange(lo[i], hi[i] + step / 2, step) for i in range(3)]


def blocks(axes):
    ny, nz = len(axes[1]), len(axes[2])
    size = math.prod(map(len, axes))
    for start in range(0, size, BLOCK):
        stop = min(size, start+BLOCK)
        index = np.arange(start, stop)
        points = np.column_stack((axes[0][index // (ny*nz)], axes[1][index // nz % ny],
                                  axes[2][index % nz])).astype(np.float32)
        yield slice(start, stop), points


def reference(shape, triangles, axes, version, step):
    import open3d as o3d
    from src.preprocessing import to_legacy_mesh
    CACHE.mkdir(exist_ok=True)
    suffix = '' if step == STEP[shape] else '_step001'
    path = CACHE / f'{shape}{suffix}.npz'
    mesh_hash = hashlib.sha256(triangles.tobytes()).hexdigest()
    dims = tuple(map(len, axes))
    if path.exists():
        with np.load(path, allow_pickle=False) as d:
            if (str(d['version']) != version or str(d['mesh_hash']) != mesh_hash
                    or float(d['step']) != step or float(d['padding']) != PADDING):
                raise ValueError(f'Grid provenance differs: {shape}')
            return np.unpackbits(d['bits'], count=math.prod(dims)).view(bool).reshape(dims)
    scene = o3d.t.geometry.RaycastingScene(nthreads=3)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(to_legacy_mesh(triangles)))
    inside = np.empty(math.prod(dims), dtype=bool)
    for section, points in blocks(axes):
        query = o3d.core.Tensor(points)
        mask = scene.compute_occupancy(query, nthreads=3, nsamples=5).numpy() > .5
        near_zero = (scene.compute_distance(query, nthreads=3).numpy() < 2e-6) & mask
        if near_zero.any():
            mask[near_zero] = banded_truth(triangles, points[near_zero], 2*step).ravel() < 0
        inside[section] = mask
    # Verify streamed signs against the original signed-distance evaluator on a distributed subset.
    sample = np.random.default_rng(137).choice(inside.size, size=256, replace=False)
    xyz = np.column_stack([ax[idx] for ax, idx in zip(axes, np.unravel_index(sample, dims))])
    if not np.array_equal(inside[sample], banded_truth(triangles, xyz, 2*step).ravel() < 0):
        raise ValueError(f'Reference sign mismatch: {shape}')
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, bits=np.packbits(inside), mesh_hash=mesh_hash, version=version,
                        dims=dims, step=step, padding=PADDING)
    os.replace(tmp, path)
    return inside.reshape(dims)


def overlap(inside, truth):
    intersection = int(np.count_nonzero(inside & truth))
    union = int(np.count_nonzero(inside | truth))
    return intersection, union, intersection/union if union else 1.


def evaluate_folder(path, shape, data, version, axes, truth, surface, floor, true_components, coarse):
    import time
    record = path / 'reconstruction.json'
    ckpt_hash = hashlib.sha256((path / 'best.pt').read_bytes()).hexdigest()
    if record.exists():
        prev = read(record)
        if prev['sha256_best_pt'] != ckpt_hash or prev['step'] != STEP[shape] or prev['dataset_version'] != version:
            raise ValueError(f'Cached result provenance differs: {path}')
        return
    info = read(path / 'metrics.json')
    ckpt = torch.load(path / 'best.pt', map_location='cpu', weights_only=True)
    history = read(path / 'history.json')
    best_index = int(np.argmin(history['val_mae']))
    if (ckpt['epoch'] != history['epoch'][best_index] or ckpt['epoch'] != info['best_epoch']
            or ckpt['config'] != info['config'] or ckpt['dataset_version'] != version
            or len(history['epoch']) != 100):
        raise ValueError(f'Checkpoint disagrees with training log: {path}')
    model = pairs.build_model(ckpt['config'], data)
    model.load_state_dict(ckpt['model_state'])
    model.to('mps').eval()
    test = pairs.evaluate(model, data['x_test'], data['sdf_test'], 'mps', data['region_test'])
    if any(abs(v - info['test'][key]) > 1e-7 for key, v in test.items()):
        raise ValueError(f'Test metrics failed replay: {path}')
    started = time.monotonic()
    values = np.empty(truth.size, dtype=np.float32)
    for section, points in blocks(axes):
        values[section] = predict(model, points, 'mps', batch_size=2048).ravel()
    if not np.isfinite(values).all():
        raise ValueError(f'Nonfinite grid SDF: {path}')
    values = values.reshape(truth.shape)
    inside = values < 0
    both, either, iou = overlap(inside, truth)
    common = iou
    if coarse is not None:
        coarse_axes, coarse_truth = coarse
        coarse_pred = np.empty(coarse_truth.size, dtype=bool)
        for section, points in blocks(coarse_axes):
            prediction = predict(model, points, 'mps', batch_size=2048).ravel()
            if not np.isfinite(prediction).all():
                raise ValueError(f'Nonfinite coarse SDF: {path}')
            coarse_pred[section] = prediction < 0
        _, _, common = overlap(coarse_pred.reshape(coarse_truth.shape), coarse_truth)
    mesh = marching_cubes(values, axes)
    chamfer = None if mesh is None else chamfer_distance(sample_surface(mesh, 30000, 2)[0], surface)
    if path.parent.name == 'auto' and info['config']['seed'] == 42:
        z = int(np.argmin(np.abs(axes[2])))
        np.savez_compressed(path/'slice.npz', x=axes[0], y=axes[1], z=axes[2][z],
                            pred=values[:, :, z], truth=truth[:, :, z])
    pairs.write_json(record, dict(dataset_version=version, sha256_best_pt=ckpt_hash,
                                  grid_shape=list(truth.shape), step=STEP[shape], padding=PADDING,
                                  intersection=both, union=either, volume_iou=iou, volume_iou_step_001=common,
                                  components=int(ndimage.label(inside)[1]), true_components=true_components,
                                  chamfer=chamfer, chamfer_floor=floor, surface_samples=30000,
                                  best_sigma=float(model.sigma().detach().cpu().item()),
                                  test_replay_max_abs_delta=max(abs(v-info['test'][k]) for k,v in test.items()),
                                  seconds=time.monotonic()-started))
    print(path.parent.name, path.name, f'IoU {iou:.5f}', f'{time.monotonic()-started:.1f}s', flush=True)
    del model, values
    torch.mps.empty_cache()


def run(reference_only, modes, shapes):
    torch.set_num_threads(3)
    for shape in shapes:
        dpath = pairs.dataset_path_for_shape(pairs.PROJECT, shape)
        data, _, version = pairs.load_dataset(pairs.PROJECT, dpath)
        triangles = load_triangles(pairs.PROJECT, version)
        axes = grid(triangles, STEP[shape])
        truth = reference(shape, triangles, axes, version, STEP[shape])
        coarse = None
        if STEP[shape] != .01:
            coarse_axes = grid(triangles, .01)
            coarse = (coarse_axes, reference(shape, triangles, coarse_axes, version, .01))
        print('Reference', shape, truth.shape, int(truth.sum()), flush=True)
        if reference_only:
            continue
        surface = sample_surface(triangles, 30000, 0)[0]
        floor = chamfer_distance(sample_surface(triangles, 30000, 1)[0], surface)
        tc = int(ndimage.label(truth)[1])
        for mode in modes:
            for seed in pairs.SEEDS:
                for method in ('random', 'fps'):
                    path = folder(mode, shape, seed, method)
                    if (path/'metrics.json').exists():
                        evaluate_folder(path, shape, data, version, axes, truth, surface, floor, tc, coarse)


def follow_training():
    import fcntl
    import time
    stopped_at = None
    while True:
        with (RECORDS / '.training.lock').open('a') as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                training = False
            except BlockingIOError:
                training = True
        for shape in SHAPES:
            pending = [p.parent for p in RECORDS.glob(f'*/{shape}_*/metrics.json')
                       if not (p.parent/'reconstruction.json').exists()]
            if pending:
                run(False, MODES, (shape,))
        if training:
            stopped_at = None
        else:
            # On a synchronized volume the final record can arrive after the lock is released.
            if stopped_at is None:
                stopped_at = time.monotonic()
            defaults = [folder('auto',s,n,m)/'metrics.json' for s in SHAPES for n in pairs.SEEDS
                        for m in ('random','fps')]
            missing = [p for p in defaults if not p.exists()]
            if not missing:
                expected_modes = MODES if trigger() else ('auto',)
                missing = [folder(mode,s,n,m)/'reconstruction.json' for mode in expected_modes
                           for s in SHAPES for n in pairs.SEEDS for m in ('random','fps')
                           if not (folder(mode,s,n,m)/'reconstruction.json').exists()]
            if not missing:
                break
            if time.monotonic()-stopped_at > 90:
                raise RuntimeError(f'Missing result after training stopped: {missing[0]}')
        time.sleep(15)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference-only', action='store_true')
    parser.add_argument('--mode', choices=MODES, nargs='+', default=MODES)
    parser.add_argument('--shape', choices=SHAPES, nargs='+', default=SHAPES)
    parser.add_argument('--follow', action='store_true')
    args = parser.parse_args()
    if args.follow:
        follow_training()
    else:
        run(args.reference_only, args.mode, args.shape)
