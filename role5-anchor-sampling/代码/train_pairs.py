"""Reproduce the paired Random/FPS experiment. One subdirectory per fitted model."""
import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

BASE = Path(__file__).resolve().parents[1]
PROJECT = BASE.parent
sys.path.insert(0, str(PROJECT))
from src.models import build_model, count_parameters
from src.run_sweep import MOE_BASE
from src.train import dataset_path_for_shape, evaluate, load_dataset, set_seed, train_model

KS = (64, 128, 256)
SEEDS = (42, 43, 44)
COMMIT = 'c8d6e9ed0253ce537087714d6c7163b1978822dc'
RUNS = BASE / '运行记录' / '训练'
DEVICE = 'mps'


def write_json(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def run(shape):
    torch.set_num_threads(4)
    path = dataset_path_for_shape(PROJECT, shape)
    data, metadata, version = load_dataset(PROJECT, path)
    for field, digest in metadata['array_sha256'].items():
        if hashlib.sha256(data[field].tobytes()).hexdigest() != digest:
            raise ValueError(f'Dataset checksum mismatch: {field}')
    for k in KS:
        for seed in SEEDS:
            order = ('random', 'fps') if seed % 2 == 0 else ('fps', 'random')
            for method in order:
                config = dict(MOE_BASE, seed=seed, experts=k, anchor_sampling=method,
                              distance_modulation=True, epochs=100, device=DEVICE)
                folder = RUNS / f'{shape}_K{k}_s{seed}_{method}'
                folder.mkdir(parents=True, exist_ok=True)
                record = folder / 'metrics.json'
                if record.exists():
                    prev = json.loads(record.read_text())
                    if prev['config'] != config or prev['dataset_version'] != version or prev['source_commit'] != COMMIT:
                        raise RuntimeError(f'Existing run has a different configuration: {folder}')
                    if not (folder / 'best.pt').exists() or not (folder / 'history.json').exists():
                        raise RuntimeError(f'Incomplete saved artifacts: {folder}')
                    continue
                started = datetime.now(timezone.utc).isoformat()
                print('Start', folder.name, started, flush=True)
                set_seed(seed)
                model = build_model(config, data).to(DEVICE)
                info = dict(shape_id=shape, dataset_version=version, source_commit=COMMIT, started_utc=started,
                            python=platform.python_version(), torch_version=str(torch.__version__),
                            machine='Apple M4', os=platform.platform(), config=config,
                            sigma_init=float(model.sigma().detach().mean().cpu()),
                            n_train=len(data['x_train']), n_val=len(data['x_val']), n_test=len(data['x_test']),
                            parameters=count_parameters(model), sample_sha256=metadata['array_sha256'])
                write_json(folder / 'run.json', info)
                history, _, seconds = train_model(model, data, config, DEVICE, folder / 'best.pt',
                                                   {'dataset_version':version,'source_commit':COMMIT},
                                                   verbose=False)
                test = evaluate(model, data['x_test'], data['sdf_test'], DEVICE, data['region_test'])
                torch.mps.synchronize()
                if not np.isfinite(list(test.values())).all() or len(history['epoch']) != 100:
                    raise RuntimeError(f'Invalid completed run: {folder}')
                write_json(folder / 'history.json', history)
                write_json(record, dict(info, train_seconds=seconds, best_epoch=history['best_epoch'],
                                        val_mae=history['best_val_mae'], test=test,
                                        finished_utc=datetime.now(timezone.utc).isoformat()))
                print(f"Done {folder.name}: test MAE={test['mae']:.7f}, best epoch={history['best_epoch']}, {seconds:.1f}s", flush=True)
                del model
                torch.mps.empty_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--shape', default='100028')
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise SystemExit('This paired protocol uses Apple MPS for both methods.')
    import fcntl
    RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS.parent / '.training.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.shape)
