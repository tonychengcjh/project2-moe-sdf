"""Run paired cross-shape experiments with the team's unmodified training loop."""
import fcntl
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / '代码'))
import train_pairs as pairs

SHAPES = ('101636', '509312', '48495')
MODES = ('auto', 'shared')
BASE_CONFIG = pairs.MOE_BASE.copy()
RECORDS = ROOT / '运行记录'


def folder(mode, shape, seed, method):
    return RECORDS / mode / f'{shape}_K128_s{seed}_{method}'


def read(path):
    return json.loads(path.read_text())


def initial_width(shape):
    # Only coordinates of the candidate surface points enter this calculation.
    path = pairs.dataset_path_for_shape(pairs.PROJECT, shape)
    data, _, _ = pairs.load_dataset(pairs.PROJECT, path)
    values = []
    for seed in pairs.SEEDS:
        for method in ('random', 'fps'):
            config = dict(BASE_CONFIG, experts=128, seed=seed, anchor_sampling=method,
                          distance_modulation=True)
            model = pairs.build_model(config, data)
            values.append(float(model.sigma().detach().item()))
    return math.exp(sum(map(math.log, values)) / len(values))


def trigger():
    for shape in SHAPES:
        deltas, refs = [], []
        for seed in pairs.SEEDS:
            r, f = (read(folder('auto', shape, seed, m) / 'metrics.json')['test']['mae']
                    for m in ('random', 'fps'))
            deltas.append(f-r)
            refs.append(r)
        if (min(deltas) > 0 or max(deltas) < 0) and abs(sum(deltas)) / sum(refs) >= .1:
            return True
    return False


def train():
    if not torch.backends.mps.is_available():
        raise RuntimeError('Paired training requires MPS.')
    torch.set_num_threads(4)
    pairs.KS = (128,)
    widths = {shape: initial_width(shape) for shape in SHAPES}
    pairs.write_json(RECORDS / 'shared_widths.json', widths)
    for mode in MODES:
        if mode == 'shared' and not trigger():
            print('Shared-width criterion not met', flush=True)
            break
        pairs.RUNS = RECORDS / mode
        for shape in SHAPES:
            pairs.MOE_BASE = BASE_CONFIG if mode == 'auto' else dict(BASE_CONFIG, sigma_init=widths[shape])
            print(mode, shape, flush=True)
            pairs.run(shape)


if __name__ == '__main__':
    RECORDS.mkdir(parents=True, exist_ok=True)
    with (RECORDS / '.training.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        train()
