"""Run the six K=256 snowflake fits under the phase-two shared-width protocol."""
import fcntl
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHASE2 = ROOT.parent / '第二阶段'
SHAPE = '48495'
RECORDS = ROOT / '运行记录'
sys.path.insert(0, str(ROOT.parent / '代码'))
import train_pairs as pairs


def baseline(seed, method):
    return PHASE2 / '运行记录' / 'shared' / f'{SHAPE}_K128_s{seed}_{method}'


def run():
    width = json.loads((PHASE2 / '运行记录' / 'shared_widths.json').read_text())[SHAPE]
    for seed in pairs.SEEDS:
        for method in ('random', 'fps'):
            info = json.loads((baseline(seed, method) / 'metrics.json').read_text())
            expected = dict(pairs.MOE_BASE, seed=seed, experts=128, anchor_sampling=method,
                            sigma_init=width, distance_modulation=True, epochs=100, device=pairs.DEVICE)
            if info['config'] != expected or info['source_commit'] != pairs.COMMIT:
                raise ValueError(f'Baseline configuration mismatch: {seed}, {method}')
    if not pairs.torch.backends.mps.is_available():
        raise RuntimeError('MPS required for paired reproduction.')
    pairs.KS = (256,)
    pairs.RUNS = RECORDS / '训练'
    pairs.MOE_BASE = dict(pairs.MOE_BASE, sigma_init=width)
    pairs.run(SHAPE)


if __name__ == '__main__':
    with (RECORDS / '.training.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
