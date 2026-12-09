"""Independent, area-weighted surface-probe evaluation on every available shape."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from train_pairs import BASE, PROJECT, KS, SEEDS
from src.data_utils import sample_surface
from src.models import select_anchors
from src.train import discover_datasets

N_PROBES = 16384
PROBE_SEED = 20261201


def measure():
    rows = []
    for rec in discover_datasets(PROJECT):
        shape, folder = rec['shape_id'], Path(rec['samples_path']).parent
        with np.load(folder / 'samples.npz', allow_pickle=False) as archive:
            data = {f: archive[f] for f in ('surface_points', 'surface_normals')}
        with np.load(folder / 'normalized_mesh.npz', allow_pickle=False) as archive:
            probe, _ = sample_surface(archive['triangles'].astype(np.float64), N_PROBES, PROBE_SEED)
        for k in KS:
            for seed in SEEDS:
                for method in ('random', 'fps'):
                    times = []
                    for repeat in range(4):
                        start = time.perf_counter_ns()
                        p, n = select_anchors(data, k, method, seed)
                        elapsed = (time.perf_counter_ns() - start) / 1e6
                        if repeat:
                            times.append(elapsed)
                    dist, nearest = cKDTree(p).query(probe)
                    signed_plane = np.sum((probe - p[nearest]) * n[nearest], axis=1)
                    rows.append(dict(shape_id=shape, dataset_version=folder.name, experts=k, seed=seed,
                                     method=method, n_candidates=len(data['surface_points']), n_probe=N_PROBES,
                                     probe_seed=PROBE_SEED, mean_distance=dist.mean(),
                                     p95_distance=np.quantile(dist, .95), max_probe_distance=dist.max(),
                                     plane_mae=np.abs(signed_plane).mean(), sampling_ms=np.median(times)))
    out = BASE / '结果' / '数据' / 'coverage.csv'
    temp = out.with_suffix('.tmp')
    pd.DataFrame(rows).to_csv(temp, index=False)
    temp.replace(out)
    print('Coverage complete:', len(rows), 'rows;', len(set(r['shape_id'] for r in rows)), 'shapes.')


if __name__ == '__main__':
    measure()
