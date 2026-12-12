"""Shared per-shape training and evaluation for all SDF models (baseline and MoE).

Protocol
  - seed control, shuffled mini-batches, Adam, L1 loss (optional Eikonal term)
  - validation MAE after every epoch; the best-validation checkpoint is kept
  - the test split is evaluated exactly once, with the best checkpoint, after training
  - each run writes: checkpoints/<run_id>/best.pt         (ignored by Git)
                     results/runs/<run_id>/config.json    (config + provenance)
                     results/runs/<run_id>/history.json   (per-epoch curves)
                     one row in results/metrics.csv        (notebook 07 schema)

Notebook use:
    from src.train import run_experiment
    result = run_experiment(PROJECT_ROOT, config)

Command line (from the project root):
    python -m src.train --model mlp --hidden_dim 64 --hidden_layers 3 --epochs 100
"""
import argparse
import copy
import csv
import json
import os
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from src.models import build_model, count_parameters

METRIC_FIELDS = ['run_id', 'dataset', 'shape_id', 'data_version', 'model', 'config_path',
                 'seed', 'parameters', 'test_mae', 'test_mse', 'train_seconds',
                 'query_ms', 'query_batch_size', 'device', 'git_commit']
EXTRA_FIELDS = ['best_epoch', 'val_mae', 'test_mae_uniform', 'test_mae_near']
REGION_NAMES = {0: 'uniform', 1: 'near_small_sigma', 2: 'near_large_sigma'}


# ---------------------------------------------------------------- setup and provenance
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name='auto'):
    if name == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    if name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but torch.cuda.is_available() is False.')
    if name == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS requested but torch.backends.mps.is_available() is False.')
    return name


def device_description(device):
    if device == 'cuda':
        return torch.cuda.get_device_name(0)
    if device == 'mps':
        return f'{platform.machine()} (Apple MPS)'
    return platform.processor() or platform.machine() or 'cpu'


def git_commit(project_root):
    """Short commit hash; '-dirty' if tracked code differs from it (results/ and docs/ are ignored,
    since earlier runs in the same session append to results/metrics.csv)."""
    try:
        commit = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=project_root,
                                         stderr=subprocess.DEVNULL, text=True).strip()
        dirty = subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no', '--', '.',
                                         ':(exclude)results', ':(exclude)docs'],
                                        cwd=project_root, stderr=subprocess.DEVNULL, text=True).strip()
        return commit + ('-dirty' if dirty else '')
    except Exception:
        return 'unknown'


# ---------------------------------------------------------------- data
def load_dataset(project_root, samples_path=None):
    """Load the processed dataset (default: data/processed/latest_dataset.json pointer)."""
    project_root = Path(project_root)
    if samples_path is None:
        pointer_path = project_root / 'data' / 'processed' / 'latest_dataset.json'
        if not pointer_path.exists():
            raise FileNotFoundError(f'{pointer_path} not found. Run notebook 01 or copy data/processed/ first.')
        samples_path = json.loads(pointer_path.read_text())['samples_path']
    samples_path = project_root / Path(str(samples_path).replace('\\', '/'))
    with np.load(samples_path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    for split in ('train', 'val', 'test'):
        if data[f'x_{split}'].shape[1:] != (3,) or data[f'sdf_{split}'].shape != (len(data[f'x_{split}']), 1):
            raise ValueError(f'Unexpected array shapes for split {split}.')
    metadata_path = samples_path.parent / 'metadata.json'
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    return data, metadata, samples_path.parent.name


def discover_datasets(project_root, processed_roots=None):
    """Return available processed datasets, including the transferred local-data bundle.

    By default this scans ``data/processed`` and, when present, the full and lite handoff
    bundles at ``moe-sdf-local/data/processed`` and ``moe-sdf-lite/data/processed``. Set
    ``MOE_SDF_PROCESSED_ROOT`` or pass one or more ``processed_roots`` to add another
    location. Duplicate data versions are reported once, preferring the first root.
    """
    project_root = Path(project_root).resolve()
    if processed_roots is None:
        processed_roots = [project_root / 'data' / 'processed',
                           project_root / 'moe-sdf-local' / 'data' / 'processed',
                           project_root / 'moe-sdf-lite' / 'data' / 'processed']
        configured = os.environ.get('MOE_SDF_PROCESSED_ROOT')
        if configured:
            processed_roots.insert(0, Path(configured).expanduser())
    elif isinstance(processed_roots, (str, os.PathLike)):
        processed_roots = [processed_roots]

    records = {}
    for root in processed_roots:
        root = Path(root).expanduser()
        if not root.is_absolute():
            root = project_root / root
        if not root.exists():
            continue
        for samples_path in sorted(root.glob('*/samples.npz')):
            version = samples_path.parent.name
            if version in records:
                continue
            metadata_path = samples_path.parent / 'metadata.json'
            metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
            records[version] = {
                'shape_id': str(metadata.get('shape_id', '')),
                'dataset': metadata.get('dataset', ''),
                'data_version': version,
                'samples_path': samples_path.resolve(),
                'metadata_path': metadata_path.resolve() if metadata_path.exists() else None,
            }

    def order(record):
        shape = record['shape_id']
        return (0, int(shape)) if shape.isdigit() else (1, shape, record['data_version'])

    return sorted(records.values(), key=order)


def dataset_path_for_shape(project_root, shape_id, processed_roots=None):
    """Resolve one unambiguous processed dataset by its shape id."""
    matches = [record for record in discover_datasets(project_root, processed_roots)
               if record['shape_id'] == str(shape_id)]
    if len(matches) != 1:
        versions = [record['data_version'] for record in matches]
        raise FileNotFoundError(
            f'Expected one processed dataset for shape {shape_id}, found {len(matches)}: {versions}.')
    return matches[0]['samples_path']


def dataset_record_for_version(project_root, data_version, processed_roots=None):
    """Resolve one discovered dataset by its version folder name."""
    matches = [record for record in discover_datasets(project_root, processed_roots)
               if record['data_version'] == str(data_version)]
    if len(matches) != 1:
        roots = [str(record['samples_path'].parent) for record in matches]
        raise FileNotFoundError(
            f'Expected one processed dataset version {data_version}, found {len(matches)}: {roots}.')
    return matches[0]


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def predict(model, x, device, batch_size=8192):
    model.eval()
    out = [model(torch.as_tensor(x[i:i + batch_size], device=device)).cpu()
           for i in range(0, len(x), batch_size)]
    return torch.cat(out).numpy()


def evaluate(model, x, y, device, regions=None):
    """MAE / MSE on a split; with region labels also per region (uniform vs near-surface)."""
    pred = predict(model, x, device)
    if not np.isfinite(pred).all():
        raise FloatingPointError('Model produced nonfinite predictions.')
    err = pred - y
    out = {'mae': float(np.abs(err).mean()), 'mse': float((err ** 2).mean())}
    if regions is not None:
        for code, name in REGION_NAMES.items():
            mask = regions == code
            if mask.any():
                out[f'mae_{name}'] = float(np.abs(err[mask]).mean())
        near = regions > 0
        if near.any():
            out['mae_near'] = float(np.abs(err[near]).mean())
    return out


def synchronize(device):
    """Wait for queued GPU work (CUDA and Apple MPS run asynchronously)."""
    if str(device).startswith('cuda'):
        torch.cuda.synchronize()
    elif str(device).startswith('mps'):
        torch.mps.synchronize()


@torch.no_grad()
def query_time_ms(model, device, batch_size=8192, repeats=20):
    """Median wall time (ms) for one forward pass on a batch of uniform random queries."""
    model.eval()
    x = torch.rand(batch_size, 3, device=device) * 2 - 1
    for _ in range(3):
        model(x)
    times = []
    for _ in range(repeats):
        synchronize(device)
        t0 = time.perf_counter()
        model(x)
        synchronize(device)
        times.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(times))


# ---------------------------------------------------------------- training
def train_model(model, data, config, device, checkpoint_path=None, checkpoint_extra=None, verbose=True,
                epoch_callback=None):
    """Train with shuffled mini-batches; keep the weights with the lowest validation MAE.

    epoch_callback(epoch, model), if given, is called after each epoch's validation (for diagnostics;
    it must not change the model or draw random numbers). Its time is included in train_seconds.
    Returns (history, best_state, train_seconds). The model is left holding the best weights.
    """
    x_train = torch.as_tensor(data['x_train'], device=device)
    y_train = torch.as_tensor(data['sdf_train'], device=device)
    epochs, batch_size = int(config['epochs']), int(config['batch_size'])
    eik = float(config.get('eikonal_weight', 0.0))
    if config.get('loss', 'l1') != 'l1':
        raise ValueError('Only the L1 loss is implemented.')

    optimizer = torch.optim.Adam(model.parameters(), lr=float(config['learning_rate']))
    generator = torch.Generator(device='cpu').manual_seed(int(config['seed']))
    history = {'epoch': [], 'train_loss': [], 'val_mae': [], 'val_mse': [], 'seconds': []}
    best = {'val_mae': float('inf'), 'epoch': -1, 'state': None}
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x_train), generator=generator).to(device)
        total, count = 0.0, 0
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            xb = x_train[idx].requires_grad_(eik > 0)
            pred = model(xb)
            loss = (pred - y_train[idx]).abs().mean()
            if eik > 0:
                grad = torch.autograd.grad(pred.sum(), xb, create_graph=True)[0]
                loss = loss + eik * ((grad.norm(dim=1) - 1) ** 2).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
            count += len(idx)

        val = evaluate(model, data['x_val'], data['sdf_val'], device)
        elapsed = time.perf_counter() - t_start
        for key, value in [('epoch', epoch), ('train_loss', total / count), ('val_mae', val['mae']),
                           ('val_mse', val['mse']), ('seconds', elapsed)]:
            history[key].append(value)

        if val['mae'] < best['val_mae']:
            best = {'val_mae': val['mae'], 'epoch': epoch, 'state': copy.deepcopy(model.state_dict())}
            if checkpoint_path is not None:
                Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
                torch.save({'model_state': best['state'], 'config': config, 'epoch': epoch,
                            'val_mae': val['mae'], **(checkpoint_extra or {})}, checkpoint_path)
        if epoch_callback is not None:
            epoch_callback(epoch, model)

        if verbose and (epoch == 1 or epoch % max(1, epochs // 10) == 0 or epoch == epochs):
            print(f'epoch {epoch:4d}  train {total / count:.5f}  val MAE {val["mae"]:.5f}  '
                  f'best {best["val_mae"]:.5f} @ {best["epoch"]}  ({elapsed:.1f}s)')

    train_seconds = time.perf_counter() - t_start
    model.load_state_dict(best['state'])
    history['best_epoch'], history['best_val_mae'] = best['epoch'], best['val_mae']
    return history, best['state'], train_seconds


# ---------------------------------------------------------------- results
def append_metrics(row, path):
    """Append a row to metrics.csv; merges headers if older rows have fewer columns."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if path.exists():
        with path.open(newline='', encoding='utf-8') as handle:
            rows = list(csv.DictReader(handle))
    fields = METRIC_FIELDS + [f for f in EXTRA_FIELDS if f in row]
    for r in rows + [row]:
        fields += [k for k in r if k not in fields]
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows + [row])


def run_experiment(project_root, config, samples_path=None, data=None, metadata=None,
                   data_version=None, verbose=True, epoch_callback=None):
    """Full protocol for one model on one shape. Returns a dict with model, history and metrics.

    epoch_callback is passed to train_model."""
    project_root = Path(project_root)
    config = dict(config)
    config.setdefault('seed', 42)
    if data is None:
        data, metadata, data_version = load_dataset(project_root, samples_path)
    metadata = metadata or {}
    device = resolve_device(config.get('device', 'auto'))
    config['device'] = device

    set_seed(int(config['seed']))
    model = build_model(config, data).to(device)
    n_params = count_parameters(model)
    run_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{config.get('model', 'mlp')}_{metadata.get('shape_id', 'shape')}"
    commit = git_commit(project_root)
    run_dir = project_root / 'results' / 'runs' / run_id
    ckpt = project_root / 'checkpoints' / run_id / 'best.pt'
    provenance = {'run_id': run_id, 'dataset': metadata.get('dataset', ''), 'shape_id': metadata.get('shape_id', ''),
                  'data_version': data_version or '', 'normalization': metadata.get('normalization', {}),
                  'parameters': n_params, 'device': device_description(device), 'git_commit': commit,
                  'torch': torch.__version__, 'python': platform.python_version()}
    if verbose:
        print(f"run {run_id} | {provenance['device']} | {n_params} parameters | commit {commit}")

    history, _, train_seconds = train_model(model, data, config, device, ckpt, provenance, verbose, epoch_callback)
    test = evaluate(model, data['x_test'], data['sdf_test'], device, data.get('region_test'))
    batch = int(config.get('query_batch_size', 8192))
    q_ms = query_time_ms(model, device, batch)

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'config.json').write_text(json.dumps({'config': config, **provenance}, indent=2))
    (run_dir / 'history.json').write_text(json.dumps(history, indent=2))
    row = {'run_id': run_id, 'dataset': provenance['dataset'], 'shape_id': provenance['shape_id'],
           'data_version': provenance['data_version'], 'model': config.get('model', 'mlp'),
           'config_path': (run_dir / 'config.json').relative_to(project_root).as_posix(),
           'seed': config['seed'], 'parameters': n_params,
           'test_mae': f"{test['mae']:.6g}", 'test_mse': f"{test['mse']:.6g}",
           'train_seconds': f'{train_seconds:.1f}', 'query_ms': f'{q_ms:.4g}', 'query_batch_size': batch,
           'device': provenance['device'], 'git_commit': commit,
           'best_epoch': history['best_epoch'], 'val_mae': f"{history['best_val_mae']:.6g}"}
    if 'mae_uniform' in test:
        row['test_mae_uniform'] = f"{test['mae_uniform']:.6g}"
        row['test_mae_near'] = f"{test['mae_near']:.6g}"
    append_metrics(row, project_root / 'results' / 'metrics.csv')
    if verbose:
        print(f"test MAE {test['mae']:.6g} | test MSE {test['mse']:.6g} | best epoch {history['best_epoch']} | "
              f"train {train_seconds:.1f}s | query {q_ms:.4g} ms / {batch} points")
    return {'model': model, 'history': history, 'test': test, 'row': row, 'run_dir': run_dir,
            'checkpoint': ckpt, 'device': device, 'data': data}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default='mlp')
    ap.add_argument('--hidden_dim', type=int, default=64)
    ap.add_argument('--hidden_layers', type=int, default=3)
    ap.add_argument('--activation', default='softplus')
    ap.add_argument('--skip', action='store_true')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch_size', type=int, default=512)
    ap.add_argument('--learning_rate', type=float, default=1e-3)
    ap.add_argument('--eikonal_weight', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--samples_path', default=None, help='Defaults to data/processed/latest_dataset.json')
    ap.add_argument('--shape_id', default=None,
                    help='Select a processed shape from the discovered local datasets.')
    ap.add_argument('--processed_root', action='append', default=None,
                    help='Directory containing processed dataset folders; may be repeated.')
    ap.add_argument('--list_datasets', action='store_true',
                    help='List discovered processed datasets and exit.')
    args = ap.parse_args()
    if args.list_datasets:
        records = discover_datasets(Path.cwd(), args.processed_root)
        printable = [{**record, 'samples_path': str(record['samples_path']),
                      'metadata_path': str(record['metadata_path']) if record['metadata_path'] else None}
                     for record in records]
        print(json.dumps(printable, indent=2))
        return
    if args.samples_path and args.shape_id:
        ap.error('Choose either --samples_path or --shape_id, not both.')
    samples_path = args.samples_path
    if args.shape_id:
        samples_path = dataset_path_for_shape(Path.cwd(), args.shape_id, args.processed_root)
    config = {'model': args.model, 'seed': args.seed, 'hidden_dim': args.hidden_dim,
              'hidden_layers': args.hidden_layers, 'activation': args.activation, 'skip': args.skip,
              'learning_rate': args.learning_rate, 'batch_size': args.batch_size, 'epochs': args.epochs,
              'loss': 'l1', 'eikonal_weight': args.eikonal_weight, 'device': args.device}
    run_experiment(Path.cwd(), config, samples_path)


if __name__ == '__main__':
    main()
