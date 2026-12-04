"""Geometry checks for trained SDF models, run on saved checkpoints after training.

region_check      sign errors and connected components of the predicted solid on a 2D window
                  (default: the two U-shaped components of Thingi10K 100028 on z = 0.001)
zoom_figure       ground truth vs prediction on that window
ReconstructionReference / reconstruction_for_run
                  Marching Cubes on a shared grid, Chamfer distance with its two-sample floor,
                  volume IoU and 3D connected components
update_metrics    add columns to an existing row of results/metrics.csv

Ground truth uses the float64 distance query of src/preprocessing.py (SDFQuery) applied to the
normalized_mesh.npz of the dataset the model was trained on.

Command line (from the project root):
    python -m src.evaluation <run_id> [<run_id> ...]                    U-region check
    python -m src.evaluation --reconstruction <run_id> [<run_id> ...]   reconstruction metrics
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from src.models import build_model
from src.train import dataset_record_for_version, load_dataset, predict, resolve_device

# Section 16 of the handoff: the two U-shaped components of shape 100028.
U_WINDOW = {'axis': 'z', 'level': 0.001, 'xlim': (0.30, 0.85), 'ylim': (-0.15, 0.15), 'step': 0.0025}


# ---------------------------------------------------------------- loading
def load_triangles(project_root, data_version):
    record = dataset_record_for_version(project_root, data_version)
    path = record['samples_path'].parent / 'normalized_mesh.npz'
    with np.load(path, allow_pickle=False) as archive:
        return archive['triangles'].astype(np.float64)


def load_run(project_root, run_id, device='auto', data=None):
    """Rebuild a model from checkpoints/<run_id>/best.pt. Returns (model, checkpoint, data, device)."""
    project_root = Path(project_root)
    device = resolve_device(device)
    ckpt = torch.load(project_root / 'checkpoints' / run_id / 'best.pt', map_location=device, weights_only=False)
    if data is None:
        data, _, version = load_dataset(project_root)
        if ckpt.get('data_version') and version != ckpt['data_version']:
            record = dataset_record_for_version(project_root, ckpt['data_version'])
            data, _, _ = load_dataset(project_root, record['samples_path'])
    model = build_model(ckpt['config'], data).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    return model, ckpt, data, device


# ---------------------------------------------------------------- region check
def window_points(window=U_WINDOW):
    """Grid on a planar window. Returns (points [N, 3] float32, xs, ys)."""
    step = window['step']
    xs = np.arange(window['xlim'][0], window['xlim'][1] + step / 2, step)
    ys = np.arange(window['ylim'][0], window['ylim'][1] + step / 2, step)
    a, b = np.meshgrid(xs, ys, indexing='xy')
    c = np.full_like(a, window['level'])
    order = {'z': (a, b, c), 'y': (a, c, b), 'x': (c, a, b)}[window['axis']]
    return np.stack(order, -1).reshape(-1, 3).astype(np.float32), xs, ys


def ground_truth_sdf(triangles, points):
    from src.preprocessing import SDFQuery  # needs Open3D; imported only when ground truth is required
    return SDFQuery(triangles)(points)


def region_check(pred, truth):
    """Compare predicted and true SDF on a 2D grid (arrays of shape [ny, nx]).

    sign_error          fraction of grid points with the wrong inside/outside sign
    pred_components     4-connected components of the predicted solid (truth: true_components)
    fill_error          fraction of true-outside points inside the bounding box of the true solid
                        (notches and gaps between parts) that are predicted inside
    iou                 inside-region IoU on the window
    """
    pred_in, true_in = pred < 0, truth < 0
    rows, cols = np.nonzero(true_in)
    box = np.zeros_like(true_in)
    box[rows.min():rows.max() + 1, cols.min():cols.max() + 1] = True
    holes = box & ~true_in
    union = (pred_in | true_in).sum()
    return {'sign_error': float((pred_in != true_in).mean()),
            'pred_components': int(ndimage.label(pred_in)[1]),
            'true_components': int(ndimage.label(true_in)[1]),
            'fill_error': float(pred_in[holes].mean()) if holes.any() else 0.0,
            'iou': float((pred_in & true_in).sum() / union) if union else 1.0}


def evaluate_window(model, device, triangles, window=U_WINDOW, truth=None):
    points, xs, ys = window_points(window)
    if truth is None:
        truth = ground_truth_sdf(triangles, points)
    pred = predict(model, points, device).reshape(len(ys), len(xs))
    truth = truth.reshape(len(ys), len(xs))
    return region_check(pred, truth), pred, truth, xs, ys


def zoom_figure(panels, xs, ys, window=U_WINDOW, path=None):
    """panels: list of (title, sdf grid [ny, nx]); the first one is usually the ground truth."""
    import matplotlib.pyplot as plt
    extent = [xs[0], xs[-1], ys[0], ys[-1]]
    lim = max(np.abs(p).max() for _, p in panels)
    fig, axes = plt.subplots(len(panels), 1, figsize=(6.4, 2.9 * len(panels)), squeeze=False)
    for ax, (title, grid) in zip(axes[:, 0], panels):
        ax.imshow(grid, origin='lower', extent=extent, cmap='RdBu_r', vmin=-lim, vmax=lim)
        if grid.min() < 0 < grid.max():
            ax.contour(xs, ys, grid, levels=[0], colors='k', linewidths=1)
        ax.set_title(title, fontsize=10)
        ax.set_aspect('equal')
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=120, bbox_inches='tight')
    return fig


# ---------------------------------------------------------------- metrics file
def update_metrics(path, run_id, values):
    """Set columns of the row with this run_id in metrics.csv (new columns are appended)."""
    path = Path(path)
    with path.open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        fields, rows = list(reader.fieldnames), list(reader)
    matches = [r for r in rows if r['run_id'] == run_id]
    if len(matches) != 1:
        raise KeyError(f'Expected exactly one row for run {run_id!r}, found {len(matches)}.')
    matches[0].update({k: str(v) for k, v in values.items()})
    fields += [k for k in values if k not in fields]
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, restval='')
        writer.writeheader()
        writer.writerows(rows)


def u_region_for_run(project_root, run_id, device='auto', truth_cache=None):
    """Region check for one run: writes results/runs/<run_id>/u_region.json, u_region.png
    and the u_* columns of its metrics.csv row. Returns the check dict."""
    project_root = Path(project_root)
    model, ckpt, _, device = load_run(project_root, run_id, device)
    triangles = load_triangles(project_root, ckpt['data_version'])
    truth = None if truth_cache is None else truth_cache.get(ckpt['data_version'])
    check, pred, truth, xs, ys = evaluate_window(model, device, triangles, truth=truth)
    if truth_cache is not None:
        truth_cache[ckpt['data_version']] = truth.reshape(-1, 1)
    run_dir = project_root / 'results' / 'runs' / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'u_region.json').write_text(json.dumps({'window': U_WINDOW, **check}, indent=2))
    name = ckpt['config'].get('model', 'mlp').upper()
    title = f"{name} ({ckpt['parameters']:,} parameters, best epoch {ckpt['epoch']}): SDF at z = {U_WINDOW['level']}"
    fig = zoom_figure([(f"Ground truth: SDF at z = {U_WINDOW['level']}", truth), (title, pred)], xs, ys,
                      path=run_dir / 'u_region.png')
    import matplotlib.pyplot as plt
    plt.close(fig)
    update_metrics(project_root / 'results' / 'metrics.csv', run_id,
                   {'u_sign_error': f"{check['sign_error']:.4f}", 'u_components': check['pred_components'],
                    'u_fill_error': f"{check['fill_error']:.4f}", 'u_iou': f"{check['iou']:.4f}"})
    return check


# ---------------------------------------------------------------- surface reconstruction
# Shared grid: the mesh bounding box plus a margin, with the same step on every axis.
RECONSTRUCTION = {'padding': 0.05, 'step': 0.005, 'surface_samples': 30000, 'seed': 0}


def chamfer_distance(a, b):
    """Unsquared symmetric Chamfer distance: mean_a min_b |a - b| + mean_b min_a |b - a|."""
    from scipy.spatial import cKDTree
    return float(cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean())


def reconstruction_grid(triangles, padding, step):
    """Points [N, 3] (x-major order) and per-axis coordinates of the shared evaluation grid."""
    vertices = np.asarray(triangles).reshape(-1, 3)
    lo, hi = vertices.min(0) - padding, vertices.max(0) + padding
    axes = [np.arange(lo[i], hi[i] + step / 2, step) for i in range(3)]
    mesh = np.meshgrid(*axes, indexing='ij')
    return np.stack(mesh, -1).reshape(-1, 3).astype(np.float32), axes


def marching_cubes(values, axes):
    """Triangles [F, 3, 3] of the zero level set of values [nx, ny, nz], or None without a zero crossing."""
    from skimage import measure
    if not values.min() < 0 < values.max():
        return None
    spacing = tuple(float(a[1] - a[0]) for a in axes)
    vertices, faces, _, _ = measure.marching_cubes(values, level=0.0, spacing=spacing)
    vertices = vertices + np.array([a[0] for a in axes])
    return vertices[faces]


def banded_truth(triangles, points, band, ray_samples=5, tile=0.08, block=1 << 20):
    """Ground-truth SDF on a large point set, equal to SDFQuery wherever the reconstruction metrics use it.

    Sign at every point: Open3D ray parity with ray_samples rays, as in SDFQuery.
    Distance: Open3D's float32 distance d0 at every point. Points with d0 < band get the float64
    point_triangle_distances of SDFQuery instead, evaluated per tile of points against the triangles
    whose bounding box lies within 2 * band of the tile. The nearest triangle of every such point is
    among them, so the minimum, and the value, are those of SDFQuery.

    Volume IoU and components use only the sign. Marching Cubes interpolates only along grid edges
    whose end points have different signs, and both end points then lie within one grid step of the
    surface; band = 2 * step therefore covers every value the metrics use. SDFQuery on the full
    grid costs points x triangles distance pairs, which is too slow for meshes with 10^4 faces.
    """
    import open3d as o3d
    from src.preprocessing import point_triangle_distances, to_legacy_mesh
    triangles = np.asarray(triangles, dtype=np.float64)
    points = np.ascontiguousarray(points, dtype=np.float32)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(to_legacy_mesh(triangles)))
    occupancy = np.empty(len(points), dtype=np.float32)
    unsigned = np.empty(len(points), dtype=np.float64)
    for start in range(0, len(points), block):
        query = o3d.core.Tensor(points[start:start + block])
        occupancy[start:start + block] = scene.compute_occupancy(query, nsamples=ray_samples).numpy()
        unsigned[start:start + block] = scene.compute_distance(query).numpy()
    near = np.flatnonzero(unsigned < band)
    if len(near):
        low, high = triangles.min(axis=1), triangles.max(axis=1)
        tiles = np.unique(np.floor(points[near] / tile).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
        order = np.argsort(tiles, kind='stable')
        for group in np.split(near[order], np.flatnonzero(np.diff(tiles[order])) + 1):
            p = points[group].astype(np.float64)
            box_low, box_high = p.min(axis=0) - 2 * band, p.max(axis=0) + 2 * band
            candidates = triangles[np.all(high >= box_low, axis=1) & np.all(low <= box_high, axis=1)]
            if not len(candidates):
                candidates = triangles
            chunk = max(1, 250000 // len(candidates))
            unsigned[group] = np.concatenate([point_triangle_distances(p[i:i + chunk], candidates)
                                              for i in range(0, len(p), chunk)])
    return (unsigned * (1 - 2 * occupancy)).astype(np.float32)[:, None]


def reconstruction_reference(triangles, config=RECONSTRUCTION):
    """ReconstructionReference whose grid ground truth comes from banded_truth (band = 2 grid steps)."""
    triangles = np.asarray(triangles, dtype=np.float64)
    return ReconstructionReference(triangles, config,
                                   truth_fn=lambda p: banded_truth(triangles, p, 2 * float(config['step'])))


class ReconstructionReference:
    """Ground truth on the shared grid and the reference Chamfer values for one mesh.

    chamfer_floor       Chamfer between two independent area-weighted samples of the true surface,
                        each with surface_samples points: the value a perfect surface would get
    chamfer_truth_grid  Chamfer of the Marching Cubes surface of the true SDF on the same grid
                        (grid discretization reference)
    """

    def __init__(self, triangles, config=RECONSTRUCTION, truth_fn=None):
        from src.data_utils import sample_surface
        self.config = dict(config)
        n, seed = int(config['surface_samples']), int(config['seed'])
        self.points, self.axes = reconstruction_grid(triangles, config['padding'], config['step'])
        self.shape = tuple(len(a) for a in self.axes)
        truth_fn = truth_fn or (lambda p: ground_truth_sdf(triangles, p))
        self.truth = np.asarray(truth_fn(self.points)).reshape(self.shape)
        self.inside = self.truth < 0
        self.components = int(ndimage.label(self.inside)[1])
        self.surface = sample_surface(np.asarray(triangles, dtype=np.float64), n, seed)[0]
        other = sample_surface(np.asarray(triangles, dtype=np.float64), n, seed + 1)[0]
        self.chamfer_floor = chamfer_distance(self.surface, other)
        self.chamfer_truth_grid = self.chamfer_to_truth(marching_cubes(self.truth, self.axes))

    def chamfer_to_truth(self, triangles):
        from src.data_utils import sample_surface
        samples = sample_surface(triangles, int(self.config['surface_samples']), int(self.config['seed']) + 2)[0]
        return chamfer_distance(samples, self.surface)

    def evaluate(self, values):
        """Metrics for a predicted SDF on the grid (array with self.shape entries)."""
        values = np.asarray(values).reshape(self.shape)
        inside = values < 0
        union = (inside | self.inside).sum()
        out = {'volume_iou': float((inside & self.inside).sum() / union) if union else 1.0,
               'components': int(ndimage.label(inside)[1]), 'true_components': self.components,
               'chamfer_floor': self.chamfer_floor, 'chamfer_truth_grid': self.chamfer_truth_grid,
               'grid_shape': list(self.shape), **{k: self.config[k] for k in ('padding', 'step', 'surface_samples')}}
        triangles = marching_cubes(values, self.axes)
        if triangles is None:
            out.update({'chamfer': float('nan'), 'status': 'failed: no zero crossing'})
        else:
            out.update({'chamfer': self.chamfer_to_truth(triangles), 'status': 'ok', 'faces': len(triangles)})
        return out


def reconstruction_for_run(project_root, run_id, device='auto', reference_cache=None):
    """Reconstruction metrics for one run: writes results/runs/<run_id>/reconstruction.json and the
    recon_* / chamfer columns of its metrics.csv row. Returns the metrics dict."""
    project_root = Path(project_root)
    model, ckpt, _, device = load_run(project_root, run_id, device)
    cache = {} if reference_cache is None else reference_cache
    if ckpt['data_version'] not in cache:
        cache[ckpt['data_version']] = ReconstructionReference(load_triangles(project_root, ckpt['data_version']))
    reference = cache[ckpt['data_version']]
    metrics = reference.evaluate(predict(model, reference.points, device))
    run_dir = project_root / 'results' / 'runs' / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'reconstruction.json').write_text(json.dumps(metrics, indent=2))
    update_metrics(project_root / 'results' / 'metrics.csv', run_id,
                   {'recon_iou': f"{metrics['volume_iou']:.4f}", 'recon_components': metrics['components'],
                    'chamfer': f"{metrics['chamfer']:.6g}", 'chamfer_floor': f"{metrics['chamfer_floor']:.6g}"})
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run_ids', nargs='+')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--reconstruction', action='store_true',
                    help='Compute Marching Cubes / Chamfer / IoU metrics instead of the U-region check')
    args = ap.parse_args()
    cache = {}
    for run_id in args.run_ids:
        if args.reconstruction:
            result = reconstruction_for_run(Path.cwd(), run_id, args.device, cache)
        else:
            result = u_region_for_run(Path.cwd(), run_id, args.device, cache)
        print(run_id, json.dumps(result))


if __name__ == '__main__':
    main()
