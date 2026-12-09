"""Multi-shape sweep of the efficient MoE variants (role 4), with the protocol of src/run_sweep.py.

Variants (same sizes as moe_mod_k256 of the main sweep: K = 256, latents 16, keys 16, query MLP 2 x 32,
residual width 64, one learned sigma; about 15.4k parameters against 15.6k)
  moe_sep_k256          separable residual, exact softmax attention (O(K) per query, no [B, K, H] tensor)
  moe_favor_k256        the same model with FAVOR+ linear attention, r = 128 random features (O(r) per query)
  moe_favor_r512_k256   the same with r = 512

Everything else (training, test metrics, reconstruction grid, Chamfer floor, runs.csv / summary.csv)
comes from src/run_sweep.py, so the rows are directly comparable with results/multi_shape and
results/shapenet_airplane. Training runs on the CPU: for these small models it is faster than MPS.

Command line (from the project root):
    python -m src.efficient_sweep [--shapes 100028 ...] [--seeds 42 43 44] [--models moe_sep_k256 ...]
"""
import argparse
from pathlib import Path

from src.run_sweep import MOE_BASE, SEEDS, run_sweep, write_summary

OUT_DIR = Path('results') / 'efficient_attention' / 'sweep'
SHAPES = ['100028', '66479', 'a1017765200c668c6ecd5ddc73f570a8', '789077', '255522', '1336194', '48495', '49208',
          '278455', '101341', '509312', '101636']
BASE = dict(MOE_BASE, experts=256, distance_modulation=True, device='cpu')
VARIANTS = {
    'moe_sep_k256': ('Separable MoE K=256 (softmax)', dict(BASE, model='moe_sep')),
    'moe_favor_k256': ('Separable MoE K=256 (FAVOR+ r=128)', dict(BASE, model='moe_favor', features=128)),
    'moe_favor_r512_k256': ('Separable MoE K=256 (FAVOR+ r=512)', dict(BASE, model='moe_favor', features=512)),
}


def efficient_configs(data=None, epochs=None, eikonal_weight=None):
    """{variant: (label, config without seed)}; the signature of run_sweep.model_configs."""
    overrides = {}
    if epochs is not None:
        overrides['epochs'] = int(epochs)
    if eikonal_weight is not None:
        overrides['eikonal_weight'] = float(eikonal_weight)
    return {v: (label, dict(config, **overrides)) for v, (label, config) in VARIANTS.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--shapes', nargs='+', default=SHAPES)
    ap.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    ap.add_argument('--models', nargs='+', default=None, help=f'Default: all of {list(VARIANTS)}')
    ap.add_argument('--out_dir', default=str(OUT_DIR))
    ap.add_argument('--summary_only', action='store_true')
    args = ap.parse_args()
    if args.summary_only:
        write_summary(Path.cwd(), args.out_dir)
    else:
        run_sweep(Path.cwd(), args.shapes, args.seeds, args.models, args.out_dir, configs_fn=efficient_configs)


if __name__ == '__main__':
    main()
