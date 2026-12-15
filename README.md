# Project 2: Mixture-of-Experts Signed Distance Fields

Columbia Data Mining · Fall 2026

Per-shape signed-distance fitting with a mixture of tangent-plane experts on surface anchors, compared with a coordinate MLP on 11 Thingi10K shapes and two ShapeNet instances. All five roles are merged into `main`.

| Role | Topic | Notebook | Results |
|---|---|---|---|
| 1 | Data, preprocessing, MLP baseline | 01, 02 | `results/data_preparation/`, `results/multi_shape/` |
| 2 | Core MoE and final comparison | 03 | `results/final/`, `results/epochs300/` |
| 3 | Attention kernels and modulation | 04 | `results/attention_ablation/` |
| 4 | Efficient queries | 05 | `results/efficient_attention/` |
| 5 | Anchor sampling | 06, `role5-anchor-sampling/` | `role5-anchor-sampling/phase5/` |

Figures and scripts used in the final report are in `report_study/`.

## Role 5 · Seven anchor samplers

The [study guide](role5-anchor-sampling/phase5/guide_audit/README.md) covers 13 shapes and five anchor budgets. All 455 fits from both Macs use a common index and file layout.

| Find | Open |
|---|---|
| Model by shape, method or budget | [Unified model index](role5-anchor-sampling/phase5/guide_audit/models/index.csv) · [Five downloads by K](role5-anchor-sampling/phase5/guide_audit/models/README.md) |
| Coverage, test error and training history | [Figure](role5-anchor-sampling/phase5/guide_audit/seven_sampler_budgets.pdf) · [Results](role5-anchor-sampling/phase5/guide_audit/neural/results.md) · [All fits](role5-anchor-sampling/phase5/guide_audit/neural/final_runs.csv) |
| Section 6 and reproducibility | [Report text](role5-anchor-sampling/phase5/guide_audit/report_section7samplers.tex) · [Assignment audit](role5-anchor-sampling/phase5/guide_audit/requirements_audit.md) · [Sampling API](role5-anchor-sampling/phase5/sampling_api.md) |

## Team project

This project compares an attention-based mixture of local geometry experts with a coordinate MLP for per-shape signed-distance fitting.

## Baseline verification

A 100-epoch baseline run on shape `100028` (2026-11-30) gives 8,641 parameters, validation MAE `0.00330753`, test MAE `0.00326154` and test MSE `3.31897e-05`.

The repository also contains the team's larger 300-epoch, three-seed experiment tables under `results/epochs300/`. Those results use a different, larger MLP configuration and should not be mixed with the small reproducibility run above.

## Setup

Use Python 3.12:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` contains the direct dependencies, including PyTorch. `requirements-lock.txt` records the full tested macOS arm64 environment. CUDA users may need the platform-specific PyTorch installation command from pytorch.org.

Raw meshes, processed arrays, checkpoints, and the transferred `moe-sdf-local/` and
`moe-sdf-lite/` bundles are intentionally excluded from Git.

## Baseline quick start

Place either transferred bundle at `moe-sdf-local/` or `moe-sdf-lite/` in the repository
root. The trainer scans `data/processed/` and both bundle locations and removes duplicate
data versions. The lite bundle is the recommended handoff: it contains five representative,
full-split processed datasets in about 5 MB instead of the 24 GB source collection.

The lite selection covers a complex ShapeNet airplane, a disconnected fine-feature shape,
a smooth genus-0 surface, a genus-29 structure, and a thin/sharp genus-17 CAD part. See
`moe-sdf-lite/README.md` and `moe-sdf-lite/manifest.json` inside the transferred bundle.

List the available datasets:

```bash
python -m src.train --list_datasets
```

Run the canonical small MLP baseline on any discovered shape:

```bash
python -m src.train --model mlp --shape_id 100028 \
  --hidden_dim 64 --hidden_layers 3 --activation softplus \
  --epochs 100 --batch_size 512 --learning_rate 0.001 --seed 42
```

The canonical settings are also recorded in `configs/baseline_mlp.json`. Training uses shuffled mini-batches, Adam, L1 loss, validation-MAE checkpoint selection, and exactly one final test evaluation. Each run writes its best checkpoint under `checkpoints/`, configuration and history under `results/runs/`, and one summary row to `results/metrics.csv`.

For a bundle in another location, either repeat `--processed_root /path/to/processed` on the command line or set `MOE_SDF_PROCESSED_ROOT` to the directory containing the processed dataset folders.

## ShapeNet ZIP quick start

Place the downloaded category archives at `moe-sdf-local/data/Shapenet/<synset_id>.zip`. The adapter extracts only the requested model, not the whole category. For example, prepare Lamp model `f672eccfe1739e962dcf15e1dea29cf0` from category `03636649`:

```bash
python -m src.shapenet_preprocess \
  --synset_id 03636649 \
  --model_id f672eccfe1739e962dcf15e1dea29cf0
```

The command performs this sequence:

1. Locate `03636649.zip` and safely extract the selected model's normalized OBJ and solid BINVOX.
2. In `auto` mode, validate the original OBJ first. If it is not a closed, valid solid, use the supplied solid occupancy grid and create a watertight marching-cubes surface.
3. Run the existing normalization, topology checks, deterministic sign validation, SDF sampling, dataset validation, metadata generation, and atomic export.
4. Write `data/processed/shapenet_<model_id>_seed42_<fingerprint>/`; the existing trainer discovers it automatically.

Complex ShapeNet meshes take longer than the existing STL inputs. A quick end-to-end smoke test uses smaller splits:

```bash
python -m src.shapenet_preprocess \
  --synset_id 03636649 \
  --model_id f672eccfe1739e962dcf15e1dea29cf0 \
  --train_count 64 --val_count 32 --test_count 32 --surface_count 32
```

Use the first command, with the default split sizes, for an actual experiment. To inspect the files without generating SDF samples, add `--extract_only`. To require the untouched source mesh instead of allowing the solid-voxel fallback, add `--representation obj`.

After preprocessing, pass the long ShapeNet model ID to the unchanged baseline command:

```bash
python -m src.train --model mlp \
  --shape_id f672eccfe1739e962dcf15e1dea29cf0 \
  --hidden_dim 64 --hidden_layers 3 --activation softplus \
  --epochs 100 --batch_size 512 --learning_rate 0.001 --seed 42
```

The committed ShapeNet selection manifest is `configs/shapenet_airplane.json`. The reported complex-airplane experiment uses model `a1017765200c668c6ecd5ddc73f570a8` from Airplane synset `02691156`. Its original 490,614-face OBJ is retained as provenance, while the formal SDF dataset uses the supplied solid BINVOX representation because it gives a validated watertight surface:

```bash
python -m src.shapenet_preprocess \
  --synset_id 02691156 \
  --model_id a1017765200c668c6ecd5ddc73f570a8 \
  --representation solid-binvox
```

The ShapeNet archives, extracted meshes, and generated arrays remain ignored by Git. Commit the code, model-ID manifest, and documentation only; the ShapeNet license does not permit treating the raw archive as ordinary repository source.

## ShapeNet airplane result

`results/shapenet_airplane/` compares the distance-modulated MoE at `K=256` with its parameter-matched MLP on the full default dataset using seeds 42, 43 and 44. The MoE has 15,602 parameters and the MLP has 15,748.

| Model | Test MAE | Chamfer / floor | Volume IoU |
|---|---:|---:|---:|
| Modulated MoE, K=256 | 0.004421 ± 0.000116 | 2.187 ± 0.059 | 0.788 ± 0.006 |
| Parameter-matched MLP | 0.005577 ± 0.000393 | 2.480 ± 0.186 | 0.758 ± 0.015 |

The MoE is better in all three metrics for every seed. The seed-42 Eikonal ablation in `results/shapenet_airplane_eikonal/` uses weight `0.1`; it does not improve this model and increases the MoE test MAE from `0.004511` to `0.006416`. The standard reported configuration therefore keeps `eikonal_weight=0.0`. Training and reconstruction timing was measured on a CPU-only Apple Silicon machine and is not comparable with the earlier RTX 4060 timing.

## Final three-model comparison

The full comparison uses 11 Thingi10K shapes and two ShapeNet instances (airplane and lamp).
Each shape has three training seeds for the modulated MoE (256 experts), its parameter-matched
MLP and a wider MLP with 256 hidden units. The wider MLP has 132,865 parameters, compared
with 15,602 for the MoE. On the airplane it achieves a three-seed mean test MAE of 0.00394,
Chamfer/floor of 1.833, and volume IoU of 0.820. The corresponding MoE values are 0.00442,
2.187, and 0.788.

On the lamp, the three-seed means are:

| Model | Test MAE | Chamfer / floor | Volume IoU |
|---|---:|---:|---:|
| Modulated MoE, K=256 | 0.004817 | 2.688 | 0.655 |
| Parameter-matched MLP | 0.007146 | 3.737 | 0.530 |
| MLP, 256 hidden units | 0.004614 | 1.852 | 0.738 |

Across all 13 shapes, the MoE has lower three-seed mean test MAE on 12 shapes against
the matched MLP and on 8 shapes against the wider MLP.

Lamp runs use the same settings as the airplane:

```bash
python -m src.run_sweep --shapes f672eccfe1739e962dcf15e1dea29cf0 \
  --models moe_mod_k256 mlp_matched_k256 mlp_256 --seeds 42 43 44 \
  --out_dir results/shapenet_lamp
python -m src.efficient_benchmark tables
```

The report’s 100-epoch comparison is in `results/final/main_100ep.md` (regenerate with
`python -m src.final_tables`). The efficiency study’s per-shape and overall tables are in `results/efficient_attention/comparison_per_shape.csv`
and `results/efficient_attention/comparison.csv`. The shape count in each row indicates the
coverage of that model. The individual inputs for the two ShapeNet instances are in
`results/shapenet_airplane/`, `results/shapenet_airplane_mlp256/` and `results/shapenet_lamp/`.

## Efficient queries (role 4)

`results/efficient_attention/` and notebook 05 answer where the MoE query time goes and what each speed-up costs. Apple M2, batch 8,192, K=256, accuracy as the mean over the 12 shapes (top-k rows: 11 shapes, whose brute-force mean is 0.00263).

| Model | Test MAE | Query ms CPU / MPS |
|---|---:|---:|
| Parameter-matched MLP | 0.00412 | 4.5 / 2.0 |
| Modulated MoE, brute force | 0.00278 | 666 / 105 |
| Same checkpoints, top-32 experts per query (no retraining) | 0.00266 | 101 / 30 |
| Separable-residual MoE `moe_sep`, softmax | 0.00342 | 20 / 8.7 |
| Same, fused logits (current code) | 0.00342 | 1.8x / 1.9x the MLP |
| Separable-residual MoE `moe_favor`, FAVOR+ r=128 | 0.00497 | 8.0 / 4.0 (flat in K) |

The attention itself is only 2-8% of the brute-force query time. The cost is the residual MLP evaluated for all K experts. With 32 experts per query, mean Chamfer/floor was 1.324 versus 1.323 for full evaluation, and both had mean IoU 0.826. The geometric mean of the test MAE ratios increased by 5.4% across 11 shapes. A separable residual `r_j(x) = c_j^T h(x)` removes the `[B, K, H]` tensor and still beats the matched MLP on 10/12 shapes. FAVOR+ makes the query cost independent of K, but its random-feature estimate cannot reproduce the sharp, distance-modulated attention: on trained models the total variation to the softmax is about 0.9 even with r=4,096, because the variance exponent `|u + v|^2` has a median of 259 at the learned width. Fusing the logits cuts query time to 1.79 times the matched MLP's on the M2 CPU and 1.91 times on MPS (Table 11). The [original comparison](https://github.com/tonychengcjh/project2-moe-sdf/commit/1966d3b8d69b82baa7e5e8436d86d4a7c266317a) reported a maximum absolute output difference of `2e-6` across 36 trained models. The archive includes [timings](results/efficient_attention/fused_logits.csv) only for this comparison. Rechecking individual output differences requires the original checkpoints and inputs. Reproduce with `python -m src.efficient_sweep` and `python -m src.efficient_benchmark breakdown scaling topk topk_recon favor_moe favor_var favor_sep fused tables`.

## Attention kernels (role 3)

`results/attention_ablation/`, notebook 04 and `docs/report_role3_attention_ablation.md` compare attention kernels and distance modulations for the K=256 MoE: a(x, j) = softmax(q·k/τ + log g(d)). Four shapes (100028, 789077, 66479, 48495) × three seeds, the team's `run_sweep` protocol, 120 runs. Ratios are against the shared-σ Gaussian reference (`moe_mod_k256`), averaged over shapes.

| Variant | Test MAE | vs ref | Chamfer / floor | Effective experts | Top-8 MAE / full |
|---|---:|---:|---:|---:|---:|
| Softmax q·k, no modulation (`moe_k256`) | 0.00585 | 2.34 | 3.03 | 182 | 32.4 |
| Gaussian distance only, no q·k | 0.00366 | 1.49 | 1.76 | 12.0 | 2.01 |
| q·k × Gaussian, shared σ (reference) | 0.00250 | 1.00 | 1.39 | 4.7 | 1.18 |
| q·k × Laplace / Cauchy | 0.00282 / 0.00306 | 1.13 / 1.23 | 1.51 / 1.46 | 32 / 68 | 26.5 / 32.4 |
| q·k × compact Wendland | 0.00302 | 1.22 | **1.32** | 2.9 | **1.03** |
| q·k × learned monotone g | 0.00242 | 0.97 | 1.35 | 4.0 | 1.10 |
| q·k × Gaussian, σ per expert | 0.00234 | 0.94 | 1.34 | 4.6 | 1.16 |
| q·k × Gaussian, τ = 0.25 / τ = 4 | **0.00233** / 0.00263 | **0.93** / 1.05 | 1.35 / 1.42 | 4.3 / 4.9 | 1.16 / 1.20 |
| Parameter-matched MLP (`results/multi_shape`) | 0.00337 | – | 1.79 | – | – |

Both terms are needed. The distance term removes far experts, and q·k ranks the nearby ones: among the 8 nearest experts it varies twice as much as log g. A free monotone kernel learns the Gaussian back. Heavy tails spread the attention and break top-k routing. The compact kernel is the best near the surface (Chamfer better on 4/4 shapes, top-8 lossless, about 30 of 256 experts nonzero near the surface) but worse far from it (uniform MAE +65%). Per-expert σ helps a little and shows no geometric pattern. τ = 0.25 gives the same gain for free and keeps FAVOR+ possible. `ownership_<shape>.png` shows which expert handles which region. Reproduce with `python -m src.attention_ablation sweep --device mps` and `python -m src.attention_ablation all`.

## Data protocol

Each shape has independent training, validation, and test query splits plus surface points and outward normals. The default preprocessing export contains:

- 32,768 training, 8,192 validation, and 8,192 test queries.
- 4,096 surface points with outward unit normals.
- Uniform queries in `[-1, 1]^3` and near-surface samples at Gaussian scales `0.005` and `0.03`.
- Negative SDF values inside the normalized mesh and positive values outside.

See `data/README.md` and notebook 01 for mesh checks, normalization, sign validation, and export provenance. Full topology and self-intersection checks use the entire mesh. Query-backend sign checks use up to 512 deterministic face probes so validation remains practical on complex ShapeNet models; the recorded metadata states the total face count and whether the probes were exhaustive.

## Notebooks

| Notebook | Purpose | Status |
|---|---|---|
| [01 Data preprocessing](notebooks/01_data_preparation.ipynb) | Mesh audit, normalization, SDF sampling, plots, export | Implemented |
| [02 Baseline](notebooks/02_baseline.ipynb) | Dataset discovery, MLP training, metrics, curves, slices | Implemented |
| [03 Core MoE](notebooks/03_moe_sdf.ipynb) | Core MoE and matched-MLP comparison | Implemented |
| [04 Attention ablations](notebooks/04_attention_ablation.ipynb) | Kernel and modulation ablation, per-expert sigma, temperature, routing maps | Implemented |
| [05 Efficient queries](notebooks/05_efficient_attention.ipynb) | Query-time breakdown, top-k routing, separable residual, FAVOR+ linear attention | Implemented |
| [06 Expert sampling](notebooks/06_expert_sampling.ipynb) | Random/FPS sampling and coverage | Early prototype; the full study is in `role5-anchor-sampling/` |
| [07 Results](notebooks/07_results_and_visualization.ipynb) | Results schema and reporting | Scaffold; final tables and figures are in `results/final/` and `report_study/` |

Notebook 02 defaults to `RUN_TRAINING = False` so “Run All” does not silently start an experiment. Set it to `True` after selecting `TARGET_SHAPE`.

## Source layout

```text
src/data_utils.py        STL, OBJ and BINVOX parsing plus sampling helpers
src/preprocessing.py     geometry validation, SDF labeling, and export
src/shapenet_preprocess.py selective ShapeNet ZIP extraction and pipeline adapter
src/models.py            MLPSDF, MoESDF, model registry, parameter matching
src/efficient.py         top-k routing, separable-residual MoE, FAVOR+ linear attention with cached queries
src/efficient_sweep.py   multi-shape training sweep of the efficient variants
src/efficient_benchmark.py  timing breakdown, scaling in K, post hoc top-k / FAVOR+ analyses, merged tables
src/attention_kernels.py   attention kernels / distance modulations for the MoE (model 'moe_kernel')
src/attention_ablation.py  kernel ablation sweep, attention statistics, routing maps and figures
src/attention_diagnostics.py  effective experts and locality of trained attention
src/evaluation.py        reconstruction metrics (Chamfer, IoU, components)
src/run_sweep.py         multi-shape, multi-seed training sweeps
src/batch_preprocess.py  preprocessing of the Thingi10K suite
src/final_tables.py, src/final_figures.py, src/timing_table.py  report tables, figures and CPU timing
src/train.py             dataset discovery, shared training/evaluation, CLI
report_study/            scripts and figures for the final report
role5-anchor-sampling/   anchor-sampling study (role 5)
configs/                 canonical experiment configurations
notebooks/               experiment notebooks
tests/                   preprocessing, model, trainer, and evaluation tests
docs/                    project handoff document
results/                 shareable metrics, summaries, and figures
data/                    local raw and processed data, ignored by Git
```

## Verification

```bash
python -m unittest discover -s tests -v
```

The [13 efficiency tests](tests/test_efficient.py) include a check that fusion shifts the logits by a constant for each query. Run them with `python -m unittest discover -s tests -p 'test_efficient.py'`.

The full suite contains 69 tests covering preprocessing, ShapeNet extraction and fallback, deterministic sampling, dataset discovery across both processed roots, MLP/MoE construction and gradients, checkpoint round-trips, training improvement, metrics, reconstruction, sweep summaries, and the efficient variants (exact top-k at k=K, cached FAVOR+ equal to its explicit weights, convergence for wide kernels, K-independent cache, numerical stability), and the attention kernels (exact reproduction of the team MoE, finite gradients on and far from anchors, compact support, top-k compatibility).

## Project status

All five roles are complete and merged into `main`; the final report is written separately. Source-data licenses still apply; do not commit raw or processed datasets to Git history.

## Collaboration

Work on a feature branch, review `git status`, run the test suite, and open a pull request. Do not commit local datasets, environments, or checkpoints. See `docs/PROJECT_HANDOFF.docx` for the dated project snapshot and ownership notes.
